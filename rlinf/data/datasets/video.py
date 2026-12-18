# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Process-local video decoding with bounded reader reuse."""

import errno
import time
from collections import OrderedDict
from typing import Any

import numpy as np

_TRANSIENT_IO_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EIO", None),
        getattr(errno, "ESTALE", None),
        getattr(errno, "ETIMEDOUT", None),
    )
    if code is not None
)


def _is_transient_io_error(exc: BaseException) -> bool:
    """Return True only for transient storage I/O errors (e.g. Lustre EIO/ESTALE)."""
    err_no = getattr(exc, "errno", None)
    if err_no in _TRANSIENT_IO_ERRNOS:
        return True
    if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
        msg = str(exc).lower()
        if "input/output error" in msg or "stale file handle" in msg:
            return True
    return False


def _is_ffmpeg_error(exc: BaseException) -> bool:
    try:
        import av

        ffmpeg_err = getattr(av, "FFmpegError", None)
        if ffmpeg_err is not None and isinstance(exc, ffmpeg_err):
            return True
    except Exception:
        pass
    return (
        type(exc).__module__.startswith("av.") and "error" in type(exc).__name__.lower()
    )


class VideoFrameCache:
    """Bounded process-local PyAV readers with LeRobot frame selection."""

    def __init__(
        self,
        max_files: int = 4,
        max_io_retries: int = 4,
        io_retry_delay_s: float = 0.2,
    ) -> None:
        self._readers: OrderedDict[str, Any] = OrderedDict()
        if max_files < 1:
            raise ValueError("Video reader cache must retain at least one file")
        if max_io_retries < 0:
            raise ValueError("max_io_retries must be non-negative")
        if io_retry_delay_s < 0:
            raise ValueError("io_retry_delay_s must be non-negative")
        self.max_files = max_files
        self.max_io_retries = max_io_retries
        self.io_retry_delay_s = io_retry_delay_s

    def _drop_reader(self, path: str) -> None:
        reader = self._readers.pop(path, None)
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass

    def _read_once(self, path: str, timestamp: float, tolerance_s: float) -> np.ndarray:
        import av

        if path not in self._readers:
            reader = av.open(path, metadata_errors="ignore")
            try:
                if reader.streams.video:
                    reader.streams.video[0].codec_context.thread_count = 1
            except Exception:
                try:
                    reader.close()
                except Exception:
                    pass
                raise
            self._readers[path] = reader
            if len(self._readers) > self.max_files:
                _, evicted = self._readers.popitem(last=False)
                try:
                    evicted.close()
                except Exception:
                    pass
        self._readers.move_to_end(path)
        reader = self._readers[path]
        stream = reader.streams.video[0]
        offset = int(round(max(timestamp, 0.0) / stream.time_base))
        reader.seek(offset, backward=True, any_frame=False, stream=stream)
        target = np.float32(timestamp)
        selected = None
        distance = np.float32(np.inf)
        for frame in reader.decode(video=0):
            if frame.pts is None:
                continue
            frame_time = float(frame.pts * frame.time_base)
            candidate = np.abs(target - np.float32(frame_time))
            # Float32 distances and strict updates preserve the first-nearest tie.
            if selected is None or candidate < distance:
                selected, distance = frame, candidate
            if frame_time >= timestamp:
                break
        if selected is None:
            raise ValueError(
                f"No video frames decoded after seeking to {timestamp}s in {path}"
            )
        if not distance < np.float32(tolerance_s):
            raise ValueError(
                f"Closest video frame is {float(distance)}s from {timestamp}s; "
                f"expected less than {tolerance_s}s in {path}"
            )
        return selected.to_rgb().to_ndarray()

    def read(self, path: str, timestamp: float, tolerance_s: float) -> np.ndarray:
        """Return the closest RGB frame using the existing PyAV seek policy.

        Retries transient filesystem I/O errors (e.g. Lustre OSError(EIO)) by
        evicting and reopening the cached PyAV container with bounded backoff.
        """
        path = str(path)
        for attempt in range(self.max_io_retries + 1):
            try:
                return self._read_once(path, timestamp, tolerance_s)
            except Exception as exc:
                is_transient = _is_transient_io_error(exc)
                if not is_transient or attempt >= self.max_io_retries:
                    if is_transient or _is_ffmpeg_error(exc):
                        self._drop_reader(path)
                    raise
                self._drop_reader(path)
                if self.io_retry_delay_s > 0:
                    time.sleep(self.io_retry_delay_s * (2**attempt))
        raise RuntimeError("Unreachable retry state")

    def close(self) -> None:
        """Close all cached video containers; the cache remains reusable."""
        for reader in self._readers.values():
            try:
                reader.close()
            except Exception:
                pass
        self._readers.clear()

    def __getstate__(self) -> dict[str, int | float]:
        return {
            "max_files": self.max_files,
            "max_io_retries": self.max_io_retries,
            "io_retry_delay_s": self.io_retry_delay_s,
        }

    def __setstate__(self, state: dict[str, int | float]) -> None:
        self.__init__(
            int(state["max_files"]),
            max_io_retries=int(state.get("max_io_retries", 4)),
            io_retry_delay_s=float(state.get("io_retry_delay_s", 0.2)),
        )

    def __del__(self) -> None:
        self.close()
