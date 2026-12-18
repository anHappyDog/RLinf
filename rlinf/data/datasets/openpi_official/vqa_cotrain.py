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

"""PaliGemma prefix-LM VQA / referring co-training dataset and loader."""

from __future__ import annotations

import io
import json
import os
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler


def _letterbox_geometry(
    cur_w: int, cur_h: int, target_w: int, target_h: int
) -> tuple[int, int, int, int]:
    ratio = max(cur_w / target_w, cur_h / target_h)
    rw, rh = int(cur_w / ratio), int(cur_h / ratio)
    return rw, rh, max(0, int((target_w - rw) / 2)), max(0, int((target_h - rh) / 2))


def resize_with_pad_rgb(
    image: Image.Image | np.ndarray, target_height: int = 224, target_width: int = 224
) -> np.ndarray:
    """Letterbox an RGB image to ``(target_height, target_width, 3)`` uint8."""
    pil = image if isinstance(image, Image.Image) else Image.fromarray(image)
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    cur_w, cur_h = pil.size
    if cur_w == target_width and cur_h == target_height:
        return np.array(pil, dtype=np.uint8, copy=True)
    rw, rh, pad_w, pad_h = _letterbox_geometry(
        cur_w, cur_h, target_width, target_height
    )
    resized = pil.resize((rw, rh), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    canvas.paste(resized, (pad_w, pad_h))
    return np.array(canvas, dtype=np.uint8, copy=True)


def bbox_to_letterbox_loc_tokens(
    bbox_xyxy: tuple[float, float, float, float] | list[float],
    orig_width: int,
    orig_height: int,
    *,
    target_size: int = 224,
) -> str:
    """Map original ``(x1, y1, x2, y2)`` pixels to letterbox ``<locY1><locX1><locY2><locX2>``."""
    if orig_width <= 0 or orig_height <= 0 or target_size <= 0:
        raise ValueError(
            f"Expected positive dimensions, got {(orig_width, orig_height, target_size)}."
        )
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    x1, x2 = (min(max(v, 0.0), float(orig_width)) for v in (x1, x2))
    y1, y2 = (min(max(v, 0.0), float(orig_height)) for v in (y1, y2))
    if x2 < x1 or y2 < y1:
        raise ValueError(f"Invalid bbox_xyxy with inverted corners: {bbox_xyxy!r}")
    rw, rh, pad_w, pad_h = _letterbox_geometry(
        orig_width, orig_height, target_size, target_size
    )
    sx, sy = rw / float(orig_width), rh / float(orig_height)
    coords = (pad_h + y1 * sy, pad_w + x1 * sx, pad_h + y2 * sy, pad_w + x2 * sx)
    bins = [min(1023, max(0, int(round(c / target_size * 1023.0)))) for c in coords]
    return "".join(f"<loc{b:04d}>" for b in bins)


def encode_vlm_sample(
    sp_tokenizer: Any, prompt: str, answer: str, max_token_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode ``(prompt, answer)`` into PaliGemma prefix-LM tokens and masks."""
    if max_token_len < 4:
        raise ValueError(f"Expected max_token_len >= 4, got {max_token_len}.")
    prompt_clean, answer_clean = prompt.strip(), answer.strip()
    if not answer_clean:
        raise ValueError("VLM co-training sample answer must be non-empty.")

    nl_ids = list(sp_tokenizer.encode("\n", add_bos=False))
    prompt_ids = list(sp_tokenizer.encode(prompt_clean, add_bos=True)) + nl_ids
    answer_ids = list(sp_tokenizer.encode(answer_clean, add_bos=False, add_eos=True))

    max_ans = max(1, max_token_len - 1 - len(nl_ids))
    if len(answer_ids) > max_ans:
        answer_ids = answer_ids[: max_ans - 1] + [int(sp_tokenizer.eos_id())]
    max_prompt = max_token_len - len(answer_ids)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[: max(1, max_prompt - len(nl_ids))] + nl_ids

    n_prompt, total = len(prompt_ids), len(prompt_ids) + len(answer_ids)
    tokens = np.zeros(max_token_len, dtype=np.int64)
    prompt_mask, ar_mask, loss_mask = (
        np.zeros(max_token_len, dtype=bool) for _ in range(3)
    )
    tokens[:total] = prompt_ids + answer_ids
    prompt_mask[:total] = True
    ar_mask[n_prompt:total] = True
    loss_mask[n_prompt:total] = True
    return tokens, prompt_mask, ar_mask, loss_mask


def resolve_vlm_ce_manifest(data_path: str | Path) -> Path:
    """Resolve a manifest JSONL file from either a file path or directory."""
    path = Path(data_path).expanduser()
    candidate = path if path.is_file() else path / "train.jsonl"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"VLM CE manifest not found at {candidate}.")


class DistributedVlmCeSampler(Sampler[int]):
    """Deterministic rank-sharded sampler keyed by ``(seed, epoch, step, rank)``."""

    def __init__(
        self,
        dataset_len: int,
        *,
        world_size: int = 1,
        rank: int = 0,
        batch_size: int = 1,
        seed: int = 0,
    ) -> None:
        if dataset_len <= 0 or batch_size <= 0:
            raise ValueError(
                f"Expected positive dataset_len/batch_size, got {(dataset_len, batch_size)}."
            )
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank/world_size: {(rank, world_size)}.")
        self.dataset_len = int(dataset_len)
        self.world_size, self.rank = int(world_size), int(rank)
        self.batch_size, self.seed = int(batch_size), int(seed)
        self.epoch, self.step_offset = 0, 0
        stride = self.world_size * self.batch_size
        self.total_size = ((self.dataset_len + stride - 1) // stride) * stride
        self.num_samples = self.total_size // self.world_size

    def set_epoch(self, epoch: int, *, step_offset: int = 0) -> None:
        self.epoch = int(epoch)
        self.step_offset = max(0, int(step_offset))

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch)
        perm = rng.permutation(self.dataset_len)
        indices = (
            np.concatenate((perm, np.resize(perm, self.total_size - self.dataset_len)))
            if self.total_size > self.dataset_len
            else perm
        )
        rank_indices = indices[self.rank : self.total_size : self.world_size]
        start = (self.step_offset * self.batch_size) % self.num_samples
        if start:
            rank_indices = np.concatenate((rank_indices[start:], rank_indices[:start]))
        return iter(rank_indices.tolist())

    def __len__(self) -> int:
        return self.num_samples


class VlmCeDataset(Dataset):
    """Unified JSONL dataset supporting file paths and offset-indexed binary blobs."""

    def __init__(
        self,
        data_path: str | Path,
        *,
        max_token_len: int = 128,
        image_size: int = 224,
        tokenizer: Any | None = None,
        max_open_blobs: int = 32,
    ) -> None:
        self.manifest_path = resolve_vlm_ce_manifest(data_path)
        self.root = self.manifest_path.parent
        self.max_token_len, self.image_size = int(max_token_len), int(image_size)
        if int(max_open_blobs) < 1:
            raise ValueError(f"Expected max_open_blobs >= 1, got {max_open_blobs}.")
        self.max_open_blobs = int(max_open_blobs)
        self._tokenizer = tokenizer
        self._blob_fds: OrderedDict[str, int] = OrderedDict()

        with self.manifest_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for raw in handle if (line := raw.strip())]
        for idx, row in enumerate(rows, start=1):
            if "prompt" not in row or "answer" not in row:
                raise ValueError(
                    f"{self.manifest_path}:{idx} missing 'prompt' or 'answer'."
                )
            if "image_path" not in row and not (
                "blob" in row and "offset" in row and "length" in row
            ):
                raise ValueError(
                    f"{self.manifest_path}:{idx} requires 'image_path' or blob metadata."
                )
        if not rows:
            raise ValueError(f"VLM CE manifest {self.manifest_path} contains 0 rows.")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_blob_fds"] = OrderedDict()
        state["_tokenizer"] = None
        return state

    def close(self) -> None:
        fds = getattr(self, "_blob_fds", None)
        if not fds:
            return
        for fd in list(fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        fds.clear()

    def __del__(self) -> None:
        self.close()

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else self.root / p

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from openpi.models.tokenizer import PaligemmaTokenizer

            self._tokenizer = PaligemmaTokenizer(self.max_token_len)._tokenizer
        return self._tokenizer

    def _load_image(self, row: dict[str, Any]) -> np.ndarray:
        if "blob" in row:
            key = str(row["blob"])
            fd = self._blob_fds.get(key)
            if fd is None:
                fd = os.open(str(self._resolve_path(key)), os.O_RDONLY)
                self._blob_fds[key] = fd
                while len(self._blob_fds) > self.max_open_blobs:
                    _, evicted_fd = self._blob_fds.popitem(last=False)
                    try:
                        os.close(evicted_fd)
                    except OSError:
                        pass
            else:
                self._blob_fds.move_to_end(key)
            length, offset = int(row["length"]), int(row["offset"])
            chunks: list[bytes] = []
            read = 0
            while read < length:
                chunk = os.pread(fd, length - read, offset + read)
                if not chunk:
                    raise EOFError(
                        f"Short pread from {key}: expected {length}B, got {read}B"
                    )
                chunks.append(chunk)
                read += len(chunk)
            src: Any = io.BytesIO(chunks[0] if len(chunks) == 1 else b"".join(chunks))
        else:
            src = self._resolve_path(str(row["image_path"]))
        with Image.open(src) as img:
            return resize_with_pad_rgb(img, self.image_size, self.image_size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[int(index)]
        tokens, prompt_mask, ar_mask, loss_mask = encode_vlm_sample(
            self._get_tokenizer(),
            str(row["prompt"]),
            str(row["answer"]),
            self.max_token_len,
        )
        return {
            "image": {"base_0_rgb": self._load_image(row)},
            "image_mask": {"base_0_rgb": True},
            "state": np.zeros(1, dtype=np.float32),
            "tokenized_prompt": tokens,
            "tokenized_prompt_mask": prompt_mask,
            "token_ar_mask": ar_mask,
            "token_loss_mask": loss_mask,
        }


def build_vlm_ce_dataloader(
    data_path: str | Path,
    *,
    batch_size: int = 2,
    max_token_len: int = 128,
    world_size: int = 1,
    rank: int = 0,
    seed: int = 0,
    num_workers: int = 2,
    prefetch_factor: int = 2,
    tokenizer: Any | None = None,
) -> DataLoader:
    """Build a distributed DataLoader for VLM prefix CE co-training."""
    dataset = VlmCeDataset(data_path, max_token_len=max_token_len, tokenizer=tokenizer)
    sampler = DistributedVlmCeSampler(
        len(dataset),
        world_size=world_size,
        rank=rank,
        batch_size=batch_size,
        seed=seed,
    )
    workers = max(0, int(num_workers))
    extra = {"prefetch_factor": max(1, int(prefetch_factor))} if workers > 0 else {}
    return DataLoader(
        dataset=dataset,
        batch_size=int(batch_size),
        sampler=sampler,
        drop_last=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers > 0 else None,
        **extra,
    )
