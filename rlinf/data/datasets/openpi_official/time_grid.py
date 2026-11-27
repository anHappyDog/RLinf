# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resample already aligned absolute qtargets on a physical command clock."""

import numpy as np

PHYSICAL_TIME_GRID = {
    "version": 1,
    "target_hz": 16.0,
    "window_seconds": 1.0,
    "action_horizon": 16,
    "offsets": "k/16 seconds, k=0..15; final command covers the last grid cell",
    "anchor": "already paired source command; no additional action shift",
    "joints": "linear interpolation of physical absolute joint qtargets",
    "gripper": "zero-order hold of the latest source closedness command",
    "max_source_gap_periods": 1.5,
    "clock_fps_relative_tolerance": 0.1,
    "clock_fps_estimator": "mean non-gap source interval",
    "validity": "anchor-connected valid source interval per action dimension",
    "tail": "repeat the last connected valid value with loss mask false",
}


def physical_qtarget_recipe(native_recipe: dict) -> dict:
    """Version the target representation independently of source data files."""
    return {
        **native_recipe,
        "name": "canonical_qtarget_physical_v1",
        "target_hz": PHYSICAL_TIME_GRID["target_hz"],
        "offsets": PHYSICAL_TIME_GRID["offsets"],
        "selection": "physical joint interpolation and gripper zero-order hold",
        "tail": PHYSICAL_TIME_GRID["tail"],
    }


def resample_qtarget_actions(
    actions: np.ndarray,
    timestamps: np.ndarray,
    anchor_index: int,
    *,
    source_fps: float,
    action_horizon: int = 16,
    target_hz: float = 16.0,
    core_range: tuple[int, int] | list[int] | None = None,
    supervision_mask: np.ndarray | None = None,
    dimension_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return absolute targets, per-dimension validity and target timestamps.

    Timestamps locate commands already paired with their observation. Joint
    interpolation and gripper holds stop at core boundaries, missing supervision,
    invalid dimensions, or clock gaps; later valid rows never reconnect a chunk.
    """
    actions = np.asarray(actions)
    clock = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if actions.shape != (len(clock), 8) or not 0 <= anchor_index < len(clock):
        raise ValueError(
            "Expected aligned [N,8] actions, [N] clock and an in-range anchor"
        )
    if source_fps <= 0 or not np.isfinite(source_fps):
        raise ValueError(f"Expected a positive finite source FPS, found {source_fps}")
    if action_horizon != 16 or target_hz != 16.0:
        raise ValueError("Physical qtargets require H16 at 16Hz over one second")
    intervals = np.diff(clock)
    if not np.isfinite(clock).all() or np.any(intervals <= 0):
        raise ValueError("Expected strictly increasing finite source timestamps")
    period = 1.0 / source_fps
    max_gap = PHYSICAL_TIME_GRID["max_source_gap_periods"] * period
    regular_intervals = intervals[intervals <= max_gap]
    # Quantized source clocks can alternate intervals around their true period.
    measured_period = (
        np.mean(regular_intervals if len(regular_intervals) else intervals)
        if len(intervals)
        else period
    )
    if len(intervals) and not np.isclose(
        measured_period,
        period,
        rtol=PHYSICAL_TIME_GRID["clock_fps_relative_tolerance"],
        atol=1e-7,
    ):
        raise ValueError(
            f"Source timestamp mean non-gap period {measured_period:.9g}s "
            f"differs from declared {source_fps:.9g}Hz ({period:.9g}s)"
        )
    times = (
        clock[anchor_index] + np.arange(action_horizon, dtype=np.float64) / target_hz
    )
    stop = min(int(np.searchsorted(clock, times[-1], side="left")), len(clock) - 1) + 1
    source_valid = np.isfinite(actions[anchor_index:stop])
    indices = np.arange(anchor_index, stop)
    if core_range is not None:
        lo, hi = core_range
        if not 0 <= lo <= hi <= len(clock):
            raise ValueError(f"Expected an in-episode core range, found {core_range}")
        source_valid &= ((indices >= lo) & (indices < hi))[:, None]
    if supervision_mask is not None:
        supervision_mask = np.asarray(supervision_mask).reshape(-1)
        if supervision_mask.shape != clock.shape:
            raise ValueError("Supervision validity must match the source clock")
        source_valid &= supervision_mask[anchor_index:stop, None].astype(bool)
    if dimension_mask is not None:
        dimension_mask = np.asarray(dimension_mask)
        if dimension_mask.shape != actions.shape:
            raise ValueError("Dimension validity must match source action8")
        source_valid &= dimension_mask[anchor_index:stop].astype(bool)
    gaps = intervals[anchor_index : stop - 1] > max_gap
    source_valid[1:] &= ~gaps[:, None]
    connected = np.logical_and.accumulate(source_valid, axis=0)
    ends = anchor_index + connected.sum(axis=0) - 1
    targets = np.empty((action_horizon, 8), dtype=np.float32)
    mask = np.zeros(targets.shape, dtype=bool)
    for dimension, end in enumerate(ends):
        if end < anchor_index:
            value = actions[anchor_index, dimension]
            targets[:, dimension] = value if np.isfinite(value) else 0.0
            continue
        source_times = clock[anchor_index : end + 1]
        values = actions[anchor_index : end + 1, dimension]
        if dimension == 7:
            selected = np.searchsorted(source_times, times, side="right") - 1
            targets[:, dimension] = values[np.clip(selected, 0, len(values) - 1)]
        else:
            targets[:, dimension] = np.interp(times, source_times, values)
        mask[:, dimension] = times <= source_times[-1] + 1e-8
    return targets, mask, times
