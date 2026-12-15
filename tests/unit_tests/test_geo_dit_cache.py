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

"""Unit tests for D18 bbox projection, MoGe-2 int8/RGB quantization, and shard I/O."""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

_SFT_DIR = Path(__file__).resolve().parents[2] / "examples" / "sft"
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))

from extract_d18_moge2_cache import (  # noqa: E402
    SHARD_STREAMS,
    ShardWriter,
    _flush_completed_episodes,
    _pop_frames,
    compute_episode_cameras,
    decode_normal_i8,
    decode_rel_depth_i8,
    encode_normal_i8,
    encode_rel_depth_i8,
    encode_rgb_u8,
    finalize_cache,
    open_shard_memmap,
    pad_batch_for_static_shape,
    parse_args,
    project_obb_xyxy_norm,
    resolve_shard_ids,
    shard_filename,
    shard_slice,
)


def test_normal_quantization_roundtrip_under_half_degree():
    gen = torch.Generator().manual_seed(42)
    raw = torch.randn(4, 32, 48, 3, generator=gen)
    unit = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    unit[0, :4, :4] = 0.0

    q = encode_normal_i8(unit, (32, 48))
    assert q.dtype == torch.int8
    assert q.shape == (4, 3, 32, 48)
    assert torch.all(q[0, :, :4, :4] == 0)

    rec = decode_normal_i8(q, renormalize=True).permute(0, 2, 3, 1)
    valid = unit.norm(dim=-1) > 0.5
    cos = (unit[valid] * rec[valid]).sum(dim=-1).clamp(-1.0, 1.0)
    angles_deg = torch.rad2deg(torch.acos(cos))
    assert float(angles_deg.max()) < 0.5
    assert float(angles_deg.mean()) < 0.25

    q_ds = encode_normal_i8(unit.permute(0, 3, 1, 2), (16, 24))
    assert q_ds.shape == (4, 3, 16, 24)
    norms = decode_normal_i8(q_ds, renormalize=False).norm(dim=1)
    assert float(norms[norms > 0.1].min()) > 0.98


def test_rel_depth_quantization_roundtrip_and_scale_invariance():
    gen = torch.Generator().manual_seed(7)
    depth = torch.exp(torch.randn(3, 32, 48, generator=gen) * 0.6 + 0.2)
    mask = torch.ones((3, 32, 48), dtype=torch.bool)
    mask[0, :6, :6] = False
    depth[0, :6, :6] = float("inf")
    depth[1, 0, 0] = float("nan")
    mask[2] = False

    q = encode_rel_depth_i8(depth, mask, (32, 48))
    assert q.dtype == torch.int8
    assert q.shape == (3, 1, 32, 48)
    assert torch.all(q[0, 0, :6, :6] == 0)
    assert q[1, 0, 0, 0].item() == 0
    assert torch.all(q[2] == 0)

    rec = decode_rel_depth_i8(q)
    for b in (0, 1):
        valid = mask[b] & torch.isfinite(depth[b]) & (depth[b] > 0)
        log_d = torch.log(depth[b][valid].clamp_min(1e-4))
        med = torch.median(log_d)
        mad = torch.median(torch.abs(log_d - med))
        expected = torch.clamp((log_d - med) / (mad + 1e-4), -4.0, 4.0)
        assert float(torch.abs(rec[b, 0][valid] - expected).max()) < 0.035

    assert torch.equal(q, encode_rel_depth_i8(depth * 3.7, mask, (32, 48)))
    q_ds = encode_rel_depth_i8(depth, mask, (16, 24))
    assert q_ds.shape == (3, 1, 16, 24)
    assert torch.all(q_ds[2] == 0)


def test_encode_rgb_u8_and_static_batch_padding():
    img_u8 = torch.randint(0, 256, (3, 3, 24, 32), dtype=torch.uint8)
    assert torch.equal(encode_rgb_u8(img_u8, (24, 32)), img_u8)
    assert torch.equal(encode_rgb_u8(img_u8.float() / 255.0, (24, 32)), img_u8)

    down = encode_rgb_u8(img_u8, (12, 16))
    assert down.dtype == torch.uint8
    assert down.shape == (3, 3, 12, 16)

    x = torch.arange(5 * 3 * 4 * 4, dtype=torch.float32).view(5, 3, 4, 4)
    padded, n_valid = pad_batch_for_static_shape(x, 8)
    assert n_valid == 5
    assert padded.shape == (8, 3, 4, 4)
    assert torch.equal(padded[:5], x)
    assert torch.equal(padded[5], x[4])
    assert torch.equal(padded[7], x[4])

    same, n_same = pad_batch_for_static_shape(x, 5)
    assert n_same == 5 and torch.equal(same, x)
    with pytest.raises(ValueError, match="exceeds"):
        pad_batch_for_static_shape(x, 4)


def test_project_obb_xyxy_norm_exact_and_edge_cases():
    cam = np.eye(4, dtype=np.float64)
    fx, fy, cx, cy = 800.0, 800.0, 640.0, 360.0
    img_wh = (1280, 720)
    signs = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float64,
    )
    corners = np.array([0.1, -0.05, 1.0]) + signs * np.array([0.04, 0.03, 0.02])
    box, valid = project_obb_xyxy_norm(corners, cam, (fx, fy, cx, cy), img_wh)
    assert valid is True
    u_all = fx * corners[:, 0] / corners[:, 2] + cx
    v_all = fy * corners[:, 1] / corners[:, 2] + cy
    expected = [
        u_all.min() / 1280.0,
        v_all.min() / 720.0,
        u_all.max() / 1280.0,
        v_all.max() / 720.0,
    ]
    assert np.allclose(box, expected, atol=1e-9)

    cam_rot = np.eye(4, dtype=np.float64)
    cam_rot[:3, :3] = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
    )
    cam_rot[:3, 3] = np.array([0.0, 0.0, 0.5], dtype=np.float64)
    corners_rot = np.array([1.0, 0.0, 0.5]) + signs * np.array([0.02, 0.05, 0.05])
    box_rot, valid_rot = project_obb_xyxy_norm(
        corners_rot, cam_rot, (fx, fy, cx, cy), img_wh
    )
    assert valid_rot is True
    assert math.isclose(0.5 * (box_rot[0] + box_rot[2]), 0.5, abs_tol=1e-9)
    assert math.isclose(0.5 * (box_rot[1] + box_rot[3]), 0.5, abs_tol=1e-9)

    corners_behind = corners.copy()
    corners_behind[:, 2] = -0.5
    _, valid_behind = project_obb_xyxy_norm(
        corners_behind, cam, (fx, fy, cx, cy), img_wh
    )
    assert valid_behind is False

    corners_edge = np.array([0.8, 0.0, 1.0]) + signs * np.array([0.1, 0.05, 0.02])
    box_edge, valid_edge = project_obb_xyxy_norm(
        corners_edge, cam, (fx, fy, cx, cy), img_wh
    )
    assert valid_edge is True
    assert all(0.0 <= v <= 1.0 for v in box_edge)
    assert box_edge[2] == 1.0


def test_cross_episode_batching_and_6stream_shard_roundtrip(tmp_path: Path):
    geo_hw = (12, 16)
    input_hw = (252, 448)
    num_shards = 2
    batch_size = 7  # Intentionally non-divisible by 3*frames to test straddling.
    rng = np.random.default_rng(123)
    frame_counts = [3, 5, 4, 2, 6]
    ep_metas = []
    expected: dict[int, dict[str, np.ndarray]] = {}
    for i, frames in enumerate(frame_counts):
        ep_metas.append(
            {
                "ep_idx": i,
                "catalog_id": f"pick:ep_{i:03d}",
                "episode_id": f"ep_{i:03d}",
                "frames": frames,
                "data_file": f"/data/ep_{i:03d}/episode.parquet",
                "bbox_primary_xyxy": [0.1, 0.2, 0.3, 0.4],
                "bbox_aux_xyxy": [0.2, 0.3, 0.4, 0.5],
                "valid_bbox": True,
            }
        )
        expected[i] = {
            "primary": rng.integers(
                -127, 128, size=(frames, 4, *geo_hw), dtype=np.int8
            ),
            "aux": rng.integers(-127, 128, size=(frames, 4, *geo_hw), dtype=np.int8),
            "wrist": rng.integers(-127, 128, size=(frames, 4, *geo_hw), dtype=np.int8),
            "primary_rgb": rng.integers(
                0, 256, size=(frames, 3, *geo_hw), dtype=np.uint8
            ),
            "aux_rgb": rng.integers(0, 256, size=(frames, 3, *geo_hw), dtype=np.uint8),
            "wrist_rgb": rng.integers(
                0, 256, size=(frames, 3, *geo_hw), dtype=np.uint8
            ),
        }
    (tmp_path / "episode_meta.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in ep_metas), encoding="utf-8"
    )

    for sid in range(num_shards):
        s, e = shard_slice(len(ep_metas), num_shards, sid)
        with ShardWriter(
            tmp_path, sid, num_shards, geo_hw, input_hw, num_tokens=768
        ) as writer:
            in_geo: deque[np.ndarray] = deque()
            in_rgb: deque[np.ndarray] = deque()
            out_geo: deque[np.ndarray] = deque()
            out_rgb: deque[np.ndarray] = deque()
            in_flight: deque[dict] = deque()
            in_len = 0
            out_len = 0
            for ep in ep_metas[s:e]:
                arrs = expected[ep["ep_idx"]]
                g_stack = np.concatenate(
                    [arrs["primary"], arrs["aux"], arrs["wrist"]], axis=0
                )
                r_stack = np.concatenate(
                    [arrs["primary_rgb"], arrs["aux_rgb"], arrs["wrist_rgb"]], axis=0
                )
                in_geo.append(g_stack)
                in_rgb.append(r_stack)
                in_len += int(g_stack.shape[0])
                in_flight.append(ep)
                while in_len >= batch_size:
                    gb, taken = _pop_frames(in_geo, batch_size)
                    rb, _ = _pop_frames(in_rgb, batch_size)
                    in_len -= taken
                    out_geo.append(gb)
                    out_rgb.append(rb)
                    out_len += taken
                    out_len = _flush_completed_episodes(
                        writer, in_flight, out_geo, out_rgb, out_len
                    )
            if in_len > 0:
                gb, taken = _pop_frames(in_geo, in_len)
                rb, _ = _pop_frames(in_rgb, in_len)
                in_len -= taken
                out_geo.append(gb)
                out_rgb.append(rb)
                out_len += taken
                out_len = _flush_completed_episodes(
                    writer, in_flight, out_geo, out_rgb, out_len
                )
            assert not in_flight and in_len == 0 and out_len == 0
            meta = writer.commit()
        assert meta["complete"] is True
        assert meta["input_hw"] == list(input_hw)
        assert meta["num_tokens"] == 768
        assert set(meta["files"].keys()) == set(SHARD_STREAMS.keys())
        assert not list(tmp_path.glob("*.tmp*"))

    manifest = finalize_cache(tmp_path, tmp_path / "src_ds", num_shards)
    assert manifest["complete"] is True
    assert manifest["num_episodes"] == len(ep_metas)
    assert manifest["total_frames"] == sum(frame_counts)
    assert manifest["geo_hw"] == list(geo_hw)
    assert manifest["input_hw"] == list(input_hw)
    assert manifest["num_tokens"] == 768

    index_rows = [
        json.loads(ln)
        for ln in (tmp_path / "episode_index.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [r["ep_idx"] for r in index_rows] == list(range(len(ep_metas)))
    for row in index_rows:
        sid = row["shard_id"]
        off = row["shard_frame_offset"]
        n = row["frames"]
        sh_total = manifest["shards"][sid]["total_frames"]
        for stream in SHARD_STREAMS:
            got = open_shard_memmap(tmp_path, sid, stream, sh_total, geo_hw)[
                off : off + n
            ]
            assert np.array_equal(got, expected[row["ep_idx"]][stream])

    bad_rgb = tmp_path / shard_filename(1, "wrist_rgb")
    bad_rgb.write_bytes(bad_rgb.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="byte size mismatch"):
        finalize_cache(tmp_path, tmp_path / "src_ds", num_shards)


def test_shard_writer_cleans_tmp_on_error_and_shard_id_resolution(tmp_path: Path):
    with pytest.raises(ValueError, match="expected"):
        with ShardWriter(tmp_path, 0, 1, (8, 8), (252, 448), num_tokens=768) as writer:
            bad = np.zeros((2, 4, 8, 8), dtype=np.float32)
            writer.append_episode(
                {
                    "ep_idx": 0,
                    "catalog_id": "x:0",
                    "episode_id": "0",
                    "data_file": "a",
                    "frames": 2,
                    "bbox_primary_xyxy": [0, 0, 1, 1],
                    "bbox_aux_xyxy": [0, 0, 1, 1],
                },
                dict.fromkeys(SHARD_STREAMS, bad),
            )
    assert not list(tmp_path.glob("*.tmp*"))
    assert resolve_shard_ids(6, "0,2,5", None, None) == [0, 2, 5]
    assert resolve_shard_ids(6, None, 1, 3) == [1, 4]
    with pytest.raises(ValueError):
        resolve_shard_ids(4, "4", None, None)


def test_compute_episode_cameras_writes_only_cameras_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import extract_d18_moge2_cache as cache_mod

    args = parse_args(
        [
            "--mode",
            "cameras",
            "--dataset-dir",
            str(tmp_path / "ds"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.mode == "cameras"

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sentinels = {
        "episode_meta.jsonl": '{"ep_idx":0}\n',
        "episode_index.jsonl": '{"shard_id":0,"ep_idx":0}\n',
        "manifest.json": '{"complete":true}\n',
        "shard_000_primary.i8": "binary-placeholder",
    }
    for name, content in sentinels.items():
        (out_dir / name).write_text(content, encoding="utf-8")

    fake_metas = [
        {
            "ep_idx": 0,
            "catalog_id": "d18:ep_0000",
            "frames": 10,
            "bbox_primary_xyxy": [0.1, 0.2, 0.3, 0.4],
            "primary_cam2base_cv": np.eye(4).tolist(),
            "aux_cam2base_cv": np.eye(4).tolist(),
            "primary_intrinsics": [900.0, 900.0, 640.0, 360.0],
            "aux_intrinsics": [880.0, 880.0, 640.0, 360.0],
            "calib_size": [1280, 720],
        },
        {
            "ep_idx": 1,
            "catalog_id": "d18:ep_0001",
            "frames": 12,
            "bbox_primary_xyxy": [0.2, 0.2, 0.4, 0.5],
            "primary_cam2base_cv": np.eye(4).tolist(),
            "aux_cam2base_cv": np.eye(4).tolist(),
            "primary_intrinsics": [910.0, 910.0, 640.0, 360.0],
            "aux_intrinsics": [870.0, 870.0, 640.0, 360.0],
            "calib_size": [1280, 720],
        },
    ]
    monkeypatch.setattr(
        cache_mod, "_replay_dataset_episodes", lambda *a, **kw: fake_metas
    )

    summary = compute_episode_cameras(
        tmp_path / "ds", out_dir, datagen_root=tmp_path, workers=2
    )
    assert summary["total_episodes"] == 2
    cam_path = out_dir / "episode_cameras.jsonl"
    assert cam_path.is_file()
    rows = [
        json.loads(ln)
        for ln in cam_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 2
    expected_keys = {
        "ep_idx",
        "catalog_id",
        "primary_cam2base_cv",
        "aux_cam2base_cv",
        "primary_intrinsics",
        "aux_intrinsics",
        "calib_size",
    }
    for row in rows:
        assert set(row.keys()) == expected_keys

    # Existing cache files must remain completely untouched.
    for name, content in sentinels.items():
        assert (out_dir / name).read_text(encoding="utf-8") == content
    assert not list(out_dir.glob("*.tmp*"))
