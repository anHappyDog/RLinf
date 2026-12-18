# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the MuJoCo asset-swap causal intervention evaluator (P1-7)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evaluations.cross_sim import eval_rope3d_vla_closed_loop as ev
from evaluations.cross_sim import mujoco_asset_swap_eval as swap
from rlinf.models.embodiment.rope3d_vla import RoPE3DVlaConfig

_LIBERO_BOWL_XML = Path(
    "/opt/envs/LIBERO/libero/libero/assets/stable_scanned_objects/"
    "akita_black_bowl/akita_black_bowl.xml"
)


def _write_minimal_png(path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (4, 4), color=(30, 30, 30)).save(path)


def test_no_hardcoded_mnt_paths_in_evaluator() -> None:
    src = Path(swap.__file__).read_text(encoding="utf-8")
    assert "/mnt/" not in src


@pytest.mark.parametrize(
    ("mode", "src", "expected"),
    [
        ("anchor_point", None, ("anchor_point", "oracle_t0")),
        ("anchor_point", "oracle_t0", ("anchor_point", "oracle_t0")),
        ("anchor_point", "vllm_point", ("anchor_point", "vllm_point")),
        ("anchor_point", "t0_static_mask", ("anchor_point", "t0_static_mask")),
        ("anchor_point", "per_step_mask", ("anchor_point", "per_step_mask")),
        ("anchor_point", "dynamic_mask", ("anchor_point", "per_step_mask")),
        ("dynamic_mask", None, ("anchor_point", "per_step_mask")),
        ("dynamic_mask", "dynamic_mask", ("anchor_point", "per_step_mask")),
        ("dynamic_mask", "per_step_mask", ("anchor_point", "per_step_mask")),
        ("t0_static_mask", None, ("anchor_point", "t0_static_mask")),
        ("t0_static_mask", "t0_static_mask", ("anchor_point", "t0_static_mask")),
        ("anchor_4pt", None, ("anchor_point", "oracle_t0")),
        ("anchor_4pt", "vllm_point", ("anchor_point", "vllm_point")),
        ("oracle_role", None, ("oracle_role", "oracle_t0")),
    ],
)
def test_normalize_grounding_args(
    mode: str, src: str | None, expected: tuple[str, str]
) -> None:
    assert swap.normalize_grounding_args(mode, src) == expected


@pytest.mark.parametrize(
    ("mode", "src"),
    [
        ("dynamic_mask", "oracle_t0"),
        ("dynamic_mask", "t0_static_mask"),
        ("t0_static_mask", "per_step_mask"),
        ("t0_static_mask", "oracle_t0"),
    ],
)
def test_normalize_grounding_args_rejects_conflicts(mode: str, src: str) -> None:
    with pytest.raises(ValueError, match="conflicts"):
        swap.normalize_grounding_args(mode, src)


@pytest.mark.parametrize(
    ("cli_flags", "cfg_kwargs"),
    [
        (
            ["--grounding-mode", "anchor_point", "--anchor-source", "oracle_t0"],
            {"conditioning_mode": "anchor_point", "points_per_role": 1},
        ),
        (
            ["--grounding-mode", "anchor_4pt"],
            {"conditioning_mode": "anchor_point", "points_per_role": 4},
        ),
        (
            ["--grounding-mode", "t0_static_mask"],
            {"conditioning_mode": "anchor_point", "use_dense_mask": True},
        ),
        (
            ["--grounding-mode", "dynamic_mask"],
            {"conditioning_mode": "anchor_point", "use_dense_mask": True},
        ),
        (
            ["--grounding-mode", "oracle_role", "--text-embed-vlm-path", "dummy_vlm"],
            {"conditioning_mode": "visual_firewall"},
        ),
    ],
)
def test_parse_args_matches_eval_contract(
    cli_flags: list[str], cfg_kwargs: dict[str, object]
) -> None:
    args = swap.parse_args(
        [
            "--ckpt",
            "dummy_ckpt",
            "--asset-xml",
            "dummy_asset.xml",
            "--out-json",
            "out.json",
            *cli_flags,
        ]
    )
    assert args.env == "mujoco_dp"
    assert args.task_suite == "pick_d16"
    assert args.include_distractors is False
    ev._validate_eval_contract(RoPE3DVlaConfig(**cfg_kwargs), args)


def test_parse_args_distractor_and_suite_toggles() -> None:
    base = ["--ckpt", "c", "--asset-xml", "a.xml", "--out-json", "o.json"]
    a1 = swap.parse_args(
        [*base, "--include-distractors", "--task-suite", "rim_grasp_pick"]
    )
    assert a1.include_distractors is True
    assert a1.task_suite == "rim_grasp_pick"
    a2 = swap.parse_args([*base, "--no-include-distractors"])
    assert a2.include_distractors is False


def test_normalize_and_measure_mjcf_dual_geom(tmp_path: Path) -> None:
    asset_dir = tmp_path / "src_asset"
    asset_dir.mkdir()
    _write_minimal_png(asset_dir / "tex.png")
    xml_path = asset_dir / "test_bowl.xml"
    xml_path.write_text(
        """<mujoco model="test_bowl">
  <asset>
    <texture name="t0" type="2d" file="tex.png" />
    <material name="m0" texture="t0" />
  </asset>
  <worldbody>
    <body>
      <body name="object" pos="0 -0.1 0">
        <geom type="cylinder" pos="0 0 0.025" size="0.05 0.025" contype="0" conaffinity="0" group="1" material="m0" />
        <geom type="box" pos="0 0 0.005" size="0.04 0.04 0.003" group="0" rgba="0.8 0.8 0.8 0.3" density="200" />
        <geom type="box" pos="0.045 0 0.030" size="0.005 0.02 0.02" group="0" rgba="0.8 0.8 0.8 0.3" density="200" />
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "work"
    meta = swap.normalize_and_measure_mjcf(xml_path, out_dir)
    assert meta["asset_body"] == "object"
    assert meta["description"] == "test bowl"
    assert meta["n_visual_geoms"] == 1
    assert meta["n_collision_geoms"] == 2
    assert meta["zmin_m"] == pytest.approx(0.002, abs=1e-4)
    assert meta["bound_max_xyz_m"][2] == pytest.approx(0.050, abs=1e-4)
    assert meta["mass_kg"] > 0.0

    norm_tree = ET.parse(meta["normalized_xml"])
    obj = norm_tree.find(".//body[@name='object']")
    assert obj is not None
    assert obj.get("pos") == "0 0 0"
    tex = norm_tree.find(".//texture")
    assert tex is not None and Path(tex.get("file", "")).is_absolute()
    geoms = obj.findall("geom")
    assert geoms[0].get("group") == "1"
    for cg in geoms[1:]:
        assert cg.get("group") == "3"
        assert cg.get("rgba") == "0 0 0 0"
        assert cg.get("conaffinity") == "15"


def test_normalize_and_measure_mjcf_single_geom_stays_visible(tmp_path: Path) -> None:
    xml_path = tmp_path / "block.xml"
    xml_path.write_text(
        """<mujoco model="block">
  <worldbody>
    <body name="cube_body" pos="0.05 0 0">
      <geom type="box" size="0.02 0.02 0.02" group="0" rgba="0.8 0.2 0.2 1" density="500" />
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    meta = swap.normalize_and_measure_mjcf(xml_path, tmp_path / "out")
    assert meta["asset_body"] == "cube_body"
    assert meta["n_visual_geoms"] == 0
    assert meta["n_collision_geoms"] == 1
    assert meta["zmin_m"] == pytest.approx(-0.02, abs=1e-4)
    norm_geom = ET.parse(meta["normalized_xml"]).find(".//geom")
    assert norm_geom is not None
    assert norm_geom.get("group") == "0"


def test_normalize_and_measure_mjcf_negative_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        swap.normalize_and_measure_mjcf(tmp_path / "missing.xml", tmp_path / "w")

    bad_mesh = tmp_path / "bad_mesh.xml"
    bad_mesh.write_text(
        '<mujoco><asset><mesh file="nope.msh"/></asset><worldbody><body name="object">'
        '<geom type="box" size="0.01 0.01 0.01"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Referenced MJCF mesh"):
        swap.normalize_and_measure_mjcf(bad_mesh, tmp_path / "w")

    no_body = tmp_path / "no_body.xml"
    no_body.write_text(
        '<mujoco><worldbody><body name="other"><geom type="box" size="0.01 0.01 0.01"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found"):
        swap.normalize_and_measure_mjcf(no_body, tmp_path / "w", body_name="missing")


@pytest.mark.skipif(
    not _LIBERO_BOWL_XML.is_file(), reason="LIBERO akita_black_bowl asset unavailable"
)
def test_normalize_real_libero_akita_black_bowl(tmp_path: Path) -> None:
    meta = swap.normalize_and_measure_mjcf(_LIBERO_BOWL_XML, tmp_path)
    assert meta["asset_body"] == "object"
    assert meta["n_visual_geoms"] == 1
    assert meta["n_collision_geoms"] == 40
    assert 0.10 <= meta["span_xyz_m"][0] <= 0.12
    assert 0.10 <= meta["span_xyz_m"][1] <= 0.12
    assert 0.045 <= meta["span_xyz_m"][2] <= 0.060
    assert 0.0 <= meta["zmin_m"] <= 0.005
    assert meta["mass_kg"] > 0.02

    tree = ET.parse(meta["normalized_xml"])
    obj = tree.find(".//body[@name='object']")
    assert obj is not None and obj.get("pos") == "0 0 0"
    col_groups = {
        g.get("group")
        for g in obj.findall("geom")
        if not (g.get("contype") == "0" and g.get("conaffinity") == "0")
    }
    assert col_groups == {"3"}


def test_swap_target_in_layout_filters_distractors_and_resamples_pad_edge(
    tmp_path: Path,
) -> None:
    try:
        from evaluations.cross_sim import eval_three_module_closed_loop as e3m

        e3m._ensure_vla_sim_datagen_importable()
        from vla_sim_datagen.scene.builder import PlacedObjectSpec
        from vla_sim_datagen.scene.catalog import ObjectAsset
    except ImportError as exc:
        pytest.skip(f"vla_sim_datagen unavailable in this venv: {exc}")

    xml_path = tmp_path / "wide_bowl.xml"
    xml_path.write_text(
        '<mujoco><worldbody><body name="object">'
        '<geom type="box" pos="0 0 0.025" size="0.055 0.055 0.025" density="200"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    swapped_asset, _ = swap.prepare_swapped_mjcf_asset(xml_path, tmp_path / "norm")

    small_asset = ObjectAsset(
        asset_id="small",
        description="red cube",
        color="red",
        shape="cube",
        category="box",
        half_extents=np.array([0.015, 0.015, 0.015]),
        rgba=(0.8, 0.2, 0.2, 1.0),
        bound_min_xyz=np.array([-0.015, -0.015, -0.015]),
        bound_max_xyz=np.array([0.015, 0.015, 0.015]),
        zmin_m=-0.015,
    )

    class _FakeSurface:
        def __init__(self, flat_at_origin: bool) -> None:
            self.flat_at_origin = flat_at_origin
            self.params = {
                "table_rotation": np.eye(3).tolist(),
                "table_normal": [0.0, 0.0, 1.0],
            }

        def is_footprint_flat(self, xy: np.ndarray, radius_m: float) -> bool:
            if (
                not self.flat_at_origin
                and float(np.linalg.norm(xy - np.array([0.40, 0.0]))) < 0.01
            ):
                return False
            return True

        def support_surface_z(self, x: float, y: float) -> float:
            return 0.05

    dp_cfg = SimpleNamespace(
        workspace=SimpleNamespace(
            workspace_xy_min=(0.31, -0.18),
            workspace_xy_max=(0.52, 0.18),
            min_object_separation_m=0.025,
        ),
        task=SimpleNamespace(task_type="pick"),
    )

    def _make_layout() -> SimpleNamespace:
        return SimpleNamespace(
            target_name="item_0",
            prompt="Pick up the red cube.",
            objects=[
                PlacedObjectSpec(
                    "item_0",
                    small_asset,
                    np.array([0.40, 0.0, 0.065]),
                    np.array([1.0, 0.0, 0.0, 0.0]),
                    is_target=True,
                ),
                PlacedObjectSpec(
                    "item_1",
                    small_asset,
                    np.array([0.44, 0.0, 0.065]),  # overlaps wide bowl!
                    np.array([1.0, 0.0, 0.0, 0.0]),
                ),
                PlacedObjectSpec(
                    "item_2",
                    small_asset,
                    np.array([0.40, 0.16, 0.065]),  # well clear!
                    np.array([1.0, 0.0, 0.0, 0.0]),
                ),
            ],
            critical_corners_world=[],
        )

    # 1. Without distractors: keeps exact XY, drops distractors.
    lay1 = _make_layout()
    res1 = swap.swap_target_in_layout(
        lay1,
        swapped_asset,
        _FakeSurface(True),
        dp_cfg,
        ep_seed=42,
        include_distractors=False,
    )
    assert res1 is False
    assert len(lay1.objects) == 1
    assert np.allclose(lay1.objects[0].pos[:2], [0.40, 0.0])
    assert lay1.objects[0].pos[2] == pytest.approx(0.0503, abs=1e-4)
    assert lay1.prompt == "Pick up the wide bowl."

    # 2. With distractors: drops overlapping item_1, keeps clear item_2.
    lay2 = _make_layout()
    swap.swap_target_in_layout(
        lay2,
        swapped_asset,
        _FakeSurface(True),
        dp_cfg,
        ep_seed=42,
        include_distractors=True,
    )
    assert [o.name for o in lay2.objects] == ["item_0", "item_2"]

    # 3. Pad edge: resamples to a flat XY cleanly.
    lay3 = _make_layout()
    res3 = swap.swap_target_in_layout(
        lay3,
        swapped_asset,
        _FakeSurface(False),
        dp_cfg,
        ep_seed=42,
        include_distractors=False,
    )
    assert res3 is True
    assert not np.allclose(lay3.objects[0].pos[:2], [0.40, 0.0])


def test_summarize_report_computes_wilson_and_stability() -> None:
    args = swap.parse_args(
        ["--ckpt", "c", "--asset-xml", "bowl.xml", "--out-json", "out.json"]
    )
    meta = {"asset_id": "bowl", "mass_kg": 0.046}
    eps = [
        {
            "success": True,
            "failure_bucket": "success",
            "stability": {
                "settle_stable": True,
                "settle_dz_mm": 0.1,
                "post_settle_speed_mps": 0.0001,
                "tilt_deg_from_table": 0.05,
                "t0_ext_target_mask_px": 2500,
                "t0_wrist_target_mask_px": 9000,
            },
            "latency": {
                k: {"mean_ms": 5.0, "p50_ms": 5.0, "p95_ms": 5.0}
                for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
            },
        },
        {
            "success": False,
            "failure_bucket": "grasp_fail",
            "stability": {
                "settle_stable": True,
                "settle_dz_mm": -0.2,
                "post_settle_speed_mps": 0.0002,
                "tilt_deg_from_table": 0.12,
                "t0_ext_target_mask_px": 1800,
                "t0_wrist_target_mask_px": 6000,
            },
            "latency": {
                k: {"mean_ms": 7.0, "p50_ms": 7.0, "p95_ms": 7.0}
                for k in ("depth_ms", "vlm_ms", "policy_ms", "total_ms")
            },
        },
    ]
    rep = swap.summarize_report(args, meta, eps)
    assert rep["env"] == "mujoco_asset_swap"
    assert rep["n_episodes"] == 2
    assert rep["success_count"] == 1
    assert rep["success_rate_pct"] == 50.0
    assert rep["wilson_ci95"] is not None and len(rep["wilson_ci95"]) == 2
    assert rep["stability_summary"]["all_stable"] is True
    assert rep["stability_summary"]["max_abs_settle_dz_mm"] == 0.2
    assert rep["stability_summary"]["min_t0_ext_target_mask_px"] == 1800
    assert rep["stability_summary"]["min_t0_wrist_target_mask_px"] == 6000
