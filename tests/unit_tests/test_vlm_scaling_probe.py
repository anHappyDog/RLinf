# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``evaluations.cross_sim.vlm_scaling_probe``."""

from __future__ import annotations

import numpy as np
import pytest

from evaluations.cross_sim.vlm_scaling_probe import (
    ParsedGrounding,
    aggregate_records,
    box_iou_xyxy,
    build_protocol_request,
    format_summary_markdown,
    parse_grounding_response,
    score_prediction_against_mask,
)


def test_parse_bbox_0_to_1000_and_think_strip() -> None:
    raw = '<think>reasoning...</think>\n```json\n{"bbox_2d": [100, 200, 300, 400]}\n```'
    parsed = parse_grounding_response(raw, image_hw=(360, 640))
    assert parsed.valid is True
    assert parsed.visible is True
    assert parsed.abstained is False
    assert parsed.bbox == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert parsed.grasp_point is None
    assert parsed.point == pytest.approx((0.2, 0.3))


def test_parse_pixel_coords_and_regex_fallback() -> None:
    raw = "Target is at [160, 180, 1280, 720] in pixels."
    parsed = parse_grounding_response(raw, image_hw=(720, 1280))
    assert parsed.valid is True
    assert parsed.bbox == pytest.approx((160 / 1280, 180 / 720, 1.0, 1.0))

    raw_01 = '{"bbox_2d": [0.25, 0.25, 0.75, 0.75]}'
    parsed_01 = parse_grounding_response(raw_01)
    assert parsed_01.valid is True
    assert parsed_01.bbox == pytest.approx((0.25, 0.25, 0.75, 0.75))


def test_parse_wrist_explicit_grasp_point_and_abstain() -> None:
    raw_ok = (
        '{"visible": true, "bbox_2d": [200, 100, 600, 500], "grasp_point": [350, 250]}'
    )
    ok = parse_grounding_response(raw_ok, allow_abstain=True)
    assert ok.valid is True
    assert ok.visible is True
    assert ok.abstained is False
    assert ok.bbox == pytest.approx((0.2, 0.1, 0.6, 0.5))
    assert ok.grasp_point == pytest.approx((0.35, 0.25))
    assert ok.point == pytest.approx((0.35, 0.25))

    raw_abs = '{"visible": false, "bbox_2d": null, "grasp_point": null}'
    abstained = parse_grounding_response(raw_abs, allow_abstain=True)
    assert abstained.valid is True
    assert abstained.visible is False
    assert abstained.abstained is True
    assert abstained.bbox is None
    assert abstained.point is None

    # When abstain is disallowed (ext_only), null bbox with visible=false is invalid.
    disallowed = parse_grounding_response(raw_abs, allow_abstain=False)
    assert disallowed.valid is False
    assert disallowed.abstained is False

    raw_broken_label = (
        '```json\n[\n\t{"bbox_2d": [484, 421, 516, 467], '
        '"label": "target: \\"green cube.\\", "visible": true, '
        '"grasp_point": [500, 444]}\n]\n```'
    )
    recovered = parse_grounding_response(raw_broken_label, allow_abstain=True)
    assert recovered.valid is True
    assert recovered.bbox == pytest.approx((0.484, 0.421, 0.516, 0.467))
    assert recovered.grasp_point == pytest.approx((0.5, 0.444))
    assert recovered.point == pytest.approx((0.5, 0.444))


def test_parse_malformed_and_inverted_boxes() -> None:
    for bad in (
        "",
        "no coordinates here",
        '{"bbox_2d": [500, 500, 200, 600]}',
        '{"bbox_2d": [-10, 10, 50, 50]}',
        '{"bbox_2d": [10, 20, 30]}',
    ):
        parsed = parse_grounding_response(bad)
        assert parsed.valid is False
        assert parsed.bbox is None


def test_box_iou_xyxy() -> None:
    assert box_iou_xyxy((0.0, 0.0, 0.5, 0.5), (0.0, 0.0, 0.5, 0.5)) == pytest.approx(
        1.0
    )
    assert box_iou_xyxy((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.8, 0.8)) == pytest.approx(
        0.0
    )
    # 0.2x0.2 overlap over two 0.4x0.4 boxes => 0.04 / (0.16 + 0.16 - 0.04) = 1/7
    assert box_iou_xyxy((0.0, 0.0, 0.4, 0.4), (0.2, 0.2, 0.6, 0.6)) == pytest.approx(
        1.0 / 7.0
    )


def test_score_prediction_against_nonconvex_mask_and_abstain() -> None:
    # 100x100 L-shaped mask: top bar [10:20, 10:60] + left bar [10:60, 10:20].
    # Tight GT bbox is (0.1, 0.1, 0.6, 0.6), whose center (0.35, 0.35) is OFF mask!
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:20, 10:60] = True
    mask[10:60, 10:20] = True

    pred = ParsedGrounding(
        valid=True,
        visible=True,
        abstained=False,
        bbox=(0.1, 0.1, 0.6, 0.6),
        grasp_point=(0.15, 0.15),
        point=(0.15, 0.15),
    )
    scored = score_prediction_against_mask(mask, pred)
    assert scored["valid_parse"] is True
    assert scored["center_on_target_mask"] is True
    assert scored["bbox_center_on_target_mask"] is False
    assert scored["box_contains_target_centroid"] is True
    assert scored["box_iou_with_gt_bbox"] == pytest.approx(1.0)

    abs_pred = ParsedGrounding(True, False, True, None, None, None)
    abs_scored = score_prediction_against_mask(mask, abs_pred)
    assert abs_scored["valid_parse"] is True
    assert abs_scored["abstained"] is True
    assert abs_scored["center_on_target_mask"] is False
    assert abs_scored["box_contains_target_centroid"] is False
    assert abs_scored["box_iou_with_gt_bbox"] == pytest.approx(0.0)


def test_build_protocol_request_and_aggregation() -> None:
    rgb = np.zeros((3, 32, 48, 3), dtype=np.uint8)
    p_ext, v_ext, abs_ext = build_protocol_request(
        "ext_only", rgb, "Pick up the red cube.", "m"
    )
    assert v_ext == 0 and abs_ext is False
    assert (
        sum(1 for c in p_ext["messages"][0]["content"] if c["type"] == "image_url") == 1
    )

    p_wri, v_wri, abs_wri = build_protocol_request(
        "wrist_closeup", rgb, "Pick up the red cube.", "m"
    )
    assert v_wri == 1 and abs_wri is True
    assert (
        sum(1 for c in p_wri["messages"][0]["content"] if c["type"] == "image_url") == 1
    )

    p_dual, v_dual, abs_dual = build_protocol_request(
        "dual_view", rgb, "Pick up the red cube.", "m"
    )
    assert v_dual == 1 and abs_dual is True
    assert p_dual["messages"][0]["role"] == "system"
    assert (
        sum(1 for c in p_dual["messages"][-1]["content"] if c["type"] == "image_url")
        == 2
    )

    recs = [
        {
            "valid_parse": True,
            "abstained": False,
            "has_explicit_grasp_point": True,
            "center_on_target_mask": True,
            "bbox_center_on_target_mask": True,
            "box_contains_target_centroid": True,
            "box_iou_with_gt_bbox": 0.8,
            "center_err_px": 4.0,
            "latency_ms": 50.0,
        },
        {
            "valid_parse": True,
            "abstained": True,
            "has_explicit_grasp_point": False,
            "center_on_target_mask": False,
            "bbox_center_on_target_mask": False,
            "box_contains_target_centroid": False,
            "box_iou_with_gt_bbox": 0.0,
            "center_err_px": None,
            "latency_ms": 100.0,
        },
    ]
    agg = aggregate_records(recs)
    assert agg["n_scenes"] == 2
    assert agg["valid_parse_rate"] == pytest.approx(1.0)
    assert agg["abstain_rate"] == pytest.approx(0.5)
    assert agg["center_on_target_mask_rate"] == pytest.approx(0.5)
    assert agg["center_on_target_mask_rate_answered"] == pytest.approx(1.0)
    assert agg["box_iou_with_gt_bbox"] == pytest.approx(0.4)

    md = format_summary_markdown(
        [
            {
                "model_name": "Qwen3.5-2B",
                "model_weights_gb": 4.0,
                "peak_gpu_mem_gb": 16.0,
                "protocols": {
                    "ext_only": {
                        "overall": agg,
                        "by_condition": {"ms3_single_cube_dz0": agg},
                    }
                },
            }
        ]
    )
    assert "Qwen3.5-2B" in md
    assert "ms3_single_cube_dz0" in md
