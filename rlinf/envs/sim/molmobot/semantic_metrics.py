# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Motion and contact scoring for dual-target pickup evaluations."""

from dataclasses import dataclass


@dataclass
class TargetScore:
    """Accumulate metrics for a single declared object."""

    ever_any_robot_contact: bool = False
    max_lift_m: float = 0.0
    strict_success: bool = False
    max_hold_s: float = 0.0
    hold_start: float | None = None


class SemanticMetrics:
    """Score each candidate independently from native physics."""

    def __init__(
        self,
        model,
        mujoco,
        targets: list[dict],
        robot: int,
        lift_m: float,
        hold_s: float,
    ) -> None:
        self.robot = robot
        self.lift_m = lift_m
        self.hold_s = hold_s
        self.targets = {}
        self.scores = {}
        self.ever_both_contact = False
        for target in targets:
            name = target["name"]
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body < 0:
                raise ValueError(f"Semantic target body is missing: {name}")
            self.targets[body] = (name, target["start_pose"][2])
            self.scores[name] = TargetScore()

    def record(self, model, data) -> None:
        """Update per-object native contact, lift and continuous hold."""
        roots, geom_bodies = model.body_rootid, model.geom_bodyid
        partners = {body: set() for body in self.targets}
        for contact in data.contact:
            a = roots[geom_bodies[contact.geom1]]
            b = roots[geom_bodies[contact.geom2]]
            if a != b:
                if a in partners:
                    partners[a].add(b)
                if b in partners:
                    partners[b].add(a)
        for body, (name, height) in self.targets.items():
            score = self.scores[name]
            touches = partners[body]
            score.ever_any_robot_contact |= self.robot in touches
            lift = float(data.xpos[body, 2] - height)
            score.max_lift_m = max(score.max_lift_m, lift)
            if touches == {self.robot} and lift >= self.lift_m:
                if score.hold_start is None:
                    score.hold_start = float(data.time)
                score.max_hold_s = max(score.max_hold_s, data.time - score.hold_start)
                score.strict_success |= score.max_hold_s >= self.hold_s
            else:
                score.hold_start = None
        self.ever_both_contact |= all(self.robot in p for p in partners.values())

    def report(self) -> dict:
        """Return only aggregate metrics, leaving internal phase state private."""
        return {
            "semantic_objects": {
                name: {
                    "ever_any_robot_contact": score.ever_any_robot_contact,
                    "max_lift_m": score.max_lift_m,
                    "strict_success": score.strict_success,
                    "max_hold_s": score.max_hold_s,
                }
                for name, score in self.scores.items()
            },
            "ever_both_targets_robot_contact_same_tick": self.ever_both_contact,
        }
