# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Train a compact oracle-conditioned pickup policy and evaluate target switching."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

from prepare_cases import read_json, write_json
from rlinf.envs.sim.molmobot.episode import MolmoBotEpisode
from rlinf.utils.logging import get_logger

HORIZON = 8
WIDTH = 128
SEED = 17
UPDATES = 1000
BATCH_SIZE = 128
LOGGER = get_logger()


def features(state: dict, start: np.ndarray) -> np.ndarray:
    """Describe the target relative to the current tool, independent of world origin."""
    arm = np.asarray(state["qpos9"])
    tcp = np.asarray(state["tcp_world"])[:3, 3]
    target = np.asarray(state["object_pose"])[:3, 3]
    return np.concatenate((arm, target - tcp, start - tcp)).astype(np.float32)


class PickupMLP(nn.Module):
    """Regress joint displacements and classify gripper closedness over a chunk."""

    def __init__(self, input_width: int = 15) -> None:
        super().__init__()
        self.register_buffer("center", torch.zeros(input_width))
        self.register_buffer("scale", torch.ones(input_width))
        self.register_buffer("joint_scale", torch.ones(7))
        self.net = nn.Sequential(
            nn.Linear(input_width, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, HORIZON * 8),
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.net(
            ((observation - self.center) / self.scale).clamp(-8, 8)
        ).reshape(-1, HORIZON, 8)

    def actions(self, observation: torch.Tensor) -> torch.Tensor:
        """Apply residuals to measured joints and recover closedness probabilities."""
        value = self(observation)
        joints = value[..., :7] * self.joint_scale + observation[:, None, :7]
        return torch.cat((joints, value[..., 7:].sigmoid()), dim=-1)


class PickupFlowTransformer(nn.Module):
    """Predict a joint-and-gripper flow field for the entire action chunk."""

    def __init__(self, input_width: int) -> None:
        super().__init__()
        width = 1024
        self.register_buffer("center", torch.zeros(input_width))
        self.register_buffer("scale", torch.ones(input_width))
        self.register_buffer("joint_scale", torch.ones(7))
        self.register_buffer(
            "time_frequencies", 2 ** torch.arange(8, dtype=torch.float32)
        )
        self.condition = nn.Linear(input_width, width)
        self.action = nn.Linear(8, width)
        self.time = nn.Sequential(
            nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.position = nn.Parameter(torch.randn(1, HORIZON + 1, width) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    nhead=16,
                    dim_feedforward=4 * width,
                    dropout=0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(8)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 8)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, observation, noisy_actions, time):
        normalized = ((observation - self.center) / self.scale).clamp(-8, 8)
        angle = time[:, None] * self.time_frequencies * torch.pi
        time_token = self.time(torch.cat((angle.sin(), angle.cos()), dim=-1))
        context = self.condition(normalized) + time_token
        hidden = torch.cat((context[:, None], self.action(noisy_actions)), dim=1)
        hidden = hidden + self.position.to(hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.norm(hidden[:, 1:]))

    def flow_loss(self, observation, target):
        """Match the velocity on the path from Gaussian noise to clean actions."""
        clean = torch.cat(
            (target[..., :7] / self.joint_scale, 2 * target[..., 7:] - 1), dim=-1
        )
        noise = torch.randn_like(clean)
        time = torch.rand(len(clean), device=clean.device)
        mixed = torch.lerp(noise, clean, time[:, None, None])
        velocity = self(observation, mixed, time)
        return F.mse_loss(velocity.float(), clean - noise)

    def actions(self, observation, generator):
        """Integrate ten Euler steps from seeded Gaussian noise."""
        steps = 10
        action = torch.randn(
            (len(observation), HORIZON, 8),
            generator=generator,
            device=observation.device,
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for step in range(steps):
                time = observation.new_full((len(action),), step / steps)
                action = action + self(observation, action, time).float() / steps
        joints = action[..., :7] * self.joint_scale + observation[:, None, :7]
        gripper = ((action[..., 7:] + 1) * 0.5).clamp(0, 1)
        return torch.cat((joints, gripper), dim=-1)


def teacher_examples(teacher: Path) -> dict:
    """Load exact tick-aligned supervision from strict-successful target pairs."""
    report = read_json(teacher / "output" / "RESULTS.json")
    pairs = defaultdict(dict)
    for trial in report["trials"]:
        if not trial["strict_success"]:
            continue
        case = read_json(Path(trial["manifest_path"]))
        intent = case["semantic_intent"]
        selected = intent["selected_target"]
        (other,) = (v for k, v in trial["semantic_objects"].items() if k != selected)
        if not other["strict_success"]:
            pairs[intent["proposal_id"]][selected] = trial
    qualified = {}
    for proposal, targets in sorted(pairs.items()):
        if len(targets) != 2:
            continue
        trials = tuple(targets.values())
        if len({trial["initial_state_sha256"] for trial in trials}) != 1:
            raise ValueError(
                f"Target pair starts from different physics states: {proposal}"
            )
        qualified[proposal] = trials
    if len(qualified) < 2:
        raise ValueError(
            f"Expected at least two complete teacher pairs, found {list(qualified)}"
        )
    return qualified


def tensors(teacher: Path, trials: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair state at tick i with native commands that execute at ticks i+1 onward."""
    observations, actions = [], []
    for trial in trials:
        trace = (
            teacher
            / "output"
            / "traces"
            / trial["case_id"]
            / f"seed_{trial['seed']:010d}.jsonl"
        )
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        if any(row["step"] != tick for tick, row in enumerate(rows)):
            raise ValueError(f"Nonconsecutive native tick trace: {trace}")
        end = next(row["step"] for row in rows if row["strict"])
        start = np.asarray(rows[0]["object_pose"])[:3, 3]
        command = np.asarray(
            [row["command8_closedness"] for row in rows[1 : end + 1]], dtype=np.float32
        )
        for i in range(end - HORIZON + 1):
            observation = features(rows[i], start)
            chunk = command[i : i + HORIZON].copy()
            chunk[:, :7] -= observation[:7]
            observations.append(observation)
            actions.append(chunk)
    return torch.from_numpy(np.stack(observations)), torch.from_numpy(np.stack(actions))


def fit(
    x: torch.Tensor,
    y: torch.Tensor,
    path: Path,
    *,
    updates: int = UPDATES,
    batch_size: int = BATCH_SIZE,
    flow: bool = False,
) -> dict:
    """Fit the action chunk model with train-only normalization."""
    torch.manual_seed(SEED)
    model_type = PickupFlowTransformer if flow else PickupMLP
    model = model_type(x.shape[-1]).to(x.device)
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.02))
    model.joint_scale.copy_(y[..., :7].square().mean(dim=(0, 1)).sqrt().clamp_min(0.01))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4 if flow else 1e-3, fused=flow
    )
    if flow:
        LOGGER.info(
            f"Training Transformer FM with {sum(p.numel() for p in model.parameters()):,} parameters"
        )
    for step in range(updates):
        index = torch.randint(len(x), (batch_size,), device=x.device)
        if flow:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model.flow_loss(x[index], y[index])
        else:
            prediction = model(x[index])
            target = y[index]
            arm_loss = F.smooth_l1_loss(
                prediction[..., :7], target[..., :7] / model.joint_scale
            )
            gripper_loss = F.binary_cross_entropy_with_logits(
                prediction[..., 7], target[..., 7]
            )
            loss = arm_loss + 0.25 * gripper_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % (updates // (12 if flow else 4)) == 0:
            LOGGER.info(f"Update {step + 1}/{updates}: loss={loss.item():.5f}")
    torch.save(model.state_dict(), path)
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "final_loss": loss.item(),
    }


class StatePickupEpisode(MolmoBotEpisode):
    """Use the same native physics and metrics with simulator state observations."""

    def _render_images(self) -> tuple[None, None]:
        return None, None

    def _observation(self) -> dict:
        return self._physical_state()


@torch.inference_mode()
def rollout(job: tuple) -> dict:
    """Exercise one frozen teacher-qualified case using the learned controller."""
    checkpoint, trial, grasp, flow = job
    torch.set_num_threads(1)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_type = PickupFlowTransformer if flow else PickupMLP
    model = model_type(len(weights["center"]))
    model.load_state_dict(weights)
    device = torch.device("cuda" if flow else "cpu")
    model.to(device).eval()
    generator = torch.Generator(device=device).manual_seed(trial["seed"])
    env = StatePickupEpisode(trial["manifest_path"], egl_device_id=0)
    try:
        state, info = env.reset(seed=trial["seed"])
        start = np.asarray(state["object_pose"])[:3, 3]
        while not info["strict_success"] and info["step"] < env.max_native_steps:
            if grasp is None:
                observation = features(state, start)
            else:
                tcp = np.asarray(state["tcp_world"])
                observation = grasp_features(
                    np.asarray(state["qpos9"]),
                    tcp[:3, 3],
                    tcp[:3, :3],
                    grasp[:3, 3],
                    grasp[:3, :3],
                )
            model_input = torch.as_tensor(observation, device=device)[None]
            action = (
                model.actions(model_input, generator)
                if flow
                else model.actions(model_input)
            )
            action = action[0].cpu().numpy()
            state, _, _, _, info = env.step(action)
        if info["initial_state_sha256"] != trial["initial_state_sha256"]:
            raise ValueError(f"Closed-loop initial state differs: {trial['case_id']}")
        selected = env.case["semantic_intent"]["selected_target"]
        correct = info["semantic_objects"][selected]
        (wrong,) = (v for k, v in info["semantic_objects"].items() if k != selected)
        return {
            "case_id": trial["case_id"],
            "seed": trial["seed"],
            **info,
            "correct_contact": correct["ever_any_robot_contact"],
            "wrong_contact": wrong["ever_any_robot_contact"],
            "correct_only_success": info["strict_success"]
            and not wrong["strict_success"],
        }
    finally:
        env.close()


def grasp_features(qpos, tcp_xyz, tcp_rot, grasp_xyz, grasp_rot) -> np.ndarray:
    """Express a fixed grasp pose relative to the current tool frame."""
    inverse = tcp_rot.swapaxes(-2, -1)
    offset = (inverse @ (grasp_xyz - tcp_xyz)[..., None])[..., 0]
    rotation = (inverse @ grasp_rot)[..., :, :2].reshape(*qpos.shape[:-1], 6)
    return np.concatenate((qpos, offset, rotation), axis=-1).astype(np.float32)


def native_windows(path: Path, device: torch.device) -> tuple:
    """Build episode-local command windows with hindsight pre-close TCP conditioning."""
    features_by_episode, actions_by_episode = [], []
    with np.load(path, allow_pickle=False) as data:
        qpos, tcp, action, offset, grasp_index = (
            data[k] for k in ("qpos9", "tcp_base", "actions", "offsets", "grasp_index")
        )
    rotations = Rotation.from_quat(tcp[:, [4, 5, 6, 3]]).as_matrix()
    for lo, hi, grasp in zip(offset[:-1], offset[1:], grasp_index, strict=True):
        n = hi - lo - HORIZON + 1
        if not (n > 0 and 0 <= grasp < hi - lo):
            raise ValueError(
                f"Invalid episode offsets and local grasp index in {path}: {lo}, {hi}, {grasp}"
            )
        grasp += lo
        observed = slice(lo, lo + n)
        windows = np.lib.stride_tricks.sliding_window_view(
            action[lo:hi], HORIZON, axis=0
        )
        window_targets = windows.swapaxes(1, 2).copy()
        window_targets[..., :7] -= qpos[observed, None, :7]
        actions_by_episode.append(window_targets)
        features_by_episode.append(
            grasp_features(
                qpos[observed],
                tcp[observed, :3],
                rotations[observed],
                tcp[grasp, :3],
                rotations[grasp],
            )
        )
    return tuple(
        torch.as_tensor(np.concatenate(items), device=device)
        for items in (features_by_episode, actions_by_episode)
    )


def teacher_grasp(teacher: Path, trial: dict) -> np.ndarray:
    """Read the teacher TCP immediately before the final closure before success."""
    path = (
        teacher
        / "output"
        / "traces"
        / trial["case_id"]
        / f"seed_{trial['seed']:010d}.jsonl"
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    end = next(i for i, row in enumerate(rows) if row["strict"])
    closed = np.array(
        [False] + [row["command8_closedness"][7] >= 0.5 for row in rows[1 : end + 1]]
    )
    close = np.flatnonzero(closed[1:] & ~closed[:-1])[-1]
    return np.asarray(rows[close]["tcp_world"])


def run_scale(run: Path, teacher: Path, flow: bool) -> None:
    """Fit on native MolmoBot episodes and test the learned controller in simulation."""
    data = run / "data"
    device = torch.device("cuda")
    x, y = native_windows(data / "train.npz", device)
    vx, vy = native_windows(data / "val.npz", device)
    updates, batch_size = 6000, 512
    protocol = {
        "data": str(data / "METADATA.json"),
        "train_windows": len(x),
        "val_windows": len(vx),
        "updates": updates,
        "batch_size": batch_size,
        "model": "8-layer width-1024 Transformer with flow matching" if flow else "MLP",
        "optimizer": f"AdamW, lr {3e-4 if flow else 1e-3}, fresh initialization",
        "sampler": "Euler, 10 steps" if flow else None,
        "seed": SEED,
        "input": "qpos9, pre-close grasp position and rotation in current TCP frame",
        "action": "H8 (native 66 ms) joint targets and closedness",
        "teacher": str(teacher),
    }
    write_json(run / "PROTOCOL.json", protocol)
    LOGGER.info(f"Scaled policy protocol: {protocol}")
    checkpoint = run / "small_policy.pt"
    result = fit(x, y, checkpoint, updates=updates, batch_size=batch_size, flow=flow)
    model_type = PickupFlowTransformer if flow else PickupMLP
    model = model_type(x.shape[-1]).to(device).eval()
    model.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location=device)
    )
    with torch.inference_mode():
        if flow:
            generator = torch.Generator(device=device).manual_seed(SEED)
            predicted = torch.cat(
                [model.actions(batch, generator) for batch in vx.split(512)]
            )
        else:
            predicted = model.actions(vx)
        mse = ((predicted[..., :7] - vx[:, None, :7] - vy[..., :7]) ** 2).mean().sqrt()
        grip_accuracy = (
            ((predicted[..., 7] >= 0.5) == (vy[..., 7] >= 0.5)).float().mean()
        )
        result["heldout_native"] = {
            "joint_rmse_rad": mse.item(),
            "gripper_binary_accuracy": grip_accuracy.item(),
        }
    write_json(run / "RESULTS.json", result)
    qualified = teacher_examples(teacher)
    jobs = [
        (checkpoint, trial, teacher_grasp(teacher, trial), flow)
        for pair in qualified.values()
        for trial in pair
    ]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=get_context("spawn")
    ) as executor:
        trials = list(executor.map(rollout, jobs))
    result["closed_loop"] = {
        "trials": trials,
        "correct_contact": sum(t["correct_contact"] for t in trials),
        "wrong_contact": sum(t["wrong_contact"] for t in trials),
        "strict": sum(t["strict_success"] for t in trials),
        "switch_pairs": sum(
            a["correct_only_success"] and b["correct_only_success"]
            for a, b in zip(trials[::2], trials[1::2], strict=True)
        ),
        "pairs": len(qualified),
    }
    write_json(run / "RESULTS.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scale-teacher", type=Path)
    parser.add_argument("--flow", action="store_true")
    args = parser.parse_args()
    if args.scale_teacher is not None:
        run_scale(args.run, args.scale_teacher, args.flow)
        return
    teacher = args.run / "teacher"
    qualified = teacher_examples(teacher)
    names = sorted(qualified)
    heldout = set(names[1::3] or names[-1:])
    sets = {
        "train": {name: qualified[name] for name in names if name not in heldout},
        "heldout": {name: qualified[name] for name in names if name in heldout},
    }
    x, y = tensors(teacher, [t for pair in sets["train"].values() for t in pair])
    protocol = {
        "teacher": str(teacher),
        "train_pairs": sorted(sets["train"]),
        "heldout_pairs": sorted(sets["heldout"]),
        "training_windows": len(x),
        "input": "qpos9 and current/initial oracle target xyz relative to TCP",
        "action": "H8 native tick absolute joint targets and gripper closedness",
        "optimizer": "fresh AdamW, lr=0.001",
        "updates": UPDATES,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "strict": "5 cm lift and 0.5 s hold within 500 native ticks",
    }
    write_json(args.run / "PROTOCOL.json", protocol)
    LOGGER.info(f"Compact policy protocol: {protocol}")
    checkpoint = args.run / "small_policy.pt"
    torch.set_num_threads(2)
    metrics = fit(x, y, checkpoint)
    with ProcessPoolExecutor(
        max_workers=4, mp_context=get_context("spawn")
    ) as executor:
        for label, pairs in sets.items():
            trials = list(
                executor.map(
                    rollout,
                    (
                        (checkpoint, t, None, False)
                        for pair in pairs.values()
                        for t in pair
                    ),
                )
            )
            metrics[label] = {
                "trials": trials,
                "strict": sum(t["strict_success"] for t in trials),
                "contact": sum(t["correct_contact"] for t in trials),
                "wrong_contact": sum(t["wrong_contact"] for t in trials),
                "switch_pairs": sum(
                    a["correct_only_success"] and b["correct_only_success"]
                    for a, b in zip(trials[::2], trials[1::2], strict=True)
                ),
                "pairs": len(pairs),
            }
            write_json(args.run / "RESULTS.json", metrics)
            LOGGER.info(f"Finished {label} closed-loop split: {len(trials)} trials")


if __name__ == "__main__":
    main()
