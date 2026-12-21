#!/usr/bin/env python3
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
"""FR3 real-robot evaluation launcher, hot-prompt controller, and daily aggregator."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = "Pick up the green cube."
DEFAULT_MAX_STEPS = 296
NVME_CACHE_ROOT = Path("/var/tmp/fr3_models_nvme")
CAM_SETUP = {
    2: "right_green_cube",
    3: "right_three_cam",
}

_TRIAL_START_RE = re.compile(r"FR3_EVAL_TRIAL_START\s+(\{.*\})")
_FIRST_CLOSE_RE = re.compile(r"FR3_FIRST_CLOSE\s+(\{.*\})")
_KEY_START_RE = re.compile(r"Key 'a' pressed; starting rollout\.")
_KEY_SUCCESS_RE = re.compile(r"Key 'c': success\.")
_KEY_FAILURE_RE = re.compile(r"Key 'b': failure\.")
_HOMED_IDLE_RE = re.compile(r"Arms homed and idle\.")
_EVAL_TABLE_RE = re.compile(r"\bnum_trajectories=\d+\b")
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def align_max_steps(max_steps: int, chunk: int) -> int:
    """Align max_steps down to a complete action chunk."""
    if max_steps < chunk:
        raise ValueError(f"--max-steps ({max_steps}) must be >= --chunk ({chunk})")
    return (max_steps // chunk) * chunk


def resolve_paths(eval_root_override: Path | None = None) -> dict[str, Path]:
    """Resolve runtime directories from script location or explicit override."""
    if eval_root_override is not None:
        eval_root = Path(eval_root_override).resolve()
        pickup_root = eval_root.parent
    elif os.environ.get("FR3_EVAL_ROOT"):
        eval_root = Path(os.environ["FR3_EVAL_ROOT"]).resolve()
        pickup_root = eval_root.parent
    else:
        script_dir = Path(__file__).resolve().parent
        # Direct 4090 deployment layout: <pickup>/evaluations/eval_fr3.py
        if (script_dir.parent / "rlinf" / "evaluations").is_dir():
            eval_root = script_dir
            pickup_root = script_dir.parent
        else:
            # Repo-local layout: <pickup>/rlinf/evaluations/realworld/eval_fr3.py
            pickup_root = next(
                (
                    p
                    for p in script_dir.parents
                    if (p / "rlinf" / "evaluations").is_dir()
                ),
                script_dir.parent,
            )
            eval_root = pickup_root / "evaluations"
    return {
        "eval_root": eval_root,
        "pickup_root": pickup_root,
        "base_dir": pickup_root.parent,
        "models_dir": pickup_root / "models",
        "repo_dir": pickup_root / "rlinf",
        "prompt_file": eval_root / "current_prompt.txt",
    }


def short_model_name(name: str) -> str:
    """Strip timestamp/project prefix to produce a readable checkpoint alias."""
    stripped = re.sub(r"^\d{8}(?:T\d{6}Z)?_pickup_molmobot\d*-", "", name)
    return stripped or name


def _normalize_tokens(text: str) -> list[str]:
    norm = text.lower()
    norm = re.sub(
        r"(?:^|[-_])ep(\d+)\b", lambda m: f"_epoch{int(m.group(1)):02d}", norm
    )
    return [tok for tok in re.split(r"[^a-z0-9]+", norm) if tok]


def list_models(models_dir: Path) -> list[Path]:
    """Return available published checkpoint directories sorted newest-first."""
    if not models_dir.is_dir():
        return []
    candidates = [
        p for p in models_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    return sorted(candidates, key=lambda p: p.name, reverse=True)


def resolve_model(query: str, models_dir: Path) -> Path:
    """Resolve a 1-based index, exact name, or unambiguous fuzzy alias."""
    models = list_models(models_dir)
    if not models:
        raise FileNotFoundError(f"No model directories found in {models_dir}")
    if query.isdigit():
        idx = int(query)
        if 1 <= idx <= len(models):
            return models[idx - 1]
        raise ValueError(f"Model index {idx} out of range 1..{len(models)}")
    for m in models:
        if m.name == query or short_model_name(m.name) == query:
            return m
    q_low = query.lower()
    sub_matches = [m for m in models if q_low in m.name.lower()]
    if len(sub_matches) == 1:
        return sub_matches[0]
    q_tokens = _normalize_tokens(query)
    tok_matches = []
    for m in models:
        m_tokens = set(_normalize_tokens(m.name))
        if all(tok in m_tokens for tok in q_tokens):
            tok_matches.append(m)
    if len(tok_matches) == 1:
        return tok_matches[0]
    matches = tok_matches or sub_matches
    if len(matches) > 1:
        options = ", ".join(short_model_name(m.name) for m in matches)
        raise ValueError(f"Ambiguous model query {query!r}; matches: {options}")
    available = ", ".join(short_model_name(m.name) for m in models[:8])
    raise FileNotFoundError(
        f"Model {query!r} not found under {models_dir}. Recent: {available}"
    )


def slugify_prompt(prompt: str, max_len: int = 28) -> str:
    """Create a filesystem-safe slug summarizing the task prompt."""
    body = re.sub(r"^pick up (?:the )?", "", prompt.strip().lower())
    slug = re.sub(r"[^a-z0-9]+", "-", body).strip("-")
    if not slug:
        slug = "task"
    return slug[:max_len].strip("-")


def read_live_prompt(prompt_file: Path) -> str | None:
    """Read current live prompt file if non-empty."""
    if not prompt_file.is_file():
        return None
    text = prompt_file.read_text(encoding="utf-8").strip()
    return text or None


def write_live_prompt(prompt_file: Path, text: str) -> str:
    """Atomically write the live prompt file."""
    cleaned = " ".join(text.strip().splitlines()).strip()
    if not cleaned:
        raise ValueError("Prompt text must be non-empty")
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = prompt_file.with_suffix(".tmp")
    tmp.write_text(f"{cleaned}\n", encoding="utf-8")
    os.replace(tmp, prompt_file)
    return cleaned


class TrialLogParser:
    """Streaming parser for FR3 evaluation logs.

    Outcome contract:
      - ``success``: user pressed 'c'.
      - ``failure``: user pressed 'b'.
      - ``timeout``: episode ended by reaching max_episode_steps (arm homed for
        next trial, next trial started, or final Evaluation table printed) without
        pressing 'b'/'c'. Counted as failure in ``completed``.
      - ``aborted``: active trial was interrupted mid-rollout (Ctrl-C or crash).
        Excluded from ``completed``.
    """

    def __init__(self, default_prompt: str) -> None:
        self.default_prompt = default_prompt
        self.last_prompt = default_prompt
        self.trials: list[dict[str, Any]] = []
        self.active: dict[str, Any] | None = None

    def _new_active(self, episode: int | None = None) -> dict[str, Any]:
        return {
            "trial": int(episode) if episode is not None else (len(self.trials) + 1),
            "prompt": self.last_prompt,
            "outcome": "aborted",
            "first_close": False,
            "first_close_info": None,
        }

    def feed_line(self, raw_line: str) -> dict[str, Any] | None:
        """Process one log line; return the trial dict if a trial just finished."""
        line = raw_line.rstrip("\r\n")
        finished: dict[str, Any] | None = None

        m_start = _TRIAL_START_RE.search(line)
        if m_start:
            try:
                payload = json.loads(m_start.group(1))
            except json.JSONDecodeError:
                payload = {}
            if self.active is not None:
                self.active["outcome"] = "timeout"
                self.trials.append(self.active)
                finished = self.active
            self.last_prompt = str(payload.get("prompt") or self.last_prompt)
            ep = payload.get("episode")
            self.active = self._new_active(int(ep) if ep is not None else None)
            return finished

        if _KEY_START_RE.search(line):
            if self.active is None:
                self.active = self._new_active()
            return None

        m_fc = _FIRST_CLOSE_RE.search(line)
        if m_fc and self.active is not None:
            try:
                fc_payload = json.loads(m_fc.group(1))
            except json.JSONDecodeError:
                fc_payload = {"raw": m_fc.group(1)}
            self.active["first_close"] = True
            self.active["first_close_info"] = fc_payload
            return None

        if _KEY_SUCCESS_RE.search(line):
            if self.active is None:
                return None
            tr = self.active
            tr["outcome"] = "success"
            self.trials.append(tr)
            self.active = None
            return tr

        if _KEY_FAILURE_RE.search(line):
            if self.active is None:
                return None
            tr = self.active
            tr["outcome"] = "failure"
            self.trials.append(tr)
            self.active = None
            return tr

        if _HOMED_IDLE_RE.search(line) or _EVAL_TABLE_RE.search(line):
            if self.active is not None:
                self.active["outcome"] = "timeout"
                tr = self.active
                self.trials.append(tr)
                self.active = None
                return tr
            return None

        return None

    def snapshot_trials(
        self, include_active_as_aborted: bool = False
    ) -> list[dict[str, Any]]:
        """Return finished trials, optionally appending an unfinished trial as aborted."""
        if include_active_as_aborted and self.active is not None:
            aborted = dict(self.active)
            aborted["outcome"] = "aborted"
            return [*self.trials, aborted]
        return list(self.trials)


def parse_eval_log(log_path: Path, default_prompt: str) -> list[dict[str, Any]]:
    """Parse per-trial start, hot-swapped prompt, outcome, timeout, and first-close."""
    parser = TrialLogParser(default_prompt)
    if not log_path.is_file():
        return []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            parser.feed_line(raw_line)
    return parser.snapshot_trials(include_active_as_aborted=True)


def summarize_trials(
    trials: list[dict[str, Any]], fallback_prompt: str
) -> dict[str, Any]:
    """Summarize outcomes overall and grouped by per-trial prompt."""
    by_prompt: dict[str, dict[str, int]] = {}
    total_succ = 0
    total_fail_b = 0
    total_timeout = 0
    total_aborted = 0
    total_fc = 0
    for tr in trials:
        p = str(tr.get("prompt") or fallback_prompt)
        bucket = by_prompt.setdefault(
            p,
            {
                "success": 0,
                "failure_key_b": 0,
                "timeout": 0,
                "failure": 0,
                "aborted": 0,
                "incomplete": 0,
                "first_close": 0,
            },
        )
        out = tr.get("outcome")
        if out == "success":
            total_succ += 1
            bucket["success"] += 1
        elif out == "failure":
            total_fail_b += 1
            bucket["failure_key_b"] += 1
            bucket["failure"] += 1
        elif out == "timeout":
            total_timeout += 1
            bucket["timeout"] += 1
            bucket["failure"] += 1
        else:
            total_aborted += 1
            bucket["aborted"] += 1
            bucket["incomplete"] += 1
        if tr.get("first_close"):
            total_fc += 1
            bucket["first_close"] += 1

    total_fail = total_fail_b + total_timeout
    return {
        "success": total_succ,
        "failure_key_b": total_fail_b,
        "timeout": total_timeout,
        "failure": total_fail,
        "completed": total_succ + total_fail,
        "aborted": total_aborted,
        "incomplete": total_aborted,
        "first_close": total_fc,
        "by_prompt": by_prompt,
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _load_runs_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            records.append(json.loads(s))
    return records


def _write_runs_jsonl(jsonl_path: Path, records: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    _atomic_write(jsonl_path, text)


def _upsert_run_record(jsonl_path: Path, record: dict[str, Any]) -> None:
    records = _load_runs_jsonl(jsonl_path)
    run_id = record["run_id"]
    for idx, existing in enumerate(records):
        if existing.get("run_id") == run_id:
            records[idx] = record
            _write_runs_jsonl(jsonl_path, records)
            return
    records.append(record)
    _write_runs_jsonl(jsonl_path, records)


def _format_cam_label(
    cams: int, blackout_cameras: list[str] | tuple[str, ...] | None
) -> str:
    blackout = tuple(sorted(str(c) for c in (blackout_cameras or ()) if c))
    return f"{int(cams)}cam" + (f" (no-{'/'.join(blackout)})" if blackout else "")


def _format_summary_markdown(
    title: str,
    records: list[dict[str, Any]],
    include_date_col: bool,
) -> str:
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in records:
        by_prompt = rec.get("by_prompt") or {}
        if not by_prompt and int(rec.get("completed", 0)) == 0:
            continue
        if not by_prompt:
            by_prompt = {
                rec["prompt"]: {
                    "success": int(rec.get("success", 0)),
                    "failure_key_b": int(
                        rec.get("failure_key_b", rec.get("failure", 0))
                    ),
                    "timeout": int(rec.get("timeout", 0)),
                    "failure": int(rec.get("failure", 0)),
                    "first_close": int(rec.get("first_close", 0)),
                }
            }
        for prompt, stats in by_prompt.items():
            succ_i = int(stats.get("success", 0))
            fail_b_i = int(stats.get("failure_key_b", stats.get("failure", 0)))
            to_i = int(stats.get("timeout", 0))
            fail_tot = int(stats.get("failure", fail_b_i + to_i))
            if fail_tot < fail_b_i + to_i:
                fail_tot = fail_b_i + to_i
            comp = succ_i + fail_tot
            if comp <= 0:
                continue
            cam_label = _format_cam_label(int(rec["cams"]), rec.get("blackout_cameras"))
            key = (rec["model_short"], cam_label, prompt)
            agg = grouped.setdefault(
                key,
                {
                    "success": 0,
                    "failure_key_b": 0,
                    "timeout": 0,
                    "completed": 0,
                    "first_close": 0,
                    "runs": 0,
                    "latest": "",
                    "notes": [],
                },
            )
            agg["success"] += succ_i
            agg["failure_key_b"] += fail_b_i
            agg["timeout"] += to_i
            agg["completed"] += comp
            agg["first_close"] += int(stats.get("first_close", 0))
            agg["runs"] += 1
            stamp = f"{rec['date']} {rec['timestamp'][11:16]}"
            if stamp > agg["latest"]:
                agg["latest"] = stamp
            note = str(rec.get("note") or "").strip()
            if note and note not in agg["notes"]:
                agg["notes"].append(note)

    lines = [
        f"# {title}",
        "",
        f"Updated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Note: Timeouts (`to`) count as failures in `Completed` and `Rate`; only mid-trial interrupts count as `abt`.",
        "",
        "## Model × Setup × Prompt Summary",
        "",
        "| Model | Cams | Prompt | Success / Completed | Rate | Fail (b/to) | First-Close | Runs | Latest | Notes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    if not grouped:
        lines.append("| (none) | - | - | 0 / 0 | - | 0/0 | 0 | 0 | - | - |")
    else:
        sorted_items = sorted(
            grouped.items(),
            key=lambda kv: (
                kv[0][1],
                kv[0][2],
                -(kv[1]["success"] / max(kv[1]["completed"], 1)),
                kv[0][0],
            ),
        )
        for (model_short, cam_label, prompt), agg in sorted_items:
            succ = agg["success"]
            comp = agg["completed"]
            rate = f"{(100.0 * succ / comp):.1f}%"
            fail_str = f"{agg['failure_key_b']}/{agg['timeout']}"
            notes = "; ".join(agg["notes"]) or "-"
            lines.append(
                f"| `{model_short}` | {cam_label} | {prompt} | {succ} / {comp} | {rate} | "
                f"{fail_str} | {agg['first_close']} / {comp} | {agg['runs']} | {agg['latest']} | {notes} |"
            )

    lines.extend(["", "## Chronological Run Log", ""])
    if include_date_col:
        lines.append(
            "| Date | Run | Model | Cams | Prompt(s) | Result | Fail (b/to) | FC | Status | Note |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
    else:
        lines.append(
            "| Time | Run | Model | Cams | Prompt(s) | Result | Fail (b/to) | FC | Status | Note |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")

    if not records:
        lines.append("| - | (no runs yet) | - | - | - | - | - | - | - | - |")
    else:
        for rec in records:
            succ = int(rec.get("success", 0))
            comp = int(rec.get("completed", 0))
            fail_b = int(rec.get("failure_key_b", rec.get("failure", 0)))
            to = int(rec.get("timeout", 0))
            abt = int(rec.get("aborted", rec.get("incomplete", 0)))
            rate = f"{(100.0 * succ / comp):.1f}%" if comp > 0 else "-"
            res_str = f"{succ}/{comp} ({rate})" + (f" +{abt}abt" if abt else "")
            prompts = list((rec.get("by_prompt") or {}).keys()) or [rec["prompt"]]
            prompt_str = " / ".join(prompts)
            note = str(rec.get("note") or "-").strip() or "-"
            status = str(
                rec.get("status")
                or ("done" if rec.get("exit_code") == 0 else "stopped")
            )
            first_col = rec["date"] if include_date_col else rec["timestamp"][11:19]
            cam_label = _format_cam_label(int(rec["cams"]), rec.get("blackout_cameras"))
            lines.append(
                f"| {first_col} | `{rec['run_id']}` | `{rec['model_short']}` | "
                f"{cam_label} | {prompt_str} | {res_str} | {fail_b}/{to} | "
                f"{rec.get('first_close', 0)} | {status} | {note} |"
            )
    lines.append("")
    return "\n".join(lines)


def regenerate_reports(
    eval_root: Path, target_date: str | None = None
) -> tuple[str, str]:
    """Regenerate DAY_SUMMARY.md (for target_date or all dates) and global SUMMARY.md."""
    date_dirs = sorted(
        p for p in eval_root.iterdir() if p.is_dir() and _DATE_DIR_RE.match(p.name)
    )
    all_records: list[dict[str, Any]] = []
    day_md = ""
    for ddir in date_dirs:
        recs = _load_runs_jsonl(ddir / "runs.jsonl")
        all_records.extend(recs)
        if target_date is None or ddir.name == target_date:
            if recs or (ddir / "runs.jsonl").is_file():
                md = _format_summary_markdown(
                    f"FR3 Real-Robot Evaluation Summary ({ddir.name})",
                    recs,
                    include_date_col=False,
                )
                _atomic_write(ddir / "DAY_SUMMARY.md", md)
                if ddir.name == target_date:
                    day_md = md

    global_md = _format_summary_markdown(
        "FR3 Real-Robot Evaluation Cross-Day Summary",
        all_records,
        include_date_col=True,
    )
    _atomic_write(eval_root / "SUMMARY.md", global_md)
    if target_date and not day_md:
        day_md = _format_summary_markdown(
            f"FR3 Real-Robot Evaluation Summary ({target_date})",
            [],
            include_date_col=False,
        )
    return day_md, global_md


def build_eval_env(paths: dict[str, Path], run_dir: Path) -> dict[str, str]:
    """Prepare environment variables matching 4090 rollout runtime."""
    env = os.environ.copy()
    venv_bin = paths["base_dir"] / "runtime/venv/bin"
    if venv_bin.is_dir():
        cur_path = env.get("PATH", "")
        parts = [p for p in cur_path.split(":") if p and p != str(venv_bin)]
        env["PATH"] = ":".join([str(venv_bin), *parts])

    env.setdefault("OPENPI_DATA_HOME", str(paths["base_dir"] / "runtime/openpi-cache"))
    py_entries = [
        str(paths["repo_dir"]),
        str(paths["base_dir"] / "code/openpi/src"),
        str(paths["base_dir"] / "code/openpi/packages/openpi-client/src"),
    ]
    existing_py = [p for p in env.get("PYTHONPATH", "").split(":") if p]
    merged_py: list[str] = []
    for entry in [*py_entries, *existing_py]:
        if entry not in merged_py:
            merged_py.append(entry)
    env["PYTHONPATH"] = ":".join(merged_py)
    env["RLINF_LOG_DIR"] = str(run_dir)
    return env


def _make_record(
    meta: dict[str, Any],
    summary: dict[str, Any],
    exit_code: int | None,
    status: str,
) -> dict[str, Any]:
    return {
        "run_id": meta["run_id"],
        "date": meta["date"],
        "timestamp": meta["timestamp"],
        "model_name": meta["model_name"],
        "model_short": meta["model_short"],
        "cams": meta["cams"],
        "blackout_cameras": list(meta.get("blackout_cameras") or []),
        "fr3_setup": meta["fr3_setup"],
        "prompt": meta["initial_prompt"],
        "planned_trials": meta["planned_trials"],
        "success": summary["success"],
        "failure_key_b": summary["failure_key_b"],
        "timeout": summary["timeout"],
        "failure": summary["failure"],
        "completed": summary["completed"],
        "aborted": summary["aborted"],
        "incomplete": summary["aborted"],
        "first_close": summary["first_close"],
        "by_prompt": summary["by_prompt"],
        "note": meta.get("note", ""),
        "run_dir": meta["run_dir"],
        "video_dir": meta["video_dir"],
        "exit_code": exit_code,
        "status": status,
    }


def _persist_run_state(
    paths: dict[str, Path],
    day_dir: Path,
    run_dir: Path,
    meta: dict[str, Any],
    trials: list[dict[str, Any]],
    prompt_text: str,
    exit_code: int | None,
    interrupted: bool,
    status: str,
) -> tuple[dict[str, Any], str]:
    """Atomically save meta.json, trials.json, runs.jsonl, and summary markdowns."""
    summary = summarize_trials(trials, prompt_text)
    meta["exit_code"] = exit_code
    meta["interrupted"] = interrupted
    meta["status"] = status
    _atomic_write(
        run_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )
    _atomic_write(
        run_dir / "trials.json",
        json.dumps({"summary": summary, "trials": trials}, indent=2, ensure_ascii=False)
        + "\n",
    )
    record = _make_record(meta, summary, exit_code, status)
    _upsert_run_record(day_dir / "runs.jsonl", record)
    day_md, _ = regenerate_reports(paths["eval_root"], meta["date"])
    return summary, day_md


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> int:
    """Stop child process group safely, ignoring extra Ctrl-C presses during teardown."""
    prev_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return proc.returncode
            time.sleep(0.2)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return proc.returncode
                time.sleep(0.2)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return proc.wait()
    finally:
        signal.signal(signal.SIGINT, prev_handler)


def _resolve_nvme_model_path(model_dir: Path) -> Path:
    """Return NVMe mirror directory if cached and byte-size matches HDD source."""
    src_weights = model_dir / "actor/model_state_dict/full_weights.pt"
    if not src_weights.is_file():
        return model_dir
    cache_dir = NVME_CACHE_ROOT / model_dir.name
    ready = cache_dir / ".READY"
    dst_weights = cache_dir / "actor/model_state_dict/full_weights.pt"
    if ready.is_file() and dst_weights.is_file():
        try:
            if dst_weights.stat().st_size == src_weights.stat().st_size:
                return cache_dir
        except OSError:
            pass
    return model_dir


def cmd_cache(paths: dict[str, Path], queries: list[str]) -> None:
    """Copy selected models' full_weights.pt onto local NVMe SSD for fast eval loading."""
    import shutil

    NVME_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    for q in queries:
        model_dir = resolve_model(q, paths["models_dir"])
        src_weights = model_dir / "actor/model_state_dict/full_weights.pt"
        if not src_weights.is_file():
            print(
                f"[cache] SKIP {model_dir.name}: no actor/model_state_dict/full_weights.pt",
                flush=True,
            )
            continue
        cache_dir = NVME_CACHE_ROOT / model_dir.name
        dst_weights = cache_dir / "actor/model_state_dict/full_weights.pt"
        ready = cache_dir / ".READY"
        src_size = src_weights.stat().st_size
        if (
            ready.is_file()
            and dst_weights.is_file()
            and dst_weights.stat().st_size == src_size
        ):
            print(
                f"[cache] HIT  {model_dir.name} ({src_size / 1e9:.2f} GB already on NVMe)",
                flush=True,
            )
            continue
        if model_dir.resolve() == cache_dir.resolve() or (
            dst_weights.exists() and src_weights.resolve() == dst_weights.resolve()
        ):
            _atomic_write(
                ready,
                json.dumps(
                    {
                        "model_name": model_dir.name,
                        "size": src_size,
                        "source": str(src_weights),
                    }
                )
                + "\n",
            )
            print(
                f"[cache] HIT  {model_dir.name} ({src_size / 1e9:.2f} GB already NVMe-backed symlink)",
                flush=True,
            )
            continue
        t0 = time.monotonic()
        dst_weights.parent.mkdir(parents=True, exist_ok=True)
        # Symlink all sibling assets/files under actor/ except model_state_dict
        src_actor = model_dir / "actor"
        dst_actor = cache_dir / "actor"
        for item in src_actor.iterdir():
            if item.name == "model_state_dict":
                continue
            link_dst = dst_actor / item.name
            if link_dst.is_symlink() or link_dst.is_file():
                link_dst.unlink()
            elif link_dst.is_dir():
                shutil.rmtree(link_dst)
            link_dst.symlink_to(item)
        for item in model_dir.iterdir():
            if item.name == "actor":
                continue
            link_dst = cache_dir / item.name
            if link_dst.is_symlink() or link_dst.is_file():
                link_dst.unlink()
            elif link_dst.is_dir():
                shutil.rmtree(link_dst)
            link_dst.symlink_to(item)
        tmp_dst = dst_weights.with_suffix(".pt.tmp")
        print(
            f"[cache] COPY {model_dir.name} ({src_size / 1e9:.2f} GB -> {dst_weights})...",
            flush=True,
        )
        shutil.copyfile(src_weights, tmp_dst)
        assert tmp_dst.stat().st_size == src_size, (
            f"Size mismatch copying {model_dir.name}"
        )
        os.replace(tmp_dst, dst_weights)
        _atomic_write(
            ready,
            json.dumps(
                {
                    "model_name": model_dir.name,
                    "size": src_size,
                    "source": str(src_weights),
                }
            )
            + "\n",
        )
        dt_s = time.monotonic() - t0
        mb_s = (src_size / 1e6) / max(dt_s, 1e-3)
        print(
            f"[cache] DONE {model_dir.name} in {dt_s:.1f}s ({mb_s:.0f} MB/s)",
            flush=True,
        )


def cmd_list(paths: dict[str, Path]) -> None:
    models = list_models(paths["models_dir"])
    live = read_live_prompt(paths["prompt_file"]) or DEFAULT_PROMPT
    print(f"Live prompt ({paths['prompt_file']}): {live}")
    print(f"Models under {paths['models_dir']}:")
    if not models:
        print("  (none)")
        return
    for idx, m in enumerate(models, start=1):
        nvme_tag = " [NVMe]" if _resolve_nvme_model_path(m) != m else ""
        print(f"  [{idx}] {short_model_name(m.name)}{nvme_tag}  ({m.name})")


def cmd_prompt(paths: dict[str, Path], text: str) -> None:
    updated = write_live_prompt(paths["prompt_file"], text)
    print(f"Updated live prompt ({paths['prompt_file']}): {updated}")
    print(
        "Takes effect automatically on the next trial when pressing 'a' (no weight reload needed)."
    )


def cmd_run(paths: dict[str, Path], args: argparse.Namespace) -> int:
    model_dir = resolve_model(args.model, paths["models_dir"])
    effective_model_dir = _resolve_nvme_model_path(model_dir)
    using_nvme = effective_model_dir != model_dir
    model_short = short_model_name(model_dir.name)
    if args.prompt:
        prompt_text = (
            args.prompt.strip()
            if args.dry_run
            else write_live_prompt(paths["prompt_file"], args.prompt)
        )
    else:
        prompt_text = read_live_prompt(paths["prompt_file"])
        if not prompt_text:
            prompt_text = (
                DEFAULT_PROMPT
                if args.dry_run
                else write_live_prompt(paths["prompt_file"], DEFAULT_PROMPT)
            )

    max_steps = align_max_steps(args.max_steps, args.chunk)
    blackout_cameras = (
        (["external", "auxiliary"] if args.cams == 3 else ["external"])
        if args.blackout_external
        else []
    )

    now = dt.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%S")
    fr3_setup = CAM_SETUP[args.cams]
    slug = slugify_prompt(prompt_text)
    chunk_tag = f"_ch{args.chunk}" if args.chunk != 8 else ""
    blackout_tag = "_noext" if blackout_cameras else ""
    base_id = f"{time_str}_{model_short}_{args.cams}cam{chunk_tag}{blackout_tag}_{slug}"
    day_dir = paths["eval_root"] / date_str
    run_id = base_id
    run_dir = day_dir / run_id
    suffix = 2
    while run_dir.exists():
        run_id = f"{base_id}_{suffix}"
        run_dir = day_dir / run_id
        suffix += 1

    cmd = [
        "bash",
        "evaluations/run_eval.sh",
        "realworld",
        "realworld_fr3_pickup_pi05",
        f"fr3_setup={fr3_setup}",
        f"rollout.model.model_path={effective_model_dir}",
        f"env.eval.rollout_epoch={args.trials}",
        f"env.eval.max_episode_steps={max_steps}",
        f"env.eval.max_steps_per_rollout_epoch={max_steps}",
        f"env.eval.override_cfg.task_description={prompt_text}",
        f"env.eval.override_cfg.prompt_file={paths['prompt_file']}",
        "+env.eval.override_cfg.trace_first_close=true",
    ]
    if blackout_cameras:
        cmd.append(f"+env.eval.blackout_cameras=[{','.join(blackout_cameras)}]")
    if args.gripper_force is not None:
        gf = float(args.gripper_force)
        if not math.isfinite(gf) or not (0.0 <= gf <= 1.0):
            raise SystemExit(
                f"ERROR: --gripper-force must be finite and in [0.0, 1.0], got {args.gripper_force}"
            )
        cmd.append(
            f"++cluster.node_groups.0.hardware.configs.0.end_effector_config.move_force={gf:.4g}"
        )
    if args.chunk != 8:
        cmd.extend(
            [
                f"rollout.model.num_action_chunks={args.chunk}",
                f"rollout.model.openpi.action_chunk={args.chunk}",
            ]
        )
    if args.no_video:
        cmd.append("env.eval.video_cfg.save_video=false")

    env = build_eval_env(paths, run_dir)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "repo_dir": str(paths["repo_dir"]),
                    "model_dir": str(model_dir),
                    "model_short": model_short,
                    "cams": args.cams,
                    "blackout_cameras": blackout_cameras,
                    "fr3_setup": fr3_setup,
                    "prompt": prompt_text,
                    "prompt_file": str(paths["prompt_file"]),
                    "trials": args.trials,
                    "action_chunk": args.chunk,
                    "max_steps": max_steps,
                    "gripper_force": args.gripper_force,
                    "note": args.note,
                    "RLINF_LOG_DIR": env["RLINF_LOG_DIR"],
                    "PYTHONPATH": env["PYTHONPATH"],
                    "OPENPI_DATA_HOME": env["OPENPI_DATA_HOME"],
                    "PATH_head": env["PATH"].split(":")[0],
                    "cmd": cmd,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "eval.log"

    git_commit = "unknown"
    git_res = subprocess.run(
        ["git", "-C", str(paths["repo_dir"]), "rev-parse", "--short", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if git_res.returncode == 0:
        git_commit = git_res.stdout.strip()

    meta: dict[str, Any] = {
        "run_id": run_id,
        "date": date_str,
        "timestamp": now.astimezone().isoformat(timespec="seconds"),
        "model_name": model_dir.name,
        "model_short": model_short,
        "model_path": str(model_dir),
        "cams": args.cams,
        "blackout_cameras": blackout_cameras,
        "fr3_setup": fr3_setup,
        "initial_prompt": prompt_text,
        "prompt_file": str(paths["prompt_file"]),
        "planned_trials": args.trials,
        "action_chunk": args.chunk,
        "max_steps": max_steps,
        "gripper_force": args.gripper_force,
        "save_video": not args.no_video,
        "note": args.note,
        "git_commit": git_commit,
        "run_dir": str(run_dir),
        "video_dir": str(run_dir / "video"),
        "cmd": cmd,
        "exit_code": None,
        "interrupted": False,
        "status": "running",
    }
    _atomic_write(
        run_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    )

    blackout_str = f" | BLACKOUT={blackout_cameras}" if blackout_cameras else ""
    print(
        f"[eval_fr3] Starting {run_id}\n"
        f"  model : {model_short} ({model_dir.name})"
        + (" [NVMe cache HIT]" if using_nvme else " [HDD]")
        + "\n"
        f"  cams  : {args.cams}cam ({fr3_setup}) | trials: {args.trials} | max_steps: {max_steps} (chunk={args.chunk}){blackout_str}\n"
        f"  prompt: {prompt_text}  (hot file: {paths['prompt_file']})\n"
        f"  dir   : {run_dir}",
        flush=True,
    )

    interrupted = False
    rc: int | None = None
    parser = TrialLogParser(prompt_text)
    line_buf = bytearray()
    exited_at: float | None = None

    proc = subprocess.Popen(
        cmd,
        cwd=str(paths["repo_dir"]),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()

    def _consume_line(raw_bytes: bytes) -> None:
        line = raw_bytes.decode("utf-8", errors="replace")
        finished = parser.feed_line(line)
        if finished is not None:
            summ, _ = _persist_run_state(
                paths=paths,
                day_dir=day_dir,
                run_dir=run_dir,
                meta=meta,
                trials=parser.snapshot_trials(include_active_as_aborted=False),
                prompt_text=prompt_text,
                exit_code=None,
                interrupted=False,
                status="running",
            )
            comp = summ["completed"]
            rate = (100.0 * summ["success"] / comp) if comp else 0.0
            print(
                f"\n[eval_fr3] Saved Trial #{finished['trial']} ({finished['outcome']}) | "
                f"running: {summ['success']}/{comp} ({rate:.1f}%) "
                f"[c={summ['success']}, b={summ['failure_key_b']}, to={summ['timeout']}]",
                flush=True,
            )

    try:
        with log_path.open("wb") as lf:
            while True:
                ready, _, _ = select.select([fd], [], [], 0.5)
                if ready:
                    chunk = os.read(fd, 4096)
                    if not chunk:
                        break
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                    lf.write(chunk)
                    lf.flush()
                    line_buf.extend(chunk)
                    while True:
                        nl = line_buf.find(b"\n")
                        cr = line_buf.find(b"\r")
                        if nl == -1 and cr == -1:
                            break
                        cut = min(i for i in (nl, cr) if i != -1)
                        line_bytes = bytes(line_buf[:cut])
                        del line_buf[: cut + 1]
                        if line_bytes:
                            _consume_line(line_bytes)
                    exited_at = None
                else:
                    if proc.poll() is not None:
                        if exited_at is None:
                            exited_at = time.monotonic()
                        elif time.monotonic() - exited_at >= 1.5:
                            break
            if line_buf:
                _consume_line(bytes(line_buf))
                line_buf.clear()
    except KeyboardInterrupt:
        interrupted = True
        print(
            "\n[eval_fr3] Ctrl-C received; stopping rollout cleanly and saving completed trials...",
            flush=True,
        )
        rc = _terminate_process_group(proc)
    finally:
        prev_int = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            try:
                proc.stdout.close()
            except OSError:
                pass
            if rc is None:
                if proc.poll() is None:
                    rc = _terminate_process_group(proc)
                else:
                    rc = proc.returncode
            # Re-parse the complete on-disk log so live + final are guaranteed consistent.
            final_trials = parse_eval_log(log_path, prompt_text)
            final_status = (
                "interrupted" if interrupted else ("done" if rc == 0 else f"err({rc})")
            )
            _, day_md = _persist_run_state(
                paths=paths,
                day_dir=day_dir,
                run_dir=run_dir,
                meta=meta,
                trials=final_trials,
                prompt_text=prompt_text,
                exit_code=rc,
                interrupted=interrupted,
                status=final_status,
            )
            print("\n" + day_md, flush=True)
        finally:
            signal.signal(signal.SIGINT, prev_int)

    return 130 if interrupted else int(rc or 0)


def cmd_note(paths: dict[str, Path], target: str, note_text: str) -> None:
    date_dirs = sorted(
        (
            p
            for p in paths["eval_root"].iterdir()
            if p.is_dir() and _DATE_DIR_RE.match(p.name)
        ),
        reverse=True,
    )
    matched_date: str | None = None
    matched_run_dir: Path | None = None
    for ddir in date_dirs:
        runs_jsonl = ddir / "runs.jsonl"
        recs = _load_runs_jsonl(runs_jsonl)
        if not recs:
            continue
        if target == "latest":
            rec = recs[-1]
        else:
            rec = next(
                (r for r in recs if r["run_id"] == target or target in r["run_id"]),
                None,
            )
        if rec is not None:
            rec["note"] = note_text
            _write_runs_jsonl(runs_jsonl, recs)
            matched_date = ddir.name
            matched_run_dir = Path(rec["run_dir"])
            break
    if matched_date is None:
        raise FileNotFoundError(
            f"No recorded run matching {target!r} under {paths['eval_root']}"
        )
    meta_path = matched_run_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["note"] = note_text
        _atomic_write(meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    day_md, _ = regenerate_reports(paths["eval_root"], matched_date)
    print(f"Updated note for {matched_run_dir.name} -> {note_text!r}\n")
    print(day_md)


def cmd_rebuild(
    paths: dict[str, Path],
    target_date: str | None,
    include_empty: bool,
    dry_run: bool,
) -> None:
    """Rebuild trials.json, runs.jsonl, and SUMMARY.md from raw eval.log + meta.json."""
    date_dirs = sorted(
        p
        for p in paths["eval_root"].iterdir()
        if p.is_dir() and _DATE_DIR_RE.match(p.name)
    )
    if target_date:
        date_dirs = [d for d in date_dirs if d.name == target_date]
    total_rebuilt = 0
    for ddir in date_dirs:
        records: list[dict[str, Any]] = []
        for run_dir in sorted(p for p in ddir.iterdir() if p.is_dir()):
            meta_path = run_dir / "meta.json"
            log_path = run_dir / "eval.log"
            if not meta_path.is_file() or not log_path.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prompt_text = str(meta.get("initial_prompt") or DEFAULT_PROMPT)
            trials = parse_eval_log(log_path, prompt_text)
            summary = summarize_trials(trials, prompt_text)
            if (
                not include_empty
                and summary["completed"] == 0
                and summary["aborted"] == 0
            ):
                continue
            ec = meta.get("exit_code")
            intr = bool(meta.get("interrupted", False))
            status = (
                "interrupted"
                if intr
                else (
                    "done" if ec == 0 else ("unknown" if ec is None else f"err({ec})")
                )
            )
            record = _make_record(meta, summary, ec, status)
            records.append(record)
            total_rebuilt += 1
            if not dry_run:
                _atomic_write(
                    run_dir / "trials.json",
                    json.dumps(
                        {"summary": summary, "trials": trials},
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                )
        if not dry_run:
            if records:
                _write_runs_jsonl(ddir / "runs.jsonl", records)
            elif (ddir / "runs.jsonl").is_file():
                (ddir / "runs.jsonl").unlink()
        print(
            f"[rebuild] {ddir.name}: {len(records)} runs"
            + (" (dry-run)" if dry_run else "")
        )
    if not dry_run:
        regenerate_reports(paths["eval_root"], None)
    print(f"[rebuild] Total runs processed: {total_rebuilt}")


_HOME_SCRIPT = """
import json
import sys
import time
import yaml

setup_path, open_flag, dry_flag = sys.argv[1], sys.argv[2] == "1", sys.argv[3] == "1"
with open(setup_path, encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

hw = cfg["cluster"]["node_groups"][0]["hardware"]["configs"][0]
qpos = [float(x) for x in cfg["env"]["eval"]["override_cfg"]["joint_reset_qpos"]]
info = {
    "setup_yaml": setup_path,
    "robot_ip": str(hw["robot_ip"]),
    "realtime_config": hw.get("realtime_config"),
    "gripper_connection": str(hw["gripper_connection"]),
    "end_effector_config": hw.get("end_effector_config") or {},
    "open_gripper": open_flag,
    "joint_reset_qpos": qpos,
}
print(json.dumps(info, indent=2, ensure_ascii=False))
if dry_flag:
    sys.exit(0)

from rlinf.robotics.parts.arms.franky import FrankyArm
from rlinf.robotics.parts.end_effectors.grippers.robotiq import RobotiqGripper

if open_flag and info["gripper_connection"]:
    gripper = RobotiqGripper(
        port=info["gripper_connection"],
        **info["end_effector_config"],
    )
    try:
        gripper.connect()
        gripper.open()
        time.sleep(0.3)
    finally:
        gripper.disconnect()

arm = FrankyArm(
    robot_ip=info["robot_ip"],
    realtime_config=info["realtime_config"],
)
try:
    arm.connect()
    arm.reset_joint(qpos)
    print("FR3 homed successfully.")
finally:
    arm.disconnect()
"""


def cmd_home(
    paths: dict[str, Path], setup_name: str, no_open: bool, dry_run: bool
) -> int:
    setup_yaml = (
        paths["repo_dir"] / "evaluations/realworld/fr3_setup" / f"{setup_name}.yaml"
    )
    if not setup_yaml.is_file():
        raise FileNotFoundError(f"Setup config not found: {setup_yaml}")
    venv_py = paths["base_dir"] / "runtime/venv/bin/python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable
    env = build_eval_env(paths, paths["eval_root"])
    res = subprocess.run(
        [
            py_exe,
            "-c",
            _HOME_SCRIPT,
            str(setup_yaml),
            "0" if no_open else "1",
            "1" if dry_run else "0",
        ],
        env=env,
    )
    return res.returncode


VALID_BENCH_BACKENDS = ("eager", "flash_attention_2", "flash_attention_3")


def _parse_bench_backends(raw: str) -> list[str]:
    backends = [item.strip() for item in raw.split(",") if item.strip()]
    if not backends:
        raise ValueError("--backends must specify at least one attention backend")
    unknown = [b for b in backends if b not in VALID_BENCH_BACKENDS]
    if unknown:
        raise ValueError(
            f"Unsupported attention backend(s): {unknown}; expected subset of {VALID_BENCH_BACKENDS}"
        )
    return backends


def _parse_compile_modes(raw: str) -> list[bool]:
    modes: list[bool] = []
    for item in raw.split(","):
        tok = item.strip().lower()
        if not tok:
            continue
        if tok in ("false", "0", "no"):
            modes.append(False)
        elif tok in ("true", "1", "yes"):
            modes.append(True)
        else:
            raise ValueError(
                f"Unsupported --compile-modes entry: {item!r} (expected false/true)"
            )
    if not modes:
        raise ValueError("--compile-modes must specify at least one mode (false/true)")
    return modes


def _run_offline_backend_bench(
    paths: dict[str, Path],
    effective_model_dir: Path,
    backends: list[str],
    compile_modes: list[bool],
    cams: int,
    warmup: int,
    iters: int,
    prompt_text: str,
) -> dict[str, Any]:
    import hydra
    import numpy as np
    import torch
    from hydra.core.global_hydra import GlobalHydra

    repo_dir = paths["repo_dir"]
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    os.environ["REPO_PATH"] = str(repo_dir)
    os.environ["EMBODIED_PATH"] = str(repo_dir / "examples/embodiment")

    from rlinf.models.embodiment.openpi import get_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for eval_fr3.py bench")

    fr3_setup = CAM_SETUP[cams]
    cfg_dir = str(repo_dir / "evaluations/realworld")
    rng = np.random.default_rng(42)
    main_img = torch.from_numpy(rng.integers(0, 255, (1, 360, 640, 3), dtype=np.uint8))
    extra_img = torch.from_numpy(
        rng.integers(0, 255, (1, cams - 1, 360, 640, 3), dtype=np.uint8)
    )
    state = torch.tensor(
        [[0.0, -0.7, 0.0, -2.35619, 0.0, 1.57079, 0.0, 0.084]], dtype=torch.float32
    )
    env_obs = {
        "main_images": main_img,
        "extra_view_images": extra_img,
        "states": state,
        "task_descriptions": [prompt_text],
    }

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model_path": str(effective_model_dir),
        "cams": cams,
        "warmup": warmup,
        "iters": iters,
        "runs": {},
        "parity_vs_first": {},
    }
    first_label: str | None = None
    first_action: np.ndarray | None = None

    for backend in backends:
        for use_compile in compile_modes:
            label = f"{backend}_compile={'on' if use_compile else 'off'}"
            GlobalHydra.instance().clear()
            with hydra.initialize_config_dir(config_dir=cfg_dir, version_base="1.1"):
                cfg = hydra.compose(
                    config_name="realworld_fr3_pickup_pi05",
                    overrides=[
                        f"fr3_setup={fr3_setup}",
                        f"rollout.model.model_path={effective_model_dir}",
                        f"rollout.model.openpi.attention_backend={backend}",
                        f"rollout.model.openpi.torch_compile={'true' if use_compile else 'false'}",
                    ],
                )
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_load = time.perf_counter()
            model = get_model(cfg.rollout.model, torch.bfloat16)
            model.eval().cuda()
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t_load

            def _step(active_model: Any) -> np.ndarray:
                torch.manual_seed(1234)
                torch.cuda.manual_seed_all(1234)
                with torch.inference_mode():
                    out, _ = active_model.predict_action_batch(
                        env_obs=env_obs, mode="eval"
                    )
                return (
                    out.copy()
                    if isinstance(out, np.ndarray)
                    else out.detach().cpu().numpy()
                )

            for _ in range(warmup):
                _ = _step(model)
            torch.cuda.synchronize()

            lat_ms: list[float] = []
            sample_action: np.ndarray | None = None
            for idx in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                act = _step(model)
                torch.cuda.synchronize()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                if idx == 0:
                    sample_action = act

            peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            del model
            torch.cuda.empty_cache()

            arr = np.asarray(lat_ms, dtype=np.float64)
            assert sample_action is not None
            results["runs"][label] = {
                "load_s": round(load_s, 3),
                "median_ms": round(float(np.median(arr)), 3),
                "mean_ms": round(float(arr.mean()), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "min_ms": round(float(arr.min()), 3),
                "peak_mem_mib": round(peak_mib, 1),
                "action_shape": list(sample_action.shape),
            }
            if first_action is None:
                first_label = label
                first_action = sample_action
            else:
                diff = np.abs(first_action - sample_action)
                results["parity_vs_first"][f"{first_label}_vs_{label}"] = {
                    "max_abs": round(float(diff.max()), 6),
                    "mean_abs": round(float(diff.mean()), 6),
                    "pos_max_mm": round(float(diff[..., :3].max() * 1000.0), 4),
                    "rot_max": round(float(diff[..., 3:9].max()), 6),
                    "grip_max": round(float(diff[..., 9].max()), 6),
                }

    return results


def cmd_bench(paths: dict[str, Path], args: argparse.Namespace) -> int:
    backends = _parse_bench_backends(args.backends)
    compile_modes = _parse_compile_modes(args.compile_modes)
    if args.warmup < 0 or args.iters < 1:
        raise ValueError("--warmup must be >= 0 and --iters must be >= 1")
    model_dir = resolve_model(args.model, paths["models_dir"])
    effective_model_dir = _resolve_nvme_model_path(model_dir)
    prompt_text = args.prompt.strip() if args.prompt else DEFAULT_PROMPT

    if args.dry_run:
        print(
            json.dumps(
                {
                    "model_dir": str(model_dir),
                    "effective_model_dir": str(effective_model_dir),
                    "using_nvme": effective_model_dir != model_dir,
                    "backends": backends,
                    "compile_modes": compile_modes,
                    "cams": args.cams,
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "prompt": prompt_text,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    venv_py = paths["base_dir"] / "runtime/venv/bin/python"
    if not args.in_venv and venv_py.is_file():
        env = build_eval_env(paths, paths["eval_root"])
        repo_str = str(paths["repo_dir"])
        env["PYTHONPATH"] = (
            f"{repo_str}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_str
        )
        cmd = [
            str(venv_py),
            str(Path(__file__).resolve()),
            "--eval-root",
            str(paths["eval_root"]),
            "bench",
            "-m",
            model_dir.name,
            "--backends",
            ",".join(backends),
            "--compile-modes",
            ",".join("true" if c else "false" for c in compile_modes),
            "--cams",
            str(args.cams),
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
            "--prompt",
            prompt_text,
            "--in-venv",
        ]
        return subprocess.run(cmd, env=env).returncode

    report = _run_offline_backend_bench(
        paths=paths,
        effective_model_dir=effective_model_dir,
        backends=backends,
        compile_modes=compile_modes,
        cams=args.cams,
        warmup=args.warmup,
        iters=args.iters,
        prompt_text=prompt_text,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_report(paths: dict[str, Path], date_str: str | None, show_all: bool) -> None:
    target = date_str or dt.datetime.now().strftime("%Y-%m-%d")
    day_md, global_md = regenerate_reports(
        paths["eval_root"], None if show_all else target
    )
    print(global_md if show_all else day_md)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root", type=Path, default=None, help="Override evaluations root dir"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available checkpoints and current live prompt")

    p_prompt = sub.add_parser(
        "prompt", help="Hot-swap prompt for the next trial without reloading weights"
    )
    p_prompt.add_argument("text", nargs="+", help="New prompt text")

    p_run = sub.add_parser(
        "run",
        help="Launch FR3 evaluation with live per-trial logging and summary aggregation",
    )
    p_run.add_argument(
        "-m",
        "--model",
        required=True,
        help="Model index, exact name, or short alias (e.g. D-contcam-ep4)",
    )
    p_run.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Task prompt (defaults to live prompt or green cube)",
    )
    p_run.add_argument(
        "-n", "--trials", type=int, default=10, help="Number of trials (rollout_epoch)"
    )
    p_run.add_argument(
        "--cams", type=int, choices=[2, 3], default=2, help="Number of cameras (2 or 3)"
    )
    p_run.add_argument(
        "--chunk",
        type=int,
        default=8,
        choices=range(1, 9),
        metavar="{1..8}",
        help="Receding-horizon executed steps per H8 chunk (default: 8)",
    )
    p_run.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Max episode steps per trial (default: {DEFAULT_MAX_STEPS}; aligned down to --chunk multiple)",
    )
    p_run.add_argument(
        "--blackout-external",
        action="store_true",
        help="Zero out external camera image(s) before policy input for real-robot view ablation",
    )
    p_run.add_argument(
        "--gripper-force",
        type=float,
        default=0.1,
        help="Normalized Robotiq move force in [0.0, 1.0] (default: 0.10, gentle ~40 N; legacy was 0.50)",
    )
    p_run.add_argument("--note", default="", help="Optional test condition note")
    p_run.add_argument(
        "--no-video", action="store_true", help="Disable video recording"
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved command and env without executing",
    )

    p_note = sub.add_parser(
        "note", help="Attach or update a note for a recorded run (or 'latest')"
    )
    p_note.add_argument("target", help="Run ID (or substring / 'latest')")
    p_note.add_argument("text", nargs="+", help="Note text")

    p_rep = sub.add_parser(
        "report", help="Regenerate and print daily or cross-day summary table"
    )
    p_rep.add_argument("--date", default=None, help="Date YYYY-MM-DD (default today)")
    p_rep.add_argument("--all", action="store_true", help="Print cross-day SUMMARY.md")

    p_reb = sub.add_parser(
        "rebuild",
        help="Rebuild trials.json, runs.jsonl, and summaries from raw eval.log files",
    )
    p_reb.add_argument(
        "--date", default=None, help="Only rebuild one YYYY-MM-DD directory"
    )
    p_reb.add_argument(
        "--include-empty", action="store_true", help="Also include 0-trial runs"
    )
    p_reb.add_argument(
        "--dry-run", action="store_true", help="Count runs without modifying files"
    )

    p_cache = sub.add_parser(
        "cache", help="Cache one or more models onto local NVMe SSD for fast loading"
    )
    p_cache.add_argument(
        "models", nargs="+", help="Model indices, exact names, or short aliases"
    )

    p_home = sub.add_parser(
        "home", help="Safely open gripper and reset FR3 arm to home joint pose"
    )
    p_home.add_argument(
        "--setup",
        default="right_green_cube",
        help="Config name under fr3_setup/ (default right_green_cube)",
    )
    p_home.add_argument(
        "--no-open", action="store_true", help="Skip opening gripper before joint reset"
    )
    p_home.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved FR3 target without moving hardware",
    )

    p_bench = sub.add_parser(
        "bench",
        help="Offline GPU latency & numerical parity benchmark across attention backends / compile modes (no robot motion)",
    )
    p_bench.add_argument(
        "-m", "--model", required=True, help="Model index, exact name, or short alias"
    )
    p_bench.add_argument(
        "--backends",
        default="eager",
        help="Comma-separated attention backends to compare (subset of eager,flash_attention_2,flash_attention_3)",
    )
    p_bench.add_argument(
        "--compile-modes",
        default="false,true",
        help="Comma-separated torch_compile modes to compare (default: false,true)",
    )
    p_bench.add_argument(
        "--cams",
        type=int,
        choices=[2, 3],
        default=2,
        help="Number of simulated cameras (2 or 3)",
    )
    p_bench.add_argument(
        "--warmup", type=int, default=5, help="Warmup chunks per backend (default: 5)"
    )
    p_bench.add_argument(
        "--iters", type=int, default=25, help="Timed chunks per backend (default: 25)"
    )
    p_bench.add_argument(
        "-p",
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Prompt string used for synthetic input",
    )
    p_bench.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved benchmark plan without loading weights",
    )
    p_bench.add_argument("--in-venv", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = resolve_paths(args.eval_root)
    if args.command == "list":
        cmd_list(paths)
        return 0
    if args.command == "prompt":
        cmd_prompt(paths, " ".join(args.text))
        return 0
    if args.command == "run":
        return cmd_run(paths, args)
    if args.command == "note":
        cmd_note(paths, args.target, " ".join(args.text))
        return 0
    if args.command == "report":
        cmd_report(paths, args.date, args.all)
        return 0
    if args.command == "rebuild":
        cmd_rebuild(paths, args.date, args.include_empty, args.dry_run)
        return 0
    if args.command == "cache":
        cmd_cache(paths, args.models)
        return 0
    if args.command == "home":
        return cmd_home(paths, args.setup, args.no_open, args.dry_run)
    if args.command == "bench":
        return cmd_bench(paths, args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
