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
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = "Pick up the green cube."
CAM_SETUP = {
    2: "right_green_cube",
    3: "right_three_cam",
}

_TRIAL_START_RE = re.compile(r"FR3_EVAL_TRIAL_START\s+(\{.*\})")
_FIRST_CLOSE_RE = re.compile(r"FR3_FIRST_CLOSE\s+(\{.*\})")
_KEY_START_RE = re.compile(r"Key 'a' pressed; starting rollout\.")
_KEY_SUCCESS_RE = re.compile(r"Key 'c': success\.")
_KEY_FAILURE_RE = re.compile(r"Key 'b': failure\.")
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def resolve_paths(eval_root_override: Path | None = None) -> dict[str, Path]:
    """Resolve runtime directories from script location or explicit override."""
    eval_root = (
        eval_root_override
        or (
            Path(os.environ["FR3_EVAL_ROOT"])
            if os.environ.get("FR3_EVAL_ROOT")
            else Path(__file__).resolve().parent
        )
    )
    pickup_root = eval_root.parent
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
    norm = re.sub(r"(?:^|[-_])ep(\d+)\b", lambda m: f"_epoch{int(m.group(1)):02d}", norm)
    return [tok for tok in re.split(r"[^a-z0-9]+", norm) if tok]


def list_models(models_dir: Path) -> list[Path]:
    """Return available published checkpoint directories sorted newest-first."""
    if not models_dir.is_dir():
        return []
    candidates = [
        p
        for p in models_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".")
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


def parse_eval_log(log_path: Path, default_prompt: str) -> list[dict[str, Any]]:
    """Parse per-trial start, hot-swapped prompt, outcome, and first-close markers."""
    trials: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    last_prompt = default_prompt

    if not log_path.is_file():
        return trials

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            m_start = _TRIAL_START_RE.search(line)
            if m_start:
                try:
                    payload = json.loads(m_start.group(1))
                except json.JSONDecodeError:
                    payload = {}
                if active is not None and active["outcome"] == "incomplete":
                    trials.append(active)
                last_prompt = str(payload.get("prompt") or last_prompt)
                ep = int(payload.get("episode") or (len(trials) + 1))
                active = {
                    "trial": ep,
                    "prompt": last_prompt,
                    "outcome": "incomplete",
                    "first_close": False,
                    "first_close_info": None,
                }
                continue

            if _KEY_START_RE.search(line):
                if active is None:
                    active = {
                        "trial": len(trials) + 1,
                        "prompt": last_prompt,
                        "outcome": "incomplete",
                        "first_close": False,
                        "first_close_info": None,
                    }
                continue

            m_fc = _FIRST_CLOSE_RE.search(line)
            if m_fc and active is not None:
                try:
                    fc_payload = json.loads(m_fc.group(1))
                except json.JSONDecodeError:
                    fc_payload = {"raw": m_fc.group(1)}
                active["first_close"] = True
                active["first_close_info"] = fc_payload
                continue

            if _KEY_SUCCESS_RE.search(line):
                if active is None:
                    active = {
                        "trial": len(trials) + 1,
                        "prompt": last_prompt,
                        "outcome": "success",
                        "first_close": False,
                        "first_close_info": None,
                    }
                else:
                    active["outcome"] = "success"
                trials.append(active)
                active = None
                continue

            if _KEY_FAILURE_RE.search(line):
                if active is None:
                    active = {
                        "trial": len(trials) + 1,
                        "prompt": last_prompt,
                        "outcome": "failure",
                        "first_close": False,
                        "first_close_info": None,
                    }
                else:
                    active["outcome"] = "failure"
                trials.append(active)
                active = None
                continue

    if active is not None:
        trials.append(active)
    return trials


def summarize_trials(trials: list[dict[str, Any]], fallback_prompt: str) -> dict[str, Any]:
    """Summarize outcomes overall and grouped by per-trial prompt."""
    by_prompt: dict[str, dict[str, int]] = {}
    total_succ = 0
    total_fail = 0
    total_inc = 0
    total_fc = 0
    for tr in trials:
        p = str(tr.get("prompt") or fallback_prompt)
        bucket = by_prompt.setdefault(
            p, {"success": 0, "failure": 0, "incomplete": 0, "first_close": 0}
        )
        out = tr.get("outcome")
        if out == "success":
            total_succ += 1
            bucket["success"] += 1
        elif out == "failure":
            total_fail += 1
            bucket["failure"] += 1
        else:
            total_inc += 1
            bucket["incomplete"] += 1
        if tr.get("first_close"):
            total_fc += 1
            bucket["first_close"] += 1
    return {
        "success": total_succ,
        "failure": total_fail,
        "completed": total_succ + total_fail,
        "incomplete": total_inc,
        "first_close": total_fc,
        "by_prompt": by_prompt,
    }


def _atomic_write(path: Path, text: str) -> None:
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


def _format_summary_markdown(
    title: str,
    records: list[dict[str, Any]],
    include_date_col: bool,
) -> str:
    grouped: dict[tuple[str, int, str], dict[str, Any]] = {}
    for rec in records:
        by_prompt = rec.get("by_prompt") or {}
        if not by_prompt and int(rec.get("completed", 0)) == 0:
            continue
        if not by_prompt:
            by_prompt = {
                rec["prompt"]: {
                    "success": int(rec.get("success", 0)),
                    "failure": int(rec.get("failure", 0)),
                    "first_close": int(rec.get("first_close", 0)),
                }
            }
        for prompt, stats in by_prompt.items():
            comp = int(stats.get("success", 0)) + int(stats.get("failure", 0))
            if comp <= 0:
                continue
            key = (rec["model_short"], int(rec["cams"]), prompt)
            agg = grouped.setdefault(
                key,
                {
                    "success": 0,
                    "completed": 0,
                    "first_close": 0,
                    "runs": 0,
                    "latest": "",
                    "notes": [],
                },
            )
            agg["success"] += int(stats.get("success", 0))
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
        "## Model × Setup × Prompt Summary",
        "",
        "| Model | Cams | Prompt | Success / Completed | Rate | First-Close | Runs | Latest | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    if not grouped:
        lines.append("| (none) | - | - | 0 / 0 | - | 0 | 0 | - | - |")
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
        for (model_short, cams, prompt), agg in sorted_items:
            succ = agg["success"]
            comp = agg["completed"]
            rate = f"{(100.0 * succ / comp):.1f}%"
            notes = "; ".join(agg["notes"]) or "-"
            lines.append(
                f"| `{model_short}` | {cams}cam | {prompt} | {succ} / {comp} | {rate} | "
                f"{agg['first_close']} / {comp} | {agg['runs']} | {agg['latest']} | {notes} |"
            )

    lines.extend(["", "## Chronological Run Log", ""])
    if include_date_col:
        lines.append("| Date | Run | Model | Cams | Prompt(s) | Result | FC | Note |")
        lines.append("|---|---|---|---|---|---|---|---|")
    else:
        lines.append("| Time | Run | Model | Cams | Prompt(s) | Result | FC | Note |")
        lines.append("|---|---|---|---|---|---|---|---|")

    if not records:
        lines.append("| - | (no runs yet) | - | - | - | - | - | - |")
    else:
        for rec in records:
            succ = int(rec.get("success", 0))
            comp = int(rec.get("completed", 0))
            inc = int(rec.get("incomplete", 0))
            rate = f"{(100.0 * succ / comp):.1f}%" if comp > 0 else "-"
            res_str = f"{succ}/{comp} ({rate})" + (f" +{inc}inc" if inc else "")
            prompts = list((rec.get("by_prompt") or {}).keys()) or [rec["prompt"]]
            prompt_str = " / ".join(prompts)
            note = str(rec.get("note") or "-").strip() or "-"
            first_col = rec["date"] if include_date_col else rec["timestamp"][11:19]
            lines.append(
                f"| {first_col} | `{rec['run_id']}` | `{rec['model_short']}` | "
                f"{rec['cams']}cam | {prompt_str} | {res_str} | {rec.get('first_close', 0)} | {note} |"
            )
    lines.append("")
    return "\n".join(lines)


def regenerate_reports(eval_root: Path, target_date: str | None = None) -> tuple[str, str]:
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


def cmd_list(paths: dict[str, Path]) -> None:
    models = list_models(paths["models_dir"])
    live = read_live_prompt(paths["prompt_file"]) or DEFAULT_PROMPT
    print(f"Live prompt ({paths['prompt_file']}): {live}")
    print(f"Models under {paths['models_dir']}:")
    if not models:
        print("  (none)")
        return
    for idx, m in enumerate(models, start=1):
        print(f"  [{idx}] {short_model_name(m.name)}  ({m.name})")


def cmd_prompt(paths: dict[str, Path], text: str) -> None:
    updated = write_live_prompt(paths["prompt_file"], text)
    print(f"Updated live prompt ({paths['prompt_file']}): {updated}")
    print("Takes effect automatically on the next trial when pressing 'a' (no weight reload needed).")


def cmd_run(paths: dict[str, Path], args: argparse.Namespace) -> int:
    model_dir = resolve_model(args.model, paths["models_dir"])
    model_short = short_model_name(model_dir.name)
    if args.prompt:
        prompt_text = write_live_prompt(paths["prompt_file"], args.prompt)
    else:
        prompt_text = read_live_prompt(paths["prompt_file"])
        if not prompt_text:
            prompt_text = write_live_prompt(paths["prompt_file"], DEFAULT_PROMPT)

    now = dt.datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H%M%S")
    fr3_setup = CAM_SETUP[args.cams]
    slug = slugify_prompt(prompt_text)
    base_id = f"{time_str}_{model_short}_{args.cams}cam_{slug}"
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
        f"rollout.model.model_path={model_dir}",
        f"env.eval.rollout_epoch={args.trials}",
        f"env.eval.override_cfg.task_description={prompt_text}",
        f"env.eval.override_cfg.prompt_file={paths['prompt_file']}",
        "+env.eval.override_cfg.trace_first_close=true",
    ]
    if args.no_video:
        cmd.append("env.eval.video_cfg.save_video=false")

    env = build_eval_env(paths, run_dir)
    if args.dry_run:
        print(json.dumps({
            "run_id": run_id,
            "run_dir": str(run_dir),
            "repo_dir": str(paths["repo_dir"]),
            "model_dir": str(model_dir),
            "model_short": model_short,
            "cams": args.cams,
            "fr3_setup": fr3_setup,
            "prompt": prompt_text,
            "prompt_file": str(paths["prompt_file"]),
            "trials": args.trials,
            "note": args.note,
            "RLINF_LOG_DIR": env["RLINF_LOG_DIR"],
            "PYTHONPATH": env["PYTHONPATH"],
            "OPENPI_DATA_HOME": env["OPENPI_DATA_HOME"],
            "PATH_head": env["PATH"].split(":")[0],
            "cmd": cmd,
        }, indent=2, ensure_ascii=False))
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
        "fr3_setup": fr3_setup,
        "initial_prompt": prompt_text,
        "prompt_file": str(paths["prompt_file"]),
        "planned_trials": args.trials,
        "save_video": not args.no_video,
        "note": args.note,
        "git_commit": git_commit,
        "run_dir": str(run_dir),
        "video_dir": str(run_dir / "video"),
        "cmd": cmd,
        "exit_code": None,
    }
    _atomic_write(run_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    print(
        f"[eval_fr3] Starting {run_id}\n"
        f"  model : {model_short} ({model_dir.name})\n"
        f"  cams  : {args.cams}cam ({fr3_setup}) | trials: {args.trials}\n"
        f"  prompt: {prompt_text}  (hot file: {paths['prompt_file']})\n"
        f"  dir   : {run_dir}",
        flush=True,
    )

    interrupted = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(paths["repo_dir"]),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    try:
        with log_path.open("wb") as lf:
            while True:
                chunk = proc.stdout.read1(4096)
                if not chunk:
                    break
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                lf.write(chunk)
                lf.flush()
    except KeyboardInterrupt:
        interrupted = True
        print("\n[eval_fr3] Ctrl-C received; stopping rollout cleanly and saving completed trials...", flush=True)
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.25)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    finally:
        proc.stdout.close()
        rc = proc.wait()

    trials = parse_eval_log(log_path, prompt_text)
    summary = summarize_trials(trials, prompt_text)
    meta["exit_code"] = rc
    meta["interrupted"] = interrupted
    _atomic_write(run_dir / "meta.json", json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    _atomic_write(
        run_dir / "trials.json",
        json.dumps({"summary": summary, "trials": trials}, indent=2, ensure_ascii=False) + "\n",
    )

    runs_jsonl = day_dir / "runs.jsonl"
    records = _load_runs_jsonl(runs_jsonl)
    record = {
        "run_id": run_id,
        "date": date_str,
        "timestamp": meta["timestamp"],
        "model_name": model_dir.name,
        "model_short": model_short,
        "cams": args.cams,
        "fr3_setup": fr3_setup,
        "prompt": prompt_text,
        "planned_trials": args.trials,
        "success": summary["success"],
        "failure": summary["failure"],
        "completed": summary["completed"],
        "incomplete": summary["incomplete"],
        "first_close": summary["first_close"],
        "by_prompt": summary["by_prompt"],
        "note": args.note,
        "run_dir": str(run_dir),
        "video_dir": str(run_dir / "video"),
        "exit_code": rc,
    }
    records.append(record)
    _write_runs_jsonl(runs_jsonl, records)

    day_md, _ = regenerate_reports(paths["eval_root"], date_str)
    print("\n" + day_md, flush=True)
    return 130 if interrupted else rc


def cmd_note(paths: dict[str, Path], target: str, note_text: str) -> None:
    date_dirs = sorted(
        (p for p in paths["eval_root"].iterdir() if p.is_dir() and _DATE_DIR_RE.match(p.name)),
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
            rec = next((r for r in recs if r["run_id"] == target or target in r["run_id"]), None)
        if rec is not None:
            rec["note"] = note_text
            _write_runs_jsonl(runs_jsonl, recs)
            matched_date = ddir.name
            matched_run_dir = Path(rec["run_dir"])
            break
    if matched_date is None:
        raise FileNotFoundError(f"No recorded run matching {target!r} under {paths['eval_root']}")
    meta_path = matched_run_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["note"] = note_text
        _atomic_write(meta_path, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    day_md, _ = regenerate_reports(paths["eval_root"], matched_date)
    print(f"Updated note for {matched_run_dir.name} -> {note_text!r}\n")
    print(day_md)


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
    "joint_reset_qpos": qpos,
    "open_gripper": open_flag,
    "dry_run": dry_flag,
}
print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)
if dry_flag:
    sys.exit(0)

from rlinf.robotics.parts.arms.franky import FrankyArm
from rlinf.robotics.parts.end_effectors.grippers.robotiq import RobotiqGripper

if open_flag:
    ee_cfg = info["end_effector_config"]
    gripper = RobotiqGripper(
        port=info["gripper_connection"],
        baudrate=int(ee_cfg.get("baudrate", 115200)),
        slave_id=int(ee_cfg.get("slave_id", 9)),
    )
    print("[eval_fr3] Opening Robotiq gripper...", flush=True)
    gripper.connect()
    try:
        gripper.open()
        time.sleep(0.8)
    finally:
        gripper.disconnect()

print(f"[eval_fr3] Homing FR3 ({info['robot_ip']}) to {qpos}...", flush=True)
arm = FrankyArm(robot_ip=info["robot_ip"], realtime_config=info["realtime_config"])
arm.connect()
try:
    arm.reset_joint(qpos)
finally:
    arm.disconnect()
print("[eval_fr3] FR3 homed safely.", flush=True)
""".strip()


def cmd_home(paths: dict[str, Path], setup_name: str, no_open: bool, dry_run: bool) -> int:
    setup_yaml = paths["repo_dir"] / "evaluations/realworld/fr3_setup" / f"{setup_name}.yaml"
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


def cmd_report(paths: dict[str, Path], date_str: str | None, show_all: bool) -> None:
    target = date_str or dt.datetime.now().strftime("%Y-%m-%d")
    day_md, global_md = regenerate_reports(paths["eval_root"], None if show_all else target)
    print(global_md if show_all else day_md)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=None, help="Override evaluations root dir")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available checkpoints and current live prompt")

    p_prompt = sub.add_parser("prompt", help="Hot-swap prompt for the next trial without reloading weights")
    p_prompt.add_argument("text", nargs="+", help="New prompt text")

    p_run = sub.add_parser("run", help="Launch FR3 evaluation with auto logging and summary aggregation")
    p_run.add_argument("-m", "--model", required=True, help="Model index, exact name, or short alias (e.g. D-contcam-ep4)")
    p_run.add_argument("-p", "--prompt", default=None, help="Task prompt (defaults to live prompt or green cube)")
    p_run.add_argument("-n", "--trials", type=int, default=10, help="Number of trials (rollout_epoch)")
    p_run.add_argument("--cams", type=int, choices=[2, 3], default=2, help="Number of cameras (2 or 3)")
    p_run.add_argument("--note", default="", help="Optional test condition note")
    p_run.add_argument("--no-video", action="store_true", help="Disable video recording")
    p_run.add_argument("--dry-run", action="store_true", help="Print resolved command and env without executing")

    p_note = sub.add_parser("note", help="Attach or update a note for a recorded run (or 'latest')")
    p_note.add_argument("target", help="Run ID (or substring / 'latest')")
    p_note.add_argument("text", nargs="+", help="Note text")

    p_rep = sub.add_parser("report", help="Regenerate and print daily or cross-day summary table")
    p_rep.add_argument("--date", default=None, help="Date YYYY-MM-DD (default today)")
    p_rep.add_argument("--all", action="store_true", help="Print cross-day SUMMARY.md")

    p_home = sub.add_parser("home", help="Safely open gripper and reset FR3 arm to home joint pose")
    p_home.add_argument("--setup", default="right_green_cube", help="Config name under fr3_setup/ (default right_green_cube)")
    p_home.add_argument("--no-open", action="store_true", help="Skip opening gripper before joint reset")
    p_home.add_argument("--dry-run", action="store_true", help="Print resolved FR3 target without moving hardware")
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
    if args.command == "home":
        return cmd_home(paths, args.setup, args.no_open, args.dry_run)
    return 1


if __name__ == "__main__":
    sys.exit(main())
