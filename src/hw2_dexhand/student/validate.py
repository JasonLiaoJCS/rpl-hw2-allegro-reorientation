"""Check experiment configs and submission completeness without changing the grader.

  python -m hw2_dexhand.student.validate configs
  python -m hw2_dexhand.student.validate submission submission.yaml --require-tracked
This deliberately checks all required cells: the official CLI's total only
counts the cells a manifest happens to list.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
import yaml

from hw2_dexhand.eval.config import StudentConfigError, compose_evaluation, compose_student
from hw2_dexhand.eval.policy import resolve_checkpoint
from hw2_dexhand.eval.tasks import parse_cell

REQUIRED = ("so3_absolute/ball", "so3_absolute/cube", "so3_absolute/cylinder",
            "multi/yaw_absolute", "adapt/yaw_absolute/ball")


def validate_configs(folder):
    records = []
    for path in sorted(Path(folder).glob("*.yaml")):
        name = path.stem
        cell = ("so3_absolute/" + name.removeprefix("p1_")) if name.startswith("p1_") else (
            "multi/yaw_absolute" if name.startswith("p2_") else "adapt/yaw_absolute/ball")
        spec = parse_cell(cell)
        try:
            compose_student(spec, path)
            if name == "p3_teacher":
                try:
                    compose_evaluation(spec, path)
                except StudentConfigError:
                    result = "PASS: training-only teacher correctly refused by graded evaluation"
                else:
                    raise ValueError("Privileged teacher unexpectedly accepted for grading")
            else:
                for part in spec.per_object():
                    compose_evaluation(part, path)
                result = "PASS: training and evaluation composition"
            records.append({"config": str(path), "cell": cell, "ok": True, "result": result,
                            "evaluation_cells": [part.key for part in spec.per_object()]})
        except (ValueError, KeyError) as exc:
            records.append({"config": str(path), "cell": cell, "ok": False, "error": str(exc)})
    if not records:
        raise ValueError("No experiment YAML files found")
    return records


def validate_submission(manifest, require_tracked=False):
    path = Path(manifest).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cells"), dict):
        raise ValueError("submission must be a mapping with a cells mapping")
    root, cells = path.parent, data["cells"]
    records = []
    def require_git_file(file):
        relative = file.resolve().relative_to(root).as_posix()
        result = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--", relative],
                                capture_output=True, check=False)
        if result.returncode:
            raise ValueError(f"Not committed/tracked (fresh clone would miss it): {relative}")
    for cell in REQUIRED:
        record = {"cell": cell, "ok": False}
        try:
            if cell not in cells:
                raise ValueError("Required graded cell is missing")
            entry = cells[cell]
            location = entry.get("checkpoint") if isinstance(entry, dict) else entry
            if not location:
                raise ValueError("Empty checkpoint path")
            checkpoint = resolve_checkpoint(root / location)
            config = (entry.get("config") if isinstance(entry, dict) else None) or data.get("config")
            config_path = root / config if config else None
            spec = parse_cell(cell)
            evaluated = [compose_evaluation(part, config_path)[0] for part in spec.per_object()]
            cfg = evaluated[0]
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if not isinstance(state, dict):
                raise ValueError("Checkpoint must be a mapping")
            if not isinstance(state.get("actor_state_dict"), dict):
                raise ValueError("Missing actual rsl_rl actor_state_dict")
            progress = state.get("unilab_logger_state", {})
            steps, elapsed = progress.get("tot_timesteps"), progress.get("tot_time")
            if type(steps) is not int or steps < 0 or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Missing/invalid UniLab logger state")
            files = [checkpoint, *([config_path] if config_path else [])]
            if require_tracked:
                for file in files:
                    require_git_file(file)
            record.update(ok=True, checkpoint=str(checkpoint), actor=str(cfg.algo.actor.class_name),
                          note="Structural check only: official hw2 grade must still run")
        except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
            record["error"] = str(exc)
        records.append(record)
    for required in ("report.md", "AI_history.md"):
        file = root / required
        record = {"file": required, "ok": file.is_file() and file.stat().st_size > 0}
        if record["ok"] and require_tracked:
            try:
                require_git_file(file)
            except ValueError as exc:
                record.update(ok=False, error=str(exc))
        records.append(record)
    if require_tracked:
        artifacts = [path, *sorted((root / "src/hw2_dexhand/student").glob("*.py"))]
        for file in artifacts:
            try:
                require_git_file(file)
                records.append({"file": file.relative_to(root).as_posix(), "ok": True})
            except ValueError as exc:
                records.append({"file": str(file), "ok": False, "error": str(exc)})
    student_id = str(data.get("student_id", ""))
    records.append({"field": "student_id", "ok": bool(student_id) and "your" not in student_id.lower(),
                    "note": "Identity must be confirmed from the user's actual course account"})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    configs = sub.add_parser("configs")
    configs.add_argument("path", nargs="?", default="configs")
    submission = sub.add_parser("submission")
    submission.add_argument("path", nargs="?", default="submission.yaml")
    submission.add_argument("--require-tracked", action="store_true")
    args = parser.parse_args(argv)
    results = validate_configs(args.path) if args.command == "configs" else validate_submission(args.path, args.require_tracked)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
