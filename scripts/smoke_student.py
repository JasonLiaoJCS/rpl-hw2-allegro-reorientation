"""Small end-to-end checks; these checkpoints prove interfaces, not homework scores.

Run through the workbench's Python module/script route so the ASCII source
snapshot is inherited by every child. No changes to UniLab or evaluator.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/student_smoke")
    parser.add_argument("--full-eval", action="store_true", help="64 episodes instead of quick 4-episode checks")
    options = parser.parse_args()
    root = Path.cwd()
    out = (root / options.output / time.strftime("%Y%m%d_%H%M%S")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []

    def run(label, arguments):
        started = time.monotonic()
        log_path = out / f"{label}.log"
        print(f"START {label}", flush=True)
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        with log_path.open("wb") as log:
            result = subprocess.run([sys.executable, *arguments], env=env, stdout=log, stderr=subprocess.STDOUT)
        record = {"step": label, "exit_code": result.returncode,
                  "seconds": round(time.monotonic() - started, 2), "log": str(log_path), "args": arguments}
        records.append(record)
        (out / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if result.returncode:
            print(log_path.read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)
            raise SystemExit(result.returncode)

    cells = {"p1_ball": "so3_absolute/ball", "p1_cube": "so3_absolute/cube",
             "p1_cylinder": "so3_absolute/cylinder", "p2_history": "multi/yaw_absolute",
             "p3_teacher": "adapt/yaw_absolute/ball", "p3_student": "adapt/yaw_absolute/ball"}
    for name, cell in cells.items():
        config = f"configs/{name}.yaml"
        run(name + "_train", ["-m", "hw2_dexhand.cli", "train", "--config", config, cell,
                               "algo.num_envs=16", "algo.num_steps_per_env=8", "algo.max_iterations=2",
                               "algo.save_interval=1", "algo.algorithm.num_mini_batches=2",
                               "algo.algorithm.num_learning_epochs=1", "training.device=cpu",
                               "training.no_play=true", f"training.log_dir={out / name}"])
        if name == "p3_teacher":
            continue  # Never pass a privileged teacher off as a graded actor.
        run(name + "_eval", ["-m", "hw2_dexhand.cli", "eval", cell, str(out / name), "--config", config,
                              "--episodes", "64" if options.full_eval else "4", "--num-envs", "16" if options.full_eval else "4",
                              "--out", str(out / f"{name}_eval.json")])
    teacher = str(out / "p3_teacher" / "model_1.pt")
    shared = ["--teacher", teacher, "--teacher-config", "configs/p3_teacher.yaml",
              "--student-config", "configs/p3_student.yaml"]
    dataset = str(out / "rma_data.pt")
    run("rma_collect", ["-m", "hw2_dexhand.student.distill", "collect", "--cell", "adapt/yaw_absolute/ball",
                        *shared, "--steps", "8", "--num-envs", "4", "--output", dataset])
    for mode in ("rma", "bc"):
        fitted = str(out / (mode + "_fit"))
        run(mode + "_fit", ["-m", "hw2_dexhand.student.distill", "fit", *shared,
                            "--dataset", dataset, "--mode", mode, "--epochs", "2", "--batch-size", "16",
                            "--output", fitted])
        run(mode + "_official_load", ["-m", "hw2_dexhand.cli", "eval", "adapt/yaw_absolute/ball",
                                      str(Path(fitted) / "best.pt"), "--config", "configs/p3_student.yaml",
                                      "--episodes", "4", "--num-envs", "4", "--out", str(out / f"{mode}_eval.json")])
    run("rma_on_policy_rounds", ["-m", "hw2_dexhand.student.distill", "rma", *shared,
                                "--cell", "adapt/yaw_absolute/ball", "--rounds", "2", "--steps", "4",
                                "--num-envs", "4", "--epochs", "1", "--batch-size", "8", "--output", str(out / "rma_rounds")])
    print(f"PASS: all small pipeline checks; evidence {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
