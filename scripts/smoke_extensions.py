"""Exercise mixture actor, BC resume, online DAgger and RMA run recovery."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Successful smoke_student output directory")
    parser.add_argument("--skip-gated", action="store_true", help="Skip an unchanged, already validated actor")
    args = parser.parse_args()
    base = Path(args.base).resolve()
    out = base / ("extensions_" + time.strftime("%H%M%S"))
    out.mkdir(exist_ok=False)
    results = []

    def run(name, command):
        with (out / (name + ".log")).open("wb") as log:
            process = subprocess.run([sys.executable, *command], stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"))
        results.append({"name": name, "exit_code": process.returncode, "command": command})
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(name, process.returncode, flush=True)
        if process.returncode:
            print((out / (name + ".log")).read_text(encoding="utf-8", errors="replace")[-5000:])
            raise SystemExit(process.returncode)

    run("contracts", ["-m", "unittest", "discover", "-s", "tests", "-v"])
    if not args.skip_gated:
        run("gated_train", ["-m", "hw2_dexhand.cli", "train", "--config", "configs/p2_gated.yaml", "multi/yaw_absolute",
                         "algo.num_envs=16", "algo.num_steps_per_env=8", "algo.max_iterations=2", "algo.save_interval=1",
                         "algo.algorithm.num_mini_batches=2", "algo.algorithm.num_learning_epochs=1",
                         "training.device=cpu", f"training.log_dir={out / 'gated'}"])
        run("gated_load", ["-m", "hw2_dexhand.cli", "eval", "multi/yaw_absolute", str(out / "gated"),
                        "--config", "configs/p2_gated.yaml", "--episodes", "4", "--num-envs", "4",
                        "--out", str(out / "gated_eval.json")])
    shared = ["--teacher", str(base / "p3_teacher/model_1.pt"), "--teacher-config", "configs/p3_teacher.yaml",
              "--student-config", "configs/p3_student.yaml"]
    dataset = str(out / "current_config_data.pt")
    run("fresh_collection", ["-m", "hw2_dexhand.student.distill", "collect", *shared,
                              "--cell", "adapt/yaw_absolute/ball", "--steps", "4", "--num-envs", "4", "--output", dataset])
    run("ppo_warmstart", ["-m", "hw2_dexhand.student.distill", "collect", *shared,
                           "--cell", "adapt/yaw_absolute/ball", "--steps", "2", "--num-envs", "4",
                           "--student", str(base / "p3_student/model_1.pt"), "--output", str(out / "warmstart.pt")])
    run("ppo_warmstart_budget", ["-c", "import torch,sys; d=torch.load(sys.argv[1],weights_only=False); p=torch.load(sys.argv[2],weights_only=False); assert p.get('infos') is None; assert d['metadata']['student_pretraining_samples']==p['unilab_logger_state']['tot_timesteps']; print('PPO infos=None warm start and pretraining sample accounting passed')", str(out / "warmstart.pt"), str(base / "p3_student/model_1.pt")])
    bc_args = ["-m", "hw2_dexhand.student.distill", "fit", *shared,
                       "--dataset", dataset, "--mode", "bc", "--epochs", "3", "--batch-size", "16",
                       "--output", str(out / "bc_fit")]
    first = list(bc_args)
    first[first.index("--epochs") + 1] = "2"
    run("bc_initial", first)
    run("bc_resume", [*bc_args, "--resume", str(out / "bc_fit/last.pt")])
    for mode in ("rma", "dagger"):
        command = ["-m", "hw2_dexhand.student.distill", mode, *shared, "--cell", "adapt/yaw_absolute/ball",
                   "--rounds", "2", "--steps", "4", "--num-envs", "4", "--epochs", "1", "--batch-size", "8",
                   "--output", str(out / mode)]
        run(mode + "_rounds", command)
        run(mode + "_recovery", [*command, "--resume-run"])
    run("dagger_aggregation", ["-c", "import torch,sys;from pathlib import Path; p=Path(sys.argv[1]); a=torch.load(p/'round_000/aggregate.pt',weights_only=False); b=torch.load(p/'round_001/aggregate.pt',weights_only=False); assert len(b['observations']) == 2*len(a['observations']); assert b['metadata']['collection_samples_cumulative'] == len(b['observations']); print('DAgger aggregates both rounds with exact sample accounting')", str(out / "dagger")])
    print("PASS", out / "results.json", flush=True)


if __name__ == "__main__":
    main()
