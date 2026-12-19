"""Bounded P3 research: official in-range teacher gate -> RMA -> blind evaluation.

Teacher training is a separate queue dependency. Never train on an evaluation
rollout. The packaged in_range challenge is used ONLY for the teacher gate.
"""
import argparse
import hashlib
import json
from pathlib import Path

from hw2_dexhand.eval.challenges import load_challenges
from hw2_dexhand.eval.evaluate import evaluate_cell, write_json
from hw2_dexhand.eval.policy import resolve_checkpoint
from hw2_dexhand.eval.scoring import Rubric
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import main as distill


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cell",
        choices=("adapt/yaw_absolute/ball", "adapt/so3_absolute/ball"),
        default="adapt/yaw_absolute/ball",
    )
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--teacher-config", default="configs/p3_teacher.yaml")
    parser.add_argument("--student-config", default="configs/p3_student.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="Policy inference and RMA fitting device; collection physics is CPU MuJoCo.")
    # Size of the adaptation phase. The defaults are the v1/v2 budget (147,456 samples).
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args(argv)
    if min(args.rounds, args.steps, args.num_envs, args.epochs) <= 0:
        parser.error("--rounds, --steps, --num-envs and --epochs must be positive")
    checkpoint = resolve_checkpoint(args.teacher)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    metadata = {
        "cell": args.cell,
        "adaptation_device": args.device,
        "teacher": str(checkpoint),
        "teacher_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "teacher_config_sha256": hashlib.sha256(Path(args.teacher_config).read_bytes()).hexdigest(),
        "student_config_sha256": hashlib.sha256(Path(args.student_config).read_bytes()).hexdigest(),
        "teacher_gate": "64 official episodes, packaged in_range, mean goals >= 8",
        "new_collection_samples": args.rounds * args.steps * args.num_envs,
        "adaptation": {"rounds": args.rounds, "steps": args.steps,
                       "num_envs": args.num_envs, "epochs": args.epochs},
        "state": "evaluating_teacher",
    }
    def save():
        write_json(metadata, root / "pipeline.json")
    save()
    spec = parse_cell(args.cell)
    public = load_challenges("public")
    in_range = next(item for item in public if item.name == "in_range")
    result = evaluate_cell(spec, checkpoint, config=args.teacher_config,
                           episodes=64, num_envs=16, seed=0, device="cpu",
                           rubric=Rubric.load(None), root_dir=Path.cwd(),
                           challenge=in_range, allow_privileged=True)
    write_json(result.to_dict(), root / "teacher_in_range_reference.json")
    # This is training-only privileged-reference evidence, never a submitted score.
    ready = result.error is None and result.metrics is not None and result.metrics.goals_per_episode >= 8
    metadata["state"] = "teacher_ready" if ready else "teacher_below_gate"
    save()
    if not ready:
        print("Teacher failed the >=8 in-range goal gate; adaptation was NOT started.", flush=True)
        return 3
    if args.gate_only:
        return 0
    adaptation = root / "adaptation"
    metadata["state"] = "adapting_in_training_range"
    save()
    distill(["rma", "--cell", spec.key, "--teacher", str(checkpoint),
             "--teacher-config", args.teacher_config, "--student-config", args.student_config,
             "--rounds", str(args.rounds), "--steps", str(args.steps),
             "--num-envs", str(args.num_envs), "--epochs", str(args.epochs),
             "--batch-size", "1024", "--device", args.device, "--output", str(adaptation)])
    metadata["state"] = "evaluating_blind_student"
    save()
    student = adaptation / f"round_{args.rounds - 1:03d}" / "best.pt"
    result = evaluate_cell(spec, student, config=args.student_config,
                           episodes=64, num_envs=16, seed=0, device="cpu",
                           rubric=Rubric.load(None), root_dir=Path.cwd(),
                           challenges=public, allow_privileged=False)
    write_json(result.to_dict(), root / "student_official_public.json")
    errors = [r.error for r in [result, *result.challenges] if r.error]
    metadata["state"] = "evaluation_failed" if errors else "finished"
    metadata["errors"] = errors
    metadata["student_sha256"] = hashlib.sha256(student.read_bytes()).hexdigest()
    save()
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
