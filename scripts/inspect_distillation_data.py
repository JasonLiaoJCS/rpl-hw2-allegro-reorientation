"""Diagnose raw versus applied action disagreement without modifying a dataset."""
import argparse
import json
from pathlib import Path

import torch
from tensordict import TensorDict

from hw2_dexhand.eval.config import compose_student
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import make_actor, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    cfg = compose_student(parse_cell(data["metadata"]["cell"]), args.config)
    if not all(str(action.get("_target_", "")).endswith(".IntegratedJointPositionActionCfg")
               for action in cfg.env.actions.values()):
        raise ValueError("Clipped-action diagnostic requires the inspected integrated action contract")
    count = len(data["actions"])
    indices = torch.linspace(0, count - 1, min(count, 8192)).long()
    x, target = data["observations"][indices], data["actions"][indices]
    obs = TensorDict({"actor": x, "policy": x}, batch_size=[len(x)])
    actor = make_actor(cfg, obs[:2], "cpu")
    actor.load_state_dict(torch.load(args.student, map_location="cpu", weights_only=False)["actor_state_dict"])
    actor.eval()
    with torch.inference_mode():
        prediction = actor(obs)
    result = {
        "dataset_sha256": sha256(args.dataset), "student_sha256": sha256(args.student),
        "dataset_metadata": data["metadata"], "inspected_rows": len(x),
        "expert_abs_action_quantiles": torch.quantile(target.abs().flatten(), torch.tensor([0.5, 0.9, 0.99])).tolist(),
        "expert_raw_saturated_fraction": float((target.abs() > 1).float().mean()),
        "student_raw_saturated_fraction": float((prediction.abs() > 1).float().mean()),
        "raw_action_mse": float((prediction - target).square().mean()),
        "clipped_action_mse": float((prediction.clamp(-1, 1) - target.clamp(-1, 1)).square().mean()),
        "limit": "Mixed train/validation diagnostic, not held-out task performance. Clipping is before target integration and joint limits.",
    }
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
