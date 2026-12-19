"""Read actual sample counters from trusted local checkpoints (not filename arithmetic)."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = []
    for name in args.checkpoints:
        path = Path(name)
        state = torch.load(path, map_location="cpu", weights_only=False)
        infos = state.get("infos") or {}
        actor = state["actor_state_dict"]
        records.append({
            "checkpoint": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "iteration_or_epoch_index": state["iter"],
            "unilab_logger_state": state["unilab_logger_state"],
            "all_actor_tensors_finite": all(not v.is_floating_point() or torch.isfinite(v).all().item()
                                            for v in actor.values() if isinstance(v, torch.Tensor)),
            "dataset_metadata": infos.get("dataset_metadata"),
            "fit_contract": infos.get("fit_contract"),
            "can_resume_ppo": infos.get("can_resume_ppo", "not determined by this inspection"),
        })
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
