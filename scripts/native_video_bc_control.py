"""Restore native observations and task goals on the matched video-label takes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hw2_dexhand.student.distill import atomic_save, sha256


def matched_native_data(reference, original_takes, native_takes):
    expected = torch.load(reference, map_location="cpu", weights_only=True)
    metadata = expected["metadata"]
    if metadata["label_source"] != "expert" or metadata["goal_mode"] != "sliding":
        raise ValueError("Use the clipped expert arm of the matched video-label diagnostic")
    obs, actions, episodes = [], [], []
    sources = {row["name"]: row for row in metadata["takes"]}
    for take_id, path in enumerate(sorted(original_takes.glob("expert_*.npz"))):
        if path.name not in sources:
            continue
        row = sources[path.name]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Original matched take changed: {path}")
        capture = native_takes / path.name
        with np.load(path, allow_pickle=False) as previous, np.load(capture, allow_pickle=False) as native:
            count = row["valid_steps"]
            if not np.array_equal(previous["valid"], native["valid"]) or int(native["valid"].sum()) != count:
                raise ValueError(f"Episode boundary changed on recapture: {capture}")
            for key in ("t", "q", "ball_pos", "ball_quat", "expert_action", "expert_target", "fingertip_contact"):
                if not np.array_equal(previous[key][:count], native[key][:count]):
                    raise ValueError(f"Recaptured {key} differs from the original take: {capture}")
            selected = slice(2, count - metadata["hindsight_steps"])
            obs.append(native["expert_observation"][selected])
            actions.append(native["expert_action"][selected].clip(-1, 1))
            episodes.append(np.full(row["samples"], take_id, dtype=np.int64))
    x = torch.from_numpy(np.concatenate(obs)).float()
    y = torch.from_numpy(np.concatenate(actions)).float()
    ids = torch.from_numpy(np.concatenate(episodes))
    if (x.shape != expected["observations"].shape or not torch.isfinite(x).all()
            or not torch.equal(y, expected["actions"]) or not torch.equal(ids, expected["episode_ids"])):
        raise ValueError("Native control must preserve every matched action, take and observation width")
    return {"observations": x, "actions": y, "episode_ids": ids,
            "metadata": metadata | {"source": "native_simulation_bc_control", "goal_mode": "original_task",
                                    "reference_dataset_sha256": sha256(reference)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--original-takes", type=Path, required=True)
    parser.add_argument("--native-takes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    payload = matched_native_data(args.reference, args.original_takes, args.native_takes)
    atomic_save(payload, args.out)
    print(json.dumps({"samples": len(payload["observations"]), "take_count": len(payload["episode_ids"].unique()),
                      "observation_width": payload["observations"].shape[1], "matching_actions_and_ids": True,
                      "dataset_sha256": sha256(args.out)}), flush=True)


if __name__ == "__main__":
    main()
