"""Construct matched one-group substitutions for the video BC diagnostic."""

import argparse
import json
from pathlib import Path

import torch

from hw2_dexhand.student.distill import atomic_save, sha256


GROUPS = {"goal": slice(105, 109), "target": slice(48, 96), "velocity": slice(109, 115)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=[*GROUPS, "goal_target"], default=list(GROUPS))
    args = parser.parse_args()
    native = torch.load(args.native, map_location="cpu", weights_only=True)
    video = torch.load(args.video, map_location="cpu", weights_only=True)
    original, replacement = native["observations"], video["observations"]
    video_hash = sha256(args.video)
    metadata = native["metadata"]
    if (original.shape != replacement.shape or original.ndim != 2 or original.shape[1] != 115
            or not torch.isfinite(original).all() or not torch.isfinite(replacement).all()
            or metadata["reference_dataset_sha256"] != video_hash
            or metadata["student_config_sha256"] != video["metadata"]["student_config_sha256"]
            or metadata["goal_mode"] != "original_task" or video["metadata"]["goal_mode"] != "sliding"
            or not torch.equal(native["actions"], video["actions"])
            or not torch.equal(native["episode_ids"], video["episode_ids"])):
        raise ValueError("Expected exactly matched native and video-style expert-label datasets")

    native_hash = sha256(args.native)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        groups = ("goal", "target") if arm == "goal_target" else (arm,)
        mask = torch.zeros(115, dtype=torch.bool)
        for group in groups:
            mask[GROUPS[group]] = True
        output = args.out_dir / f"{arm}.pt"
        if output.exists():
            raise FileExistsError(output)
        observations = original.clone()
        observations[:, mask] = replacement[:, mask]
        changed = (observations != original).any(dim=0)
        if not changed[mask].all() or changed[~mask].any():
            raise ValueError(f"Substitution does not match the intended columns for {arm}")
        info = metadata | {
            "source": "matched_video_observation_ablation",
            "goal_mode": "sliding" if "goal" in groups else "original_task",
            "substituted_groups": list(groups), "native_dataset_sha256": native_hash,
            "video_dataset_sha256": video_hash,
        }
        atomic_save(native | {"observations": observations, "metadata": info}, output)
        print(json.dumps({"arm": arm, "rows": len(observations), "changed_columns": int(changed.sum()),
                          "dataset_sha256": sha256(output)}), flush=True)


if __name__ == "__main__":
    main()
