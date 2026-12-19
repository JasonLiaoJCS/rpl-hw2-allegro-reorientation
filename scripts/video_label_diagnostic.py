"""Build matched simulated-video datasets with expert or reconstructed action labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hw2_dexhand.student.distill import atomic_save, sha256
from hw2_dexhand.student.video_demonstrations import contract, read_take, segment_examples


def masked_mean(values, mask):
    return [float(values[mask[:, i], i].mean()) if mask[:, i].any() else None
            for i in range(values.shape[1])]


def summarize(x, labels, raw, targets, contact, measured):
    truth = raw.clip(-1, 1)
    recon_target = x[:, 80:96]
    target_gap = targets - recon_target
    tracking = targets - measured
    no_contact = ~contact
    corr = [float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
            for a, b in zip(labels.T, truth.T)]
    return {
        "samples": len(x),
        "action_mae_clipped_by_joint": np.abs(labels - truth).mean(0).tolist(),
        "action_mae_raw_by_joint": np.abs(labels - raw).mean(0).tolist(),
        "action_pearson_clipped_by_joint": corr,
        "action_saturation_fraction": {"expert": float(np.mean(np.abs(raw) >= 1)),
                                       "kinematic": float(np.mean(np.abs(labels) >= 1))},
        "target_mae_rad_all": float(np.abs(target_gap).mean()),
        "target_mae_rad_contact": float(np.abs(target_gap[contact]).mean()) if contact.any() else None,
        "target_mae_rad_no_contact": float(np.abs(target_gap[no_contact]).mean()) if no_contact.any() else None,
        "target_mae_rad_by_joint": np.abs(target_gap).mean(0).tolist(),
        "target_mae_rad_contact_by_joint": masked_mean(np.abs(target_gap), contact),
        "target_mae_rad_no_contact_by_joint": masked_mean(np.abs(target_gap), no_contact),
        "target_signed_gap_rad_contact_by_joint": masked_mean(target_gap, contact),
        "target_signed_gap_rad_no_contact_by_joint": masked_mean(target_gap, no_contact),
        "expert_tracking_mae_rad_contact_by_joint": masked_mean(np.abs(tracking), contact),
        "kinematic_tracking_mae_rad_contact_by_joint": masked_mean(np.abs(recon_target - measured), contact),
        "fingertip_contact_samples_by_joint": contact.sum(axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--takes", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    _, setup = contract("so3_absolute/ball", args.config)
    dt = setup["control_dt_s"]
    horizon = round(1. / dt)
    args.out.mkdir(parents=True, exist_ok=False)
    records, sources = [], []
    for take_id, path in enumerate(sorted(args.takes.glob("expert_*.npz"))):
        t, q, pos, quat, valid = read_take(path)
        count = int(valid.sum())
        if not (valid[:count].all() and not valid[count:].any()
                and np.allclose(t, t[0] + dt * np.arange(len(t)), atol=1e-8, rtol=0)):
            raise ValueError(f"Expected one aligned first-episode simulation take: {path}")
        result = segment_examples(t[:count], q[:count], pos[:count], quat[:count], setup, horizon) if count else None
        if result is None:
            continue
        x, y = result
        select = slice(2, count - horizon)
        with np.load(path, allow_pickle=False) as take:
            raw = take["expert_action"][select]
            targets = take["expert_target"][select]
            contact = np.repeat(take["fingertip_contact"][select], 4, axis=1)
        if raw.shape != y.shape or targets.shape != y.shape or contact.shape != y.shape:
            raise ValueError(f"Expert data are misaligned: {path}")
        records.append((x, y, raw, targets, contact, q[select], np.full(len(x), take_id, dtype=np.int64)))
        sources.append({"name": path.name, "sha256": sha256(path), "valid_steps": count, "samples": len(x)})
    if len(records) < 2:
        raise ValueError("Need at least two usable aligned takes")
    x, reconstructed, raw, targets, contact, measured, take_ids = map(np.concatenate, zip(*records))
    stats = summarize(x, reconstructed, raw, targets, contact, measured)
    metadata = {"cell": setup["cell"], "samples": len(x), "goal_mode": "sliding",
                "hindsight_steps": horizon, "student_config_sha256": sha256(args.config),
                "source": "simulated_expert_video_label_diagnostic", "takes": sources}
    for name, actions in (("expert", raw.clip(-1, 1)), ("kinematic", reconstructed)):
        payload = {"observations": torch.as_tensor(x, dtype=torch.float32),
                   "actions": torch.as_tensor(actions, dtype=torch.float32),
                   "episode_ids": torch.from_numpy(take_ids), "metadata": metadata | {"label_source": name}}
        atomic_save(payload, args.out / f"{name}.pt")
    with (args.out / "diagnostic.json").open("x", encoding="utf-8") as output:
        json.dump({"joint_names": setup["joint_names"], "metrics": stats, "dataset": metadata},
                  output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Paired datasets: {len(x)} observations, {len(sources)} takes", flush=True)


if __name__ == "__main__":
    main()
