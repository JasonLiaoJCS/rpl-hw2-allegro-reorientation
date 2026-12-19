"""Additional P3 probes on training-range and official public data only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hw2_dexhand.eval.challenges import load_challenges
from hw2_dexhand.eval.config import compose_evaluation, create_env
from hw2_dexhand.eval.policy import load_policy
from hw2_dexhand.eval.rollout import run_evaluation_episodes
from hw2_dexhand.eval.tasks import parse_cell
from scripts.representation_probe import (
    MODELS, PHYSICS, age_windows, collect, episode_weights, normalizer, r_squared, shuffled_labels, split,
)


HISTORY = ((0, 16), (160, 16), (320, 3))
CURRENT = np.r_[144:160, 304:320, 347:354]
OLDER = np.r_[0:144, 160:304, 320:347]


def fit_mlp(x, y, weights, seed):
    torch.manual_seed(seed)
    center, scale = normalizer(x, weights)
    mean, deviation = normalizer(y, weights)
    tx = torch.as_tensor((x - center) / scale, dtype=torch.float32)
    ty = torch.as_tensor((y - mean) / deviation, dtype=torch.float32)
    w = torch.as_tensor(weights * len(weights), dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(20):
        for batch in torch.randperm(len(tx), generator=rng).split(1024):
            error = (model(tx[batch]) - ty[batch]).square().mean(1)
            loss = (error * w[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict(x):
        normalized = torch.as_tensor((x - center) / scale, dtype=torch.float32)
        return model(normalized).numpy() * deviation + mean

    return predict


def nonlinear(model, seed, envs, steps, checkpoint=None, overlay=None):
    data, source = collect(model, envs, steps, seed, checkpoint=checkpoint, overlay=overlay)
    train, test = split(data, seed)
    y = data["labels"]
    weights = episode_weights(data["episode"][train])
    shuffled = shuffled_labels(y[train], data["episode"][train], np.random.default_rng(seed + 1))
    scores = []
    for layer in ("input", "hidden1", "hidden2", "rma_latent"):
        if layer not in data:
            continue
        for arm, fit_y in (("mlp64", y[train]), ("shuffled_episode_labels", shuffled), ("train_constant", None)):
            if fit_y is None:
                prediction = np.broadcast_to(np.average(y[train], axis=0, weights=weights), y[test].shape)
            else:
                prediction = fit_mlp(data[layer][train], fit_y, weights, seed)(data[layer][test])
            for age, mask in age_windows(data["age"][test]):
                if not mask.any():
                    continue
                episodes = data["episode"][test][mask]
                rs = r_squared(y[test][mask], prediction[mask], episode_weights(episodes))
                scores.extend({"layer": layer, "method": arm, "test_age": age, "property": p,
                               "r2": score, "episodes": int(len(np.unique(episodes))), "rows": int(mask.sum())}
                              for p, score in zip(PHYSICS, rs))
        print("MLP probe:", layer, flush=True)
    return {"source": source, "scores": scores, "behavior": behavior_by_physics(data),
            "model": {"hidden_units": 64, "epochs": 20, "batch_size": 1024, "lr": .001,
                      "weight_decay": .01, "control": "same holdout, episode-shuffled labels and train mean"}}


def behavior_by_physics(data):
    """Associate measured behavior with reset parameters, averaging episodes first."""
    y = data["labels"]
    episode = data["episode"]
    raw = data["action"]
    applied = np.clip(raw, -1, 1)
    previous = np.roll(applied, int(data["slot"].max()) + 1, axis=0)
    action_delta = np.abs(applied - previous).mean(1)
    rows = []
    for i in (0, 1, 5):
        fit = data["age"] >= 20
        _, first = np.unique(episode[fit], return_index=True)
        quantiles = np.quantile(y[fit][first, i], [.25, .5, .75])
        bins = np.digitize(y[:, i], quantiles)
        for b in range(4):
            mask = fit & (bins == b)
            weights = episode_weights(episode[mask])
            rows.append({"property": PHYSICS[i], "quartile": b + 1, "episodes": len(np.unique(episode[mask])),
                         "physical_mean": float(np.average(y[mask, i], weights=weights)),
                         "mean_abs_tracking_error_rad": float(np.average(data["mean_tracking_error_rad"][mask], weights=weights)),
                         "mean_abs_applied_action": float(np.average(np.abs(applied[mask]).mean(1), weights=weights)),
                         "mean_abs_applied_action_change": float(np.average(action_delta[mask], weights=weights))})
    return rows


def donor_bank(data):
    # Use the same-time candidate whose current frame is nearest. This limits,
    # but cannot eliminate, off-manifold history perturbations.
    frames = data["input"][:, CURRENT]
    scale = np.maximum(frames.std(0), .01)
    return {int(age): (frames[mask] / scale, data["input"][mask][:, OLDER], scale)
            for age in np.unique(data["age"]) if (mask := data["age"] == age).any()}


def history_ablation(model, seed, envs, rounds, checkpoint=None, overlay=None):
    cell, stem = MODELS[model]
    checkpoint = checkpoint or Path("models") / (stem + ".pt")
    overlay = overlay or Path("configs/selected") / (stem + ".yaml")
    scenarios = {c.name: c for c in load_challenges("public")}
    banks = {}
    donors = []
    for name, challenge in scenarios.items():
        data, info = collect(model, max(24, envs), 400, seed + 7001, challenge,
                             checkpoint=checkpoint, overlay=overlay, fresh_episodes=True)
        donors.append(info)
        banks[name] = donor_bank(data)
        print("Donor:", name, flush=True)
    spec = parse_cell(cell)
    outputs, scores = {}, []
    for name, challenge in scenarios.items():
        outputs[name] = {}
        foreign = "heavy" if name == "in_range" else "in_range"
        for arm in ("original", "repeat_current", "same_condition_donor", "other_condition_donor"):
            cfg, _ = compose_evaluation(spec, overlay)
            env = create_env(challenge.apply(cfg), num_envs=envs, root_dir=Path.cwd())
            try:
                env.seed(seed)
                env.init_state()
                loaded = load_policy(cfg, env, checkpoint, device="cpu")
                bank = banks[foreign if arm == "other_condition_donor" else name]
                missing = 0

                def policy(obs):
                    nonlocal missing
                    if arm == "original":
                        return loaded.policy(obs)
                    changed = obs["actor"].clone()
                    if arm == "repeat_current":
                        for start, width in HISTORY:
                            segment = changed[:, start:start + 10 * width].reshape(-1, 10, width)
                            segment.copy_(segment[:, -1:].clone().expand_as(segment))
                    else:
                        ages = loaded.wrapped_env.episode_length_buf.cpu().numpy()
                        frames = changed[:, CURRENT].cpu().numpy()
                        for age in np.unique(ages):
                            slots = np.flatnonzero(ages == age)
                            if age not in bank:
                                missing += len(slots)
                                continue
                            current, history, scale = bank[int(age)]
                            distances = ((frames[slots, None, :] / scale - current[None, :, :]) ** 2).sum(axis=-1)
                            selected = history[distances.argmin(axis=1)]
                            changed[slots[:, None], OLDER] = torch.from_numpy(selected)
                    modified = obs.clone(recurse=False)
                    modified.set("actor", changed)
                    return loaded.policy(modified)

                metrics = run_evaluation_episodes(env, loaded.wrapped_env, policy, rounds=rounds, seed=seed).to_dict()
            finally:
                env.close()
            outputs[name][arm] = {"metrics": metrics, "no_same_age_donor_observation_calls": missing,
                                  "donor": foreign if arm == "other_condition_donor" else name if arm == "same_condition_donor" else None}
            scores.append({"scenario": name, "arm": arm, "goals_per_episode": metrics["summary"]["goals_per_episode"],
                           "drop_rate": metrics["summary"]["drop_rate"], "episodes": len(metrics["episodes"]),
                           "no_same_age_donor_observation_calls": missing})
            print("History:", scores[-1], flush=True)
    return {"model": model, "seed": seed, "donor_sources": donors, "scores": scores, "episodes": outputs,
            "interpretation": "Ablations may create off-distribution inputs. Same-condition donors control for substituting inconsistent histories. Current readings and target are preserved in both donor arms."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("p3_v3", "p3_rma_v2"))
    parser.add_argument("analysis", choices=("nonlinear", "history"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if (args.checkpoint is None) != (args.config is None):
        parser.error("Supply the checkpoint and its overlay together.")
    if args.out.exists() or args.out.with_suffix(".csv").exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    if args.analysis == "nonlinear":
        result = nonlinear(args.model, 23011, args.envs or 192, args.steps, args.checkpoint, args.config)
    else:
        result = history_ablation(args.model, 0, args.envs or 16, args.rounds, args.checkpoint, args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with args.out.with_suffix(".csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result["scores"][0])
        writer.writeheader()
        writer.writerows(result["scores"])


if __name__ == "__main__":
    main()
