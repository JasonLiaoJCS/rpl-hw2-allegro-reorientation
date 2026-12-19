"""Offline probes of frozen CPU policies. Never imported by a training entry point."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hw2_dexhand.eval.challenges import Challenge, load_challenges
from hw2_dexhand.eval.config import compose_evaluation, compose_student, create_env, graded_actor_violations
from hw2_dexhand.eval.policy import load_policy
from hw2_dexhand.eval.tasks import parse_cell

P3 = "adapt/yaw_absolute/ball"
P2 = "multi/yaw_absolute"
MODELS = {
    "p3_v3": (P3, "p3_asym_v3"),
    "p3_rma_v2": (P3, "p3_rma_v2"),
    "p2_v3": (P2, "p2_v3"),
}
PHYSICS = ("mass_scale", "friction_scale", "com_x_m", "com_y_m", "com_z_m", "kp_scale")
OBJECTS = ("ball", "cube", "cylinder")
BINS = ((0, 5), (5, 10), (10, 20), (20, 50), (50, None))
SINGLE_FRAME = np.r_[32:48, 80:96, 102:109]
ALPHA = .01


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physics_labels(env):
    manager = env.event_manager
    obj = manager.get_term_cfg("randomize_object_physics").func
    hand = manager.get_term_cfg("randomize_hand_gains").func
    return torch.cat((obj.privileged, hand.privileged), dim=1)


def collect(name, num_envs, steps, seed, challenge=None, checkpoint=None, overlay=None, fresh_episodes=False):
    cell, stem = MODELS[name]
    checkpoint = checkpoint or (Path("models") / (stem + ".pt"))
    overlay = overlay or (Path("configs/selected") / (stem + ".yaml"))
    spec = parse_cell(cell)
    if challenge is None:
        cfg = compose_student(spec, overlay)
    else:
        cfg = challenge.apply(compose_evaluation(spec, overlay)[0])
    errors = graded_actor_violations(cfg, spec.track)
    if errors:
        raise ValueError(errors)
    env = create_env(cfg, num_envs=num_envs, root_dir=Path.cwd())
    hooks = []
    try:
        env.seed(seed)
        env.init_state()
        loaded = load_policy(cfg, env, checkpoint, device="cpu")
        policy = loaded.policy.eval()
        captured = {}
        # RSL-RL can reuse one activation module at every depth. Read the
        # post-activation input of each distinct downstream Linear layer.
        linears = [layer for layer in policy.mlp if isinstance(layer, nn.Linear)]
        for i, layer in enumerate(linears[1:]):
            key = f"hidden{i + 1}"
            hooks.append(layer.register_forward_pre_hook(lambda _m, args, k=key: captured.update({k: args[0]})))
        if name == "p3_rma_v2":
            hooks.append(policy.context_encoder.register_forward_hook(
                lambda _m, _a, out: captured.update({"rma_latent": out})))
        if len(hooks) != (2 if name == "p3_v3" else 3):
            raise ValueError("Unexpected representation architecture")
        if cell == P2:
            event = env.event_manager.get_term_cfg("reset_from_grasp_caches").func
            object_ids = event.active_ids.cpu().numpy().copy()
            if not np.array_equal(object_ids, np.arange(num_envs) % len(OBJECTS)):
                raise ValueError("The fixed mixed-pool assignment changed")
        else:
            obj = cfg.env.events.randomize_object_physics.params
            hand = cfg.env.events.randomize_hand_gains.params
            low = np.array([obj.mass_scale_range[0], obj.friction_scale_range[0],
                            *([obj.com_offset_range[0]] * 3), hand.kp_scale_range[0]])
            high = np.array([obj.mass_scale_range[1], obj.friction_scale_range[1],
                             *([obj.com_offset_range[1]] * 3), hand.kp_scale_range[1]])
            limits = env.scene["robot"].data.soft_joint_pos_limits("cpu")
            joint_mid = limits.mean(dim=-1)
            joint_half_range = (limits[..., 1] - limits[..., 0]) / 2
        records = {}
        slots = np.arange(num_envs)
        episode = slots.copy()
        age = np.zeros(num_envs, dtype=np.int32)
        next_episode = num_envs
        complete = 0
        wrapped = loaded.wrapped_env
        if fresh_episodes:
            wrapped.episode_length_buf = torch.zeros(num_envs, dtype=torch.int64)
        with torch.inference_mode():
            obs = wrapped.get_observations()
            for i in range(steps):
                actor_input = torch.cat([obs[key] for key in policy.obs_groups], dim=1)
                expected = 109 if cell == P2 else 354
                if actor_input.shape != (num_envs, expected):
                    raise ValueError(f"Wrong actor input shape: {actor_input.shape}")
                action = policy(obs)
                if i == 0:
                    widths = [captured[f"hidden{j + 1}"].shape[-1] for j in range(len(linears) - 1)]
                    if widths != [layer.in_features for layer in linears[1:]]:
                        raise ValueError("The captured representations do not match actor layer widths")
                labels = object_ids if cell == P2 else physics_labels(env).cpu().numpy()
                if cell == P3 and (np.any(labels < low - 1e-6) or np.any(labels > high + 1e-6)):
                    raise ValueError("Physics buffer did not match the declared scenario bounds")
                row = {"input": actor_input.cpu().numpy(), "action": action.cpu().numpy(), "labels": labels,
                       "episode": episode, "slot": slots, "age": age,
                       **{key: value.cpu().numpy() for key, value in captured.items()}}
                if cell == P3:
                    joint = actor_input[:, 144:160] * joint_half_range + joint_mid
                    row["mean_tracking_error_rad"] = (actor_input[:, 304:320] - joint).abs().mean(dim=1).cpu().numpy()
                for key, value in row.items():
                    if i == 0:
                        records[key] = np.empty((steps * num_envs, *value.shape[1:]), dtype=value.dtype)
                    records[key][i * num_envs:(i + 1) * num_envs] = value
                obs, _, dones, _ = wrapped.step(action)
                ended = dones.cpu().numpy().astype(bool).ravel()
                count = np.count_nonzero(ended)
                episode[ended] = np.arange(next_episode, next_episode + count)
                next_episode += count
                complete += count
                age += 1
                age[ended] = 0
        for key, value in records.items():
            if not np.isfinite(value).all():
                raise ValueError(f"Non-finite values: {key}")
        by_episode = np.unique(records["episode"], return_index=True, return_inverse=True)
        if not np.array_equal(records["labels"], records["labels"][by_episode[1]][by_episode[2]]):
            raise ValueError("Physics/object identity changed within a reset episode")
        info = {"checkpoint": checkpoint.as_posix(), "checkpoint_sha256": sha(checkpoint),
                "config": overlay.as_posix(), "config_sha256": sha(overlay),
                "seed": seed, "environments": num_envs, "control_steps_per_environment": steps,
                "completed_episodes": int(complete), "observed_episodes": len(by_episode[0]),
                "rows": len(records["age"]), "backend": "CPU MuJoCo",
                "feature_widths": {key: v.shape[1] for key, v in records.items()
                                   if key == "input" or key.startswith("hidden") or key == "rma_latent"},
                "scenario": challenge.name if challenge else "training_distribution"}
        if cell == P3:
            info["bounds"] = np.stack((low, high), axis=1).tolist()
        else:
            records["single_frame"] = records["input"][:, SINGLE_FRAME]
        return records, info
    finally:
        for hook in hooks:
            hook.remove()
        env.close()


def split(data, seed, multi=False):
    slots = np.unique(data["slot"])
    rng = np.random.default_rng(seed)
    arms = (slots[slots % 3 == obj] for obj in range(3)) if multi else (slots,)
    held = np.concatenate([rng.permutation(arm)[:max(1, len(arm) // 4)] for arm in arms])
    test = np.isin(data["slot"], held)
    assert not np.intersect1d(data["episode"][test], data["episode"][~test]).size
    return ~test, test


def episode_weights(episodes):
    _, inverse, count = np.unique(episodes, return_inverse=True, return_counts=True)
    weights = 1. / count[inverse]
    return weights / weights.sum()


def shuffled_labels(y, episodes, rng):
    _, index, inverse = np.unique(episodes, return_index=True, return_inverse=True)
    return y[index][rng.permutation(len(index))][inverse]


def age_windows(age):
    yield "all", np.ones(len(age), dtype=bool)
    yield "20+", age >= 20
    for low, high in BINS:
        mask = age >= low
        if high is not None:
            mask &= age < high
        yield f"[{low},{high})" if high is not None else f"{low}+", mask


def normalizer(x, weights):
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    return center, np.where(scale > 1e-8, scale, 1.)


def ridge(x, y, weights):
    center, scale = normalizer(x, weights)
    tx = torch.from_numpy((x - center) / scale)
    ty = torch.from_numpy(y.astype(np.float64))
    ty_mean = torch.from_numpy(np.average(y, axis=0, weights=weights))
    w = torch.from_numpy(weights[:, None])
    gram = tx.T @ (w * tx)
    gram.diagonal().add_(ALPHA)
    coef = torch.linalg.solve(gram, tx.T @ (w * (ty - ty_mean))).numpy()
    return lambda x: (x - center) / scale @ coef + ty_mean.numpy()


def r_squared(y, prediction, weights):
    baseline = np.average(y, axis=0, weights=weights)
    ss_tot = np.average((y - baseline) ** 2, axis=0, weights=weights)
    mse = np.average((y - prediction) ** 2, axis=0, weights=weights)
    return [float(1 - error / total) if total > 1e-14 else None for error, total in zip(mse, ss_tot)]


def regression(data, seed):
    train, test = split(data, seed)
    y = data["labels"]
    test_ages = data["age"][test]
    random = np.random.default_rng(seed + 1)
    rows = []
    predictors = {}
    for layer in [key for key in ("input", "hidden1", "hidden2", "rma_latent") if key in data]:
        for fit_window in ("all", "20+"):
            fit = train if fit_window == "all" else train & (data["age"] >= 20)
            weights = episode_weights(data["episode"][fit])
            shuffled = shuffled_labels(y[fit], data["episode"][fit], random)
            predictors[(layer, fit_window)] = ridge(data[layer][fit], y[fit], weights)
            variants = {
                "ridge": predictors[(layer, fit_window)],
                "shuffled_episode_labels": ridge(data[layer][fit], shuffled, weights),
                "train_constant": lambda x: np.broadcast_to(np.average(y[fit], axis=0, weights=weights), (len(x), 6)),
            }
            for method, predict in variants.items():
                prediction = predict(data[layer][test])
                for age, mask in age_windows(test_ages):
                    if not mask.any():
                        continue
                    episodes = data["episode"][test][mask]
                    r2 = r_squared(y[test][mask], prediction[mask], episode_weights(episodes))
                    rows.extend({"layer": layer, "fit_age": fit_window, "test_age": age, "method": method,
                                 "property": prop, "r2": value, "rows": int(mask.sum()),
                                 "episodes": int(len(np.unique(episodes)))}
                                for prop, value in zip(PHYSICS, r2))
    return rows, predictors


def logistic(x, y, weights):
    center, scale = normalizer(x, weights)
    features = torch.from_numpy((x - center) / scale)
    labels = torch.as_tensor(y, dtype=torch.long)
    w = torch.from_numpy(weights)
    head = nn.Linear(x.shape[1], 3, dtype=torch.float64)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    opt = torch.optim.LBFGS(head.parameters(), max_iter=90, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (w * nn.functional.cross_entropy(head(features), labels, reduction="none")).sum()
        loss = loss + .5 * ALPHA * head.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)

    @torch.no_grad()
    def predict(features):
        return head(torch.from_numpy((features - center) / scale)).argmax(dim=1).numpy()

    return predict


def classification(data, seed):
    train, test = split(data, seed, multi=True)
    y = data["labels"]
    w = episode_weights(data["episode"][train])
    shuffled = shuffled_labels(y[train], data["episode"][train], np.random.default_rng(seed + 1))
    rows = []
    for layer in ("single_frame", "input", "hidden1", "hidden2", "hidden3"):
        for method, labels in (("logistic", y[train]), ("shuffled_episode_labels", shuffled)):
            model = logistic(data[layer][train], labels, w)
            predictions = model(data[layer][test])
            for age, mask in age_windows(data["age"][test]):
                if not mask.any():
                    continue
                truth = y[test][mask]
                pred = predictions[mask]
                episodes = data["episode"][test][mask]
                confusion = np.bincount(truth.astype(int) * 3 + pred, minlength=9).reshape(3, 3)
                per_class = (confusion.diagonal() / np.maximum(1, confusion.sum(axis=1))).tolist()
                rows.append({"layer": layer, "test_age": age, "method": method, "rows": len(truth),
                             "episodes": len(np.unique(episodes)), "accuracy": float(np.mean(truth == pred)),
                             "episode_weighted_accuracy": float(np.average(truth == pred, weights=episode_weights(episodes))),
                             "balanced_accuracy": float(np.mean(per_class)),
                             "recall_by_object": per_class, "confusion_true_rows": confusion.tolist()})
    return rows


def extrapolation(data, predictors, name):
    mask = data["age"] >= 20
    weights = episode_weights(data["episode"][mask])
    y = data["labels"][mask]
    rows = []
    for (layer, fit_age), predict in predictors.items():
        if fit_age != "20+":
            continue
        predicted = predict(data[layer][mask])
        mean = np.average(predicted, axis=0, weights=weights)
        actual = np.average(y, axis=0, weights=weights)
        predicted_abs = np.average(np.abs(predicted), axis=0, weights=weights)
        sampled_abs = np.average(np.abs(y), axis=0, weights=weights)
        rows.extend({"scenario": name, "layer": layer, "property": prop, "predicted_mean": float(p),
                     "sampled_mean": float(a), "predicted_mean_abs": float(pa), "sampled_mean_abs": float(sa),
                     "rows": int(mask.sum())} for prop, p, a, pa, sa in
                    zip(PHYSICS, mean, actual, predicted_abs, sampled_abs))
    return rows


def paired_behavior(seed, envs, steps, small_mass_only=False):
    rows, sources = [], []
    interventions = (("mass_pm2pct", .98, 1.02),) if small_mass_only else (
        ("mass", .5, 1.5), ("friction", .6, 1.4),
    )
    for prop, low, high in interventions:
        arms = []
        for tag, value in (("low", low), ("high", high)):
            mass, friction = (1., value) if prop == "friction" else (value, 1.)
            challenge = Challenge(f"paired_{prop}_{tag}", overrides=(
                f"env.events.randomize_object_physics.params.mass_scale_range=[{mass},{mass}]",
                f"env.events.randomize_object_physics.params.friction_scale_range=[{friction},{friction}]",
                "env.events.randomize_object_physics.params.com_offset_range=[0.,0.]",
                "env.events.randomize_hand_gains.params.kp_scale_range=[1.,1.]",
            ))
            data, source = collect("p3_v3", envs, steps, seed, challenge)
            arms.append(data)
            sources.append(source)
        a, b = arms
        np.testing.assert_allclose(a["input"][:envs], b["input"][:envs], atol=1e-6, rtol=0)
        before_first_reset = (a["episode"] == a["slot"]) & (b["episode"] == b["slot"])
        raw_diff = a["action"] - b["action"]
        clipped_diff = np.clip(a["action"], -1, 1) - np.clip(b["action"], -1, 1)
        for step in range(steps):
            mask = before_first_reset & (a["age"] == step)
            if mask.any():
                rows.append({"property": prop, "step": step, "paired_environments": int(mask.sum()),
                             "raw_action_rms_difference": float(np.sqrt(np.mean(raw_diff[mask] ** 2))),
                             "applied_action_rms_difference": float(np.sqrt(np.mean(clipped_diff[mask] ** 2)))})
    return rows, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--envs", type=int, default=192)
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--public-envs", type=int, default=48)
    parser.add_argument("--public-steps", type=int, default=220)
    parser.add_argument("--paired", action="store_true", help="P3 v3 matched-state in-range interventions only")
    parser.add_argument("--paired-small-mass", action="store_true",
                        help="With --paired, compare mass scales 0.98 and 1.02")
    parser.add_argument("--checkpoint", type=Path, help="Use a candidate checkpoint with the selected actor layout")
    parser.add_argument("--config", type=Path, help="Overlay matching the supplied P2 checkpoint")
    parser.add_argument("--seed", type=int, default=23011)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".csv").exists():
        raise FileExistsError(args.out)
    if args.envs < 12 or args.steps <= 20 or (args.public and args.model == "p2_v3"):
        parser.error("Require at least 12 environments and 21 steps; public challenges are P3-only.")
    if args.paired and (args.model != "p3_v3" or args.public):
        parser.error("Paired interventions are a separate P3 v3 analysis.")
    if args.paired_small_mass and not args.paired:
        parser.error("--paired-small-mass requires --paired.")
    if (args.checkpoint is None) != (args.config is None) or (args.checkpoint and args.paired):
        parser.error("Provide both --checkpoint and --config for a compatible actor probe.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    result = {"model": args.checkpoint.stem if args.checkpoint else args.model, "probe_regularization": ALPHA,
              "split": "Fixed 75/25 split by environment slot, no shared episodes; P2 stratified by object.",
              "train_seed": args.seed, "raw_observation_inputs": True,
              "controls": "Labels permuted by episode in training only; P3 also uses a train-set mean.",
              "interpretation": "Linear decodability is an association, not a causal intervention or evidence the actor uses the label.",
              "class_order": OBJECTS if args.model == "p2_v3" else None}
    if args.paired:
        result = {"model": args.model, "interpretation": "Matched reset observations, in-range physics intervention, before either reset. Reported actions include post-clamp commands, not contact force."}
        result["scores"], result["sources"] = paired_behavior(
            args.seed, args.envs, args.steps, args.paired_small_mass,
        )
    else:
        data, result["source"] = collect(args.model, args.envs, args.steps, args.seed,
                                         checkpoint=args.checkpoint, overlay=args.config)
        print("Collection:", result["source"], flush=True)
    if args.model == "p2_v3":
        result["scores"] = classification(data, args.seed)
    elif not args.paired:
        result["scores"], predictors = regression(data, args.seed)
        result["public"] = []
        if args.public:
            result["public_sources"] = []
            for challenge in load_challenges("public"):
                public, source = collect(args.model, args.public_envs, args.public_steps, args.seed + 1, challenge,
                                         checkpoint=args.checkpoint, overlay=args.config)
                result["public"].extend(extrapolation(public, predictors, challenge.name))
                result["public_sources"].append(source)
                print("Public:", challenge.name, source["rows"], flush=True)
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
