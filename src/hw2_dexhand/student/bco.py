"""Single-ball behavioral cloning from state transitions with a matched oracle."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from hw2_dexhand.student.distill import atomic_save, episode_split, fit, seed_all, sha256

CELL = "so3_absolute/ball"
POLICY_WIDTH = 115


def state_pairs(data):
    """Match one environment across steps and exclude every reset boundary."""
    meta = data["metadata"]
    if (meta["cell"] != CELL or meta.get("expert_probability") != 1.0
            or meta.get("action_delay_probability", 0.0) != 0.0):
        raise ValueError("BCO requires a single policy's undelayed P1 ball rollout")
    steps, envs = meta["steps"], meta["num_envs"]
    if steps < 2 or envs < 1:
        raise ValueError("Expected at least two consecutive steps")
    observations = data["observations"].float().reshape(steps, envs, POLICY_WIDTH)
    actions = data["actions"].float().reshape(steps, envs, 16)
    episodes = data["episode_ids"].reshape(steps, envs)
    mask = episodes[:-1] == episodes[1:]
    current, following = observations[:-1][mask], observations[1:][mask]
    if not len(current):
        raise ValueError("Rollout contains no within-episode transitions")
    return current, following, actions[:-1][mask], episodes[:-1][mask]


def inverse_observations(current, following):
    # Omit joint command history and the relative goal from both states.
    # Next-step joint targets would leak the controller command.
    physical = lambda obs: torch.cat((obs[:, :48], obs[:, 96:105], obs[:, 109:115]), dim=1)
    return torch.cat((physical(current), physical(following)), dim=1)


def fit_inverse(features, actions, episodes, args):
    train, validation = episode_split(episodes, args.seed)
    features, actions = features.to(args.device), actions.to(args.device)
    train, validation = train.to(args.device), validation.to(args.device)
    mean = features[train].mean(dim=0)
    scale = features[train].std(dim=0, unbiased=False).clamp_min(1e-3)
    features = (features - mean) / scale
    targets = actions.clamp(-1, 1)
    model = nn.Sequential(nn.Linear(features.shape[1], 256), nn.ELU(),
                          nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 16), nn.Tanh()).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_loss, best_state = float("inf"), None
    for _ in range(args.epochs):
        for batch in train[torch.randperm(len(train), device=args.device)].split(args.batch_size):
            optimizer.zero_grad()
            loss = F.mse_loss(model(features[batch]), targets[batch])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            score = F.mse_loss(model(features[validation]), targets[validation]).item()
            if score < best_loss:
                best_loss = score
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("Inverse model did not produce a finite validation loss")
    model.load_state_dict(best_state)
    with torch.no_grad():
        constant = targets[train].mean(dim=0)
        baseline = (targets[validation] - constant).square().mean().item()
    return model.eval(), mean, scale, {"inverse_validation_mse": best_loss, "constant_validation_mse": baseline,
                                      "train_transitions": len(train), "validation_transitions": len(validation)}


def run(args):
    seed_all(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    learner = torch.load(args.learner, map_location="cpu", weights_only=True)
    expert = torch.load(args.expert, map_location="cpu", weights_only=True)
    current, following, actions, episodes = state_pairs(learner)
    inverse, mean, scale, metrics = fit_inverse(inverse_observations(current, following), actions, episodes, args)
    current, following, oracle, episodes = state_pairs(expert)
    with torch.no_grad():
        expert_features = inverse_observations(current, following).to(args.device)
        pseudo = inverse((expert_features - mean) / scale).cpu()
    oracle = oracle.clamp(-1, 1)
    expert_meta = expert["metadata"]
    learner_meta = learner["metadata"]
    config_hash = sha256(args.student_config)
    if any(meta["student_config_sha256"] != config_hash for meta in (expert_meta, learner_meta)):
        raise ValueError("Observation configuration differs from the input rollouts")
    source_sha = {"expert_rollout_sha256": sha256(args.expert), "learner_rollout_sha256": sha256(args.learner)}
    for name, labels in (("bco", pseudo), ("oracle", oracle)):
        # The oracle is only a matched reference. No true expert labels enter inverse training or BCO fitting.
        meta = expert_meta | source_sha | {"samples": len(current), "inverse_action_labels": name == "bco"}
        if name == "bco":
            meta["student_pretraining_samples"] = learner_meta["teacher_training_samples"] + learner_meta["samples"]
        dataset = output / name / "pairs.pt"
        dataset.parent.mkdir()
        atomic_save({"observations": current, "actions": labels, "episode_ids": episodes, "metadata": meta}, dataset)
        fit(SimpleNamespace(**vars(args) | {"dataset": str(dataset), "output": str(dataset.parent),
                            "mode": "bc", "teacher": None, "teacher_config": None, "initial": None,
                            "resume": None, "action_target": "clipped"}))
    metrics.update(source_sha, expert_transitions=len(current), expert_action_mse_diagnostic=F.mse_loss(pseudo, oracle).item())
    (output / "summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", required=True)
    parser.add_argument("--expert", required=True)
    parser.add_argument("--student-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.learning_rate) <= 0:
        parser.error("Training settings must be positive")
    run(args)


if __name__ == "__main__":
    main()
