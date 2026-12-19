"""Audit P2 action magnitude and reward components on matched official CPU rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from hw2_dexhand.eval.config import compose_evaluation, create_env
from hw2_dexhand.eval.policy import load_policy
from hw2_dexhand.eval.rollout import run_evaluation_episodes
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import sha256


class ActionAudit:
    def __init__(self, env, wrapped):
        self.env, self.wrapped = env, wrapped
        self.steps = 0
        self.totals = np.zeros(5)
        self.rewards = np.zeros(len(env.reward_manager.step_reward_names))

    def get_observations(self):
        return self.wrapped.get_observations()

    @property
    def episode_length_buf(self):
        return self.wrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.wrapped.episode_length_buf = value
        self.active = np.ones(self.env.num_envs, dtype=bool)
        self.previous = np.zeros((self.env.num_envs, 16), dtype=np.float32)

    def step(self, actions):
        raw = actions.cpu().numpy()
        applied = raw.clip(-1, 1)
        change = (applied - self.previous)[self.active]
        active = applied[self.active]
        self.totals += [np.abs(raw[self.active]).mean(axis=1).sum(),
                        np.abs(active).mean(axis=1).sum(),
                        (np.abs(active) >= 1).mean(axis=1).sum(),
                        np.abs(change).mean(axis=1).sum(),
                        np.square(change).mean(axis=1).sum()]
        result = self.wrapped.step(actions)
        self.rewards += self.env.reward_manager.step_rewards.cpu().numpy()[self.active].sum(axis=0)
        self.steps += int(self.active.sum())
        self.active &= ~result[2].cpu().numpy().astype(bool).reshape(-1)
        self.previous = applied
        return result


def training_tags(path):
    accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
    tags = accumulator.Tags()["scalars"]
    reward = {}
    for name in tags:
        if "reward" in name.casefold():
            events = [event for event in accumulator.Scalars(name) if 650 <= event.step <= 700]
            if events:
                reward[name] = {"mean_steps_650_700": float(np.mean([e.value for e in events])),
                                "points": len(events)}
    return {"all_scalar_tags": tags, "reward_tags_steps_650_700": reward}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reward-overlay", type=Path)
    parser.add_argument("--train-log", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    rows = []
    torch.set_num_threads(4)
    for part in reference["parts"]:
        spec = parse_cell(part["cell"])
        cfg, _ = compose_evaluation(spec, args.reward_overlay or part["config"])
        env = create_env(cfg, num_envs=16, root_dir=Path.cwd())
        try:
            loaded = load_policy(cfg, env, part["checkpoint"], device="cpu")
            audit = ActionAudit(env, loaded.wrapped_env)
            metrics = run_evaluation_episodes(env, audit, loaded.policy, rounds=4, seed=0).to_dict()
            same = metrics["episodes"] == part["metrics"]["episodes"]
            term_means = dict(zip(env.reward_manager.step_reward_names, (audit.rewards / audit.steps).tolist()))
            total = sum(term_means.values())
            row = {"cell": spec.key, "steps": audit.steps, "official_episode_records_equal": same,
                   "metrics": metrics["summary"], "action_mean_abs_raw": audit.totals[0] / audit.steps,
                   "action_mean_abs_applied": audit.totals[1] / audit.steps,
                   "action_fraction_saturated": audit.totals[2] / audit.steps,
                   "action_mean_abs_change": audit.totals[3] / audit.steps,
                   "action_rms_change": float(np.sqrt(audit.totals[4] / audit.steps)),
                   "weighted_terms_before_dt": term_means, "net_weighted_reward_before_dt": total,
                   "action_rate_abs_fraction_of_net": abs(term_means.get("action_rate", 0.) / total) if total else None}
            rows.append(row)
            print(json.dumps(row), flush=True)
        finally:
            env.close()
    result = {"official_reference": str(args.reference), "reference_sha256": sha256(args.reference),
              "reward_overlay": str(args.reward_overlay) if args.reward_overlay else reference["config"],
              "train_log": training_tags(args.train_log), "rows": rows}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
