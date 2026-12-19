"""Collect three P1 experts into one blind SO(3) DAgger student."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
from tensordict import TensorDict
import torch

from hw2_dexhand.eval.config import compose_evaluation
from hw2_dexhand.eval.tasks import parse_cell

CELL = "multi/so3_absolute"
EXPERTS = {"ball": "p1_ball_v3", "cube": "p1_cube_v2", "cylinder": "p1_cylinder_v3"}
PREFIX_TERMS = ("joint_pos", "joint_target", "object_pos", "goal_rel_quat")
TEACHER_WIDTH = {"ball": 115, "cube": 119, "cylinder": 119}


def project_observations(obs, obj):
    policy = obs["policy"]
    if policy.shape[-1] != TEACHER_WIDTH[obj]:
        raise ValueError(f"Unexpected {obj} observation width: {policy.shape[-1]}")
    return TensorDict({"policy": policy[..., :109]}, batch_size=obs.batch_size)


def projection_for(spec, student_spec, teacher_cfg, student_config):
    if spec.track != "single" or spec.task != "so3_absolute" or student_spec.key != CELL:
        raise ValueError("Projection is only defined for the three P1 SO(3) teachers and the multi SO(3) student")
    multi_cfg, _ = compose_evaluation(parse_cell(f"{CELL}/{spec.obj}"), student_config)
    expert_terms = {k: OmegaConf.to_container(v, resolve=True)
                    for k, v in teacher_cfg.env.observations.policy.terms.items() if v is not None}
    student_terms = {k: OmegaConf.to_container(v, resolve=True)
                     for k, v in multi_cfg.env.observations.policy.terms.items() if v is not None}
    if tuple(student_terms) != PREFIX_TERMS or tuple(expert_terms)[:4] != PREFIX_TERMS:
        raise ValueError("P1-to-multi observation order changed")
    if {name: expert_terms[name] for name in PREFIX_TERMS} != student_terms:
        raise ValueError("P1-to-multi observation definitions changed")
    if list(multi_cfg.algo.obs_groups.actor) != ["policy"]:
        raise ValueError("Projected student must read only its policy tensor")
    if OmegaConf.to_container(teacher_cfg.env.actions, resolve=True) != OmegaConf.to_container(multi_cfg.env.actions, resolve=True):
        raise ValueError("P1 teacher and multi student action definitions differ")
    return lambda obs: project_observations(obs, spec.obj)


def train(args):
    from hw2_dexhand.student.distill import aggregate_collections, atomic_save, collect, fit

    torch.set_num_threads(args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    student, aggregate = None, None
    for round_index in range(args.rounds):
        folder = output / f"round_{round_index:03d}"
        sources, combined = [], None
        probability = 1 - round_index / max(1, args.rounds - 1)
        for index, (obj, name) in enumerate(EXPERTS.items()):
            options = SimpleNamespace(
                **vars(args) | {"cell": f"so3_absolute/{obj}", "teacher": f"models/{name}.pt",
                                "teacher_config": f"configs/selected/{name}.yaml", "student": student,
                                "output": str(folder / f"{obj}.pt"),
                                "seed": args.seed + 1000 * index + round_index,
                                "expert_probability": probability}
            )
            path = collect(options, projected_student_cell=CELL)
            data = torch.load(path, map_location="cpu", weights_only=True)
            sources.append(data["metadata"])
            combined = data if combined is None else aggregate_collections(combined, data)
        assert combined is not None
        aggregate = combined if aggregate is None else aggregate_collections(aggregate, combined)
        count = len(aggregate["observations"])
        assert count == (round_index + 1) * args.steps * args.num_envs * len(EXPERTS)
        aggregate["metadata"].update(
            cell=CELL, samples=count, collection_samples_cumulative=count, student_pretraining_samples=0,
            teacher_training_samples=sum(item["teacher_training_samples"] for item in sources),
            teacher_round_sources=sources, student_projection=[0, 109], expert_probability=probability,
        )
        dataset = folder / "aggregate.pt"
        atomic_save(aggregate, dataset)
        fit_options = SimpleNamespace(**vars(args) | {"dataset": str(dataset), "output": str(folder), "mode": "bc",
                                      "teacher": None, "teacher_config": None, "initial": student, "resume": None,
                                      "action_target": args.action_target})
        student = str(fit(fit_options))
    print(f"Final report-only student: {student}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--action-target", choices=("raw", "clipped"), default="raw")
    args = parser.parse_args(argv)
    if min(args.rounds, args.steps, args.num_envs, args.epochs, args.batch_size, args.threads) <= 0:
        parser.error("Round, step, batch and thread counts must be positive")
    train(args)


if __name__ == "__main__":
    main()
