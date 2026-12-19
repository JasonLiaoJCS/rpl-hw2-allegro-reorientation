"""Expert collection, behavior cloning and on-policy RMA adaptation.

Run with the configured UniLab Python, e.g.:
  python -m hw2_dexhand.student.distill --help
No held-out challenge configuration is ever applied during collection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from hw2_dexhand.eval.config import compose_student, create_env, graded_actor_violations
from hw2_dexhand.eval.policy import load_policy, resolve_checkpoint
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.layout import validate_teacher_layout
from hw2_dexhand.student.models import (
    HistoryLatentActor,
    PrivilegedTeacherActor,
    actor_checkpoint,
    initialize_student,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(payload, path):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def make_actor(cfg, observations, device):
    validate_teacher_layout(cfg)
    actor_cfg = copy.deepcopy(OmegaConf.to_container(cfg.algo.actor, resolve=True))
    cls = resolve_callable(actor_cfg.pop("class_name"))
    groups = OmegaConf.to_container(cfg.algo.obs_groups, resolve=True)
    return cls(observations, groups, "actor", 16, **actor_cfg).to(device)


def legal_student(spec, cfg):
    if spec.track in ("adapt", "multi"):
        violations = graded_actor_violations(cfg, spec.track)
        if violations:
            raise ValueError("Illegal student observations: " + "; ".join(violations))
    cls = str(cfg.algo.actor.class_name)
    if "PrivilegedTeacherActor" in cls:
        raise ValueError("A privileged teacher is not a legal student")


def same_policy_layout(a, b):
    # Both run in one environment. Refuse to silently train on a different I/O.
    for key in ("env.observations.policy", "env.actions"):
        av = OmegaConf.to_container(OmegaConf.select(a, key), resolve=True)
        bv = OmegaConf.to_container(OmegaConf.select(b, key), resolve=True)
        if av != bv:
            raise ValueError(f"Teacher/student differ at {key}; use matching observation/action layouts")


def collect(args, *, projected_student_cell=None):
    """Collect expert labels, optionally on a student's visited states (DAgger)."""
    seed_all(args.seed)
    spec = parse_cell(args.cell)
    # compose_student enforces P3 TRAINING ranges. Do not use compose_evaluation.
    teacher_cfg = compose_student(spec, args.teacher_config)
    validate_teacher_layout(teacher_cfg)
    student_spec = parse_cell(projected_student_cell) if projected_student_cell else spec
    student_cfg = compose_student(student_spec, args.student_config)
    legal_student(student_spec, student_cfg)
    if projected_student_cell:
        from hw2_dexhand.student.multi_dagger import projection_for
        project = projection_for(spec, student_spec, teacher_cfg, args.student_config)
    else:
        same_policy_layout(teacher_cfg, student_cfg)
        project = None
    if spec.track == "adapt" and not args.cell.startswith("adapt/"):
        raise ValueError("Adaptation collection must use an adapt training cell")
    env = create_env(teacher_cfg, num_envs=args.num_envs, root_dir=Path.cwd())
    try:
        env.seed(args.seed)
        env.init_state()
        teacher_loaded = load_policy(teacher_cfg, env, args.teacher, device=args.device)
        teacher = teacher_loaded.policy.eval()
        wrapped = teacher_loaded.wrapped_env
        obs = wrapped.get_observations().to(args.device)
        student = None
        previous_samples = 0
        student_pretraining_samples = 0
        student_sha = None
        if args.student:
            student = make_actor(student_cfg, project(obs) if project else obs, args.device)
            state = torch.load(resolve_checkpoint(args.student), map_location=args.device, weights_only=False)
            student.load_state_dict(state["actor_state_dict"], strict=True)
            student.eval()
            previous_metadata = (state.get("infos") or {}).get("dataset_metadata", {})
            previous_samples = previous_metadata.get("collection_samples_cumulative", 0)
            student_pretraining_samples = previous_metadata.get(
                "student_pretraining_samples",
                0 if previous_metadata else state.get("unilab_logger_state", {}).get("tot_timesteps", 0),
            )
            student_sha = sha256(resolve_checkpoint(args.student))
        buffers = {"observations": [], "actions": [], "episode_ids": []}
        if isinstance(teacher, PrivilegedTeacherActor):
            buffers["latents"] = []
            # Sampled TRAINING-range physics (mass, friction, COM xyz, kp). Kept
            # for loss weighting only; it is never part of the student's input.
            buffers["physics"] = []
        episode_ids = torch.arange(args.num_envs, dtype=torch.long, device=args.device)
        next_episode = args.num_envs
        delay_probability = getattr(args, 'action_delay_probability', 0.)
        delay = None
        if delay_probability:
            from hw2_dexhand.student.training_perturbations import OneStepCommandDelay
            delay = OneStepCommandDelay(delay_probability)
        for _ in range(args.steps):
            with torch.inference_mode():
                expert_actions = teacher(obs)
                student_obs = project(obs) if project else obs
                groups = list(student_cfg.algo.obs_groups.actor)
                sensor = torch.cat([student_obs[str(g)] for g in groups], dim=-1)
                buffers["observations"].append(sensor.cpu().clone())
                buffers["actions"].append(expert_actions.cpu().clone())
                buffers["episode_ids"].append(episode_ids.cpu().clone())
                if "latents" in buffers:
                    buffers["latents"].append(teacher.context(obs).cpu().clone())
                    buffers["physics"].append(obs["critic"][..., -teacher.physics_dim:].cpu().clone())
                if student is None:
                    actions = expert_actions
                else:
                    # Per-environment mixture, not interpolation of two actions.
                    choose_expert = torch.rand(args.num_envs, 1, device=args.device) < args.expert_probability
                    actions = torch.where(choose_expert, expert_actions, student(student_obs))
                executed = delay(actions) if delay is not None else actions
                obs, _, dones, _ = wrapped.step(executed)
                obs = obs.to(args.device)
                done_ids = torch.nonzero(dones.to(args.device).bool().flatten()).flatten()
                if delay is not None:
                    delay.reset(done_ids)
                count = len(done_ids)
                episode_ids[done_ids] = torch.arange(next_episode, next_episode + count, device=args.device)
                next_episode += count
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        data = {key: torch.cat(value) for key, value in buffers.items()}
        if not all(torch.isfinite(data[k]).all() for k in ("observations", "actions")):
            raise ValueError("Collection contains non-finite observations/actions")
        data["metadata"] = {
            "cell": student_spec.key, "seed": args.seed, "steps": args.steps,
            "num_envs": args.num_envs, "samples": args.steps * args.num_envs,
            "teacher": str(resolve_checkpoint(args.teacher)),
            "teacher_sha256": sha256(resolve_checkpoint(args.teacher)),
            "teacher_config_sha256": sha256(args.teacher_config),
            "student_config_sha256": sha256(args.student_config),
            "student": str(args.student) if args.student else None,
            "student_sha256": student_sha,
            "expert_probability": args.expert_probability,
            "physics_sampling": "official training range; no held-out challenge applied",
            "collection_samples_cumulative": previous_samples + args.steps * args.num_envs,
        }
        teacher_state = torch.load(resolve_checkpoint(args.teacher), map_location="cpu", weights_only=False)
        if project:
            data["metadata"]["collection_cell"] = spec.key
            data["metadata"]["student_projection"] = [0, 109]
        data["metadata"]["teacher_training_samples"] = teacher_state.get("unilab_logger_state", {}).get("tot_timesteps", 0)
        data["metadata"]["student_pretraining_samples"] = (
            0 if student_sha == data["metadata"]["teacher_sha256"] else student_pretraining_samples
        )
        if delay_probability:
            data['metadata']['action_delay_probability'] = delay_probability
            data['metadata']['delay_semantics'] = 'One control step of command-request latency; previous requests cleared on episode reset. Labels remain clean-state immediate expert actions.'
        atomic_save(data, output)
        print(json.dumps(data["metadata"], ensure_ascii=False), flush=True)
        return output
    finally:
        env.close()


def episode_split(ids, seed, fraction=0.2):
    unique = torch.unique(ids)
    if len(unique) < 2:
        raise ValueError("Need at least two episodes for episode-disjoint validation")
    generator = torch.Generator().manual_seed(seed)
    # New episodes append higher IDs during DAgger aggregation. A fixed
    # probability stream keeps earlier episodes in the same partition.
    chosen = torch.rand(len(unique), generator=generator) < fraction
    chosen[0], chosen[1] = True, False
    selected = unique[chosen]
    validation = torch.isin(ids, selected)
    return torch.nonzero(~validation).flatten(), torch.nonzero(validation).flatten()


def supervised_action_targets(cfg, actions, mode):
    """Optional ablation: regress the executed clipped command, not its raw scale.

    Our integrated action clips to [-1,1] before scaling/integration. Changing
    these labels is control-equivalent for the teacher on each labelled state,
    but can change the learned student's generalization; evaluate it separately.
    Never clip the student's prediction in the loss (that can kill gradients).
    """
    if mode == "raw":
        return actions
    if mode != "clipped":
        raise ValueError(f"Unknown action target mode: {mode}")
    terms = list(cfg.env.actions.values())
    if not terms or not all(str(term.get("_target_", "")).endswith(".IntegratedJointPositionActionCfg")
                            for term in terms):
        raise ValueError("Clipped labels require the HW2 integrated action's [-1,1] contract")
    return actions.clamp(-1, 1)


SAMPLE_WEIGHT_MODES = ("none", "heavy")


def physics_sample_weights(physics, mode, gain):
    """Per-sample loss weights from the sampled TRAINING-range physics.

    ``heavy`` raises the weight of samples whose mass scale lies in the upper
    half of the official training range (1.0-1.5), quadratically up to
    ``1 + gain`` at 1.5. The simulated range itself is unchanged; only how much
    each training-range sample counts in the supervised loss changes.
    """
    if mode == "none":
        return None
    if mode != "heavy":
        raise ValueError(f"Unknown sample weight mode: {mode}")
    if physics.ndim != 2 or physics.shape[-1] != 6 or not len(physics):
        raise ValueError("Sample weighting expects six physics values per sample")
    if not torch.isfinite(physics).all() or not math.isfinite(float(gain)) or gain < 0:
        raise ValueError('Physics and nonnegative weighting gain must be finite')
    mass = physics[:, 0]
    if float(mass.min()) < 0.5 - 1e-4 or float(mass.max()) > 1.5 + 1e-4:
        raise ValueError("Mass scale outside the official training range; refusing to weight")
    return 1.0 + float(gain) * ((mass - 1.0) / 0.5).clamp(0, 1).square()


def aggregate_collections(previous, fresh, *, require_physics=False):
    """Append aligned rows; old unweighted datasets may lack optional physics."""
    result = dict(fresh)
    result['metadata'] = dict(fresh['metadata'])
    fields = ['observations', 'actions', 'episode_ids']
    for key in ('latents', 'physics'):
        if key in previous and key in fresh:
            fields.append(key)
        elif key in previous or key in fresh:
            if key == 'latents' or require_physics:
                raise ValueError(f'Cannot aggregate datasets with missing {key} rows')
            result.pop(key, None)
            result['metadata']['physics_omitted'] = 'Legacy unweighted round lacks physics; never invent or misalign values'
        elif key == 'physics' and require_physics:
            raise ValueError('Weighted aggregation requires physics in every round')
    for data in (previous, fresh):
        if any(len(data[key]) != len(data['observations']) for key in fields):
            raise ValueError('Collection fields have different row counts')
    offset = int(previous['episode_ids'].max()) + 1
    for key in fields:
        new = fresh[key] + offset if key == 'episode_ids' else fresh[key]
        result[key] = torch.cat((previous[key], new))
    return result


def fit(args):
    """Fit BC actions or the frozen-teacher RMA latent; keep validation episodes separate."""
    seed_all(args.seed)
    started = time.monotonic()
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    spec = parse_cell(data["metadata"]["cell"])
    cfg = compose_student(spec, args.student_config)
    legal_student(spec, cfg)
    if data["metadata"]["student_config_sha256"] != sha256(args.student_config):
        raise ValueError("Student config changed since collection; collect matching data")
    x, y = data["observations"].float(), data["actions"].float()
    if len(x) != len(y) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Invalid supervised dataset")
    target_mode = getattr(args, "action_target", "raw")
    y = supervised_action_targets(cfg, y, target_mode)
    train_ids, val_ids = episode_split(data["episode_ids"], args.seed)
    weight_mode = getattr(args, "sample_weight", "none")
    weight_gain = float(getattr(args, "sample_weight_gain", 0.0))
    weights = None
    if weight_mode != "none":
        if "physics" not in data:
            raise ValueError("Sample weighting needs stored training physics; collect with a privileged teacher")
        if len(data['physics']) != len(x):
            raise ValueError('Stored physics must align with every supervised row')
        weights = physics_sample_weights(data["physics"].float(), weight_mode, weight_gain)
        # Mean one on the training split keeps the learning-rate scale comparable.
        weights = weights / weights[train_ids].mean()
    dummy =TensorDict({"actor": x[:2], "policy": x[:2]}, batch_size=[min(2, len(x))])
    student = make_actor(cfg, dummy, args.device)
    if args.mode == "rma":
        if not isinstance(student, HistoryLatentActor) or "latents" not in data:
            raise ValueError("RMA requires HistoryLatentActor and teacher latent labels")
        if not args.teacher or not args.teacher_config:
            raise ValueError("RMA requires --teacher and --teacher-config for base-policy transfer")
        if sha256(resolve_checkpoint(args.teacher)) != data["metadata"]["teacher_sha256"]:
            raise ValueError("RMA teacher changed since collection")
        if sha256(args.teacher_config) != data["metadata"]["teacher_config_sha256"]:
            raise ValueError("RMA teacher config changed since collection")
        teacher_cfg = compose_student(spec, args.teacher_config)
        same_policy_layout(teacher_cfg, cfg)
        teacher_obs = TensorDict({"critic": torch.cat((x[:2], torch.zeros(len(x[:2]), 6)), dim=-1)},
                                 batch_size=[len(x[:2])])
        teacher = make_actor(teacher_cfg, teacher_obs, args.device)
        if not isinstance(teacher, PrivilegedTeacherActor):
            raise ValueError("RMA teacher must be PrivilegedTeacherActor")
        state = torch.load(resolve_checkpoint(args.teacher), map_location=args.device, weights_only=False)
        teacher.load_state_dict(state["actor_state_dict"], strict=True)
        initialize_student(student, teacher)
        student.requires_grad_(False)
        student.context_encoder.requires_grad_(True)
    elif student.obs_normalization:
        # Training split only; avoid leaking validation statistics.
        student.train()
        student.obs_normalizer.update(x[train_ids].to(args.device))
    if args.initial:
        initial = torch.load(resolve_checkpoint(args.initial), map_location=args.device, weights_only=False)
        if args.mode == "rma":
            context_state = {k.removeprefix("context_encoder."): v
                             for k, v in initial["actor_state_dict"].items()
                             if k.startswith("context_encoder.")}
            student.context_encoder.load_state_dict(context_state, strict=True)
        else:
            student.load_state_dict(initial["actor_state_dict"], strict=True)
    optimizer = torch.optim.Adam((p for p in student.parameters() if p.requires_grad), lr=args.learning_rate)
    first_epoch, best = 0, float("inf")
    dataset_hash, config_hash = sha256(args.dataset), sha256(args.student_config)
    if args.resume:
        state = torch.load(args.resume, map_location=args.device, weights_only=False)
        expected = {"dataset_sha256": dataset_hash, "config_sha256": config_hash,
                    "mode": args.mode, "split_scheme": "stable_episode_v1"}
        if target_mode != "raw":
            expected["action_target"] = target_mode
        if weight_mode != "none":
            expected["sample_weight"] = {"mode": weight_mode, "gain": weight_gain}
        if state["infos"].get("fit_contract") != expected:
            raise ValueError("Resume dataset/config/mode changed")
        student.load_state_dict(state["actor_state_dict"], strict=True)
        optimizer.load_state_dict(state["distill_optimizer_state_dict"])
        first_epoch, best = state["iter"] + 1, state["infos"]["best_validation_loss"]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume and Path(args.resume).resolve().parent != out.resolve():
        raise ValueError("Resume into the original output directory to preserve best.pt and fit history")
    OmegaConf.save(OmegaConf.load(args.student_config), out / "student_config.yaml")
    generator = torch.Generator().manual_seed(args.seed + first_epoch)
    if args.resume:
        generator.set_state(state["distill_generator_state"].cpu())

    def loss_for(indices):
        batch = x[indices].to(args.device)
        obs = TensorDict({"actor": batch, "policy": batch}, batch_size=[len(batch)])
        if weights is None:
            def error(prediction, target):
                return torch.nn.functional.mse_loss(prediction, target)
        else:
            sample_weight = weights[indices].to(args.device)

            def error(prediction, target):
                return (sample_weight * (prediction - target).square().mean(dim=-1)).mean()
        action_loss = error(student(obs), y[indices].to(args.device))
        if args.mode == "rma":
            latent_loss = error(student.context(obs), data["latents"][indices].to(args.device))
            return latent_loss + args.action_weight * action_loss
        return action_loss

    for epoch in range(first_epoch, args.epochs):
        student.train()
        order = train_ids[torch.randperm(len(train_ids), generator=generator)]
        train_sum = 0.0
        for indices in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(indices)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite distillation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            train_sum += float(loss.detach()) * len(indices)
        student.eval()
        with torch.no_grad():
            val_loss = sum(float(loss_for(ids)) * len(ids) for ids in val_ids.split(args.batch_size)) / len(val_ids)
        improved = val_loss < best
        best = min(best, val_loss)
        record = {"epoch": epoch, "train_loss": train_sum / len(train_ids),
                  "validation_loss": val_loss, "validation_kind": "expert agreement, not task performance"}
        infos = {"best_validation_loss": best, "dataset_metadata": data["metadata"],
                 "fit_contract": {"dataset_sha256": dataset_hash,
                                  "config_sha256": config_hash, "mode": args.mode,
                                  "split_scheme": "stable_episode_v1"},
                 "can_resume_ppo": False, "record": record}
        if target_mode != "raw":
            infos["fit_contract"]["action_target"] = target_mode
        if weight_mode != "none":
            infos["fit_contract"]["sample_weight"] = {"mode": weight_mode, "gain": weight_gain}
        accounted_steps = (data["metadata"].get("teacher_training_samples", 0)
                           + data["metadata"].get("student_pretraining_samples", 0)
                           + data["metadata"].get("collection_samples_cumulative", data["metadata"]["samples"]))
        checkpoint = actor_checkpoint(student, steps=accounted_steps,
                                      elapsed=time.monotonic() - started, iteration=epoch, infos=infos)
        checkpoint["distill_optimizer_state_dict"] = optimizer.state_dict()
        checkpoint["distill_generator_state"] = generator.get_state()
        atomic_save(checkpoint, out / "last.pt")
        if improved:
            atomic_save(checkpoint, out / "best.pt")
        with (out / "fit.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    if args.epochs <= first_epoch:
        raise ValueError("--epochs is a total epoch target and must exceed the resumed epoch")
    return out / "best.pt"


def rma(args):
    """DAgger-style on-policy distillation, optionally with a frozen RMA head.

    Each round has a fresh dataset and optimizer. The preceding adapter is
    the next round's warm start. Only training-range simulation is used.
    """
    out = Path(args.output)
    current = args.student
    contract = {"teacher_sha256": sha256(resolve_checkpoint(args.teacher)),
                "implementation_scheme": "episode_disjoint_aggregate_v1",
                "teacher_config_sha256": sha256(args.teacher_config),
                "student_config_sha256": sha256(args.student_config),
                **{key: getattr(args, key) for key in ("command", "rounds", "steps", "num_envs", "seed", "epochs", "batch_size", "learning_rate", "action_weight")}}
    contract["initial_student_sha256"] = sha256(resolve_checkpoint(args.student)) if args.student else None
    if getattr(args, 'action_delay_probability', 0.):
        contract['action_delay_probability'] = args.action_delay_probability
    if getattr(args, "action_target", "raw") != "raw":
        contract["action_target"] = args.action_target
    if getattr(args, "sample_weight", "none") != "none":
        contract["sample_weight"] = {"mode": args.sample_weight, "gain": float(args.sample_weight_gain)}
    out.mkdir(parents=True, exist_ok=True)
    contract_path = out / "run_contract.json"
    if contract_path.exists():
        if not args.resume_run or json.loads(contract_path.read_text(encoding="utf-8")) != contract:
            raise ValueError("Online run already exists or arguments changed; use identical --resume-run")
    else:
        contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    for round_index in range(args.rounds):
        folder = out / f"round_{round_index:03d}"
        marker = folder / "round_complete.json"
        if marker.exists():
            if not args.resume_run:
                raise ValueError("Existing round output; use --resume-run or a new --output")
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved["contract"] != contract:
                raise ValueError("Online run arguments changed; choose a new output directory")
            current = folder / "best.pt"
            if sha256(current) != saved["checkpoint_sha256"]:
                raise ValueError("Completed round checkpoint has changed")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        collection = copy.copy(args)
        collection.student = str(current) if current else None
        collection.seed = args.seed + round_index
        collection.expert_probability = max(0.0, 1.0 - round_index / max(1, args.rounds - 1))
        collection.output = str(folder / "data.pt")
        dataset = Path(collection.output)
        if dataset.exists():
            if not args.resume_run:
                raise ValueError("Existing partial round; use --resume-run or a new --output")
            metadata = torch.load(dataset, map_location="cpu", weights_only=False)["metadata"]
            if metadata["teacher_sha256"] != contract["teacher_sha256"] or metadata["student_config_sha256"] != contract["student_config_sha256"]:
                raise ValueError("Partial round dataset provenance differs from requested run")
            if metadata.get('action_delay_probability', 0.) != getattr(args, 'action_delay_probability', 0.):
                raise ValueError('Partial round command-delay distribution changed')
        else:
            dataset = collect(collection)
        if args.command == "dagger":
            aggregate = folder / "aggregate.pt"
            if not (args.resume_run and aggregate.exists()):
                fresh = torch.load(dataset, map_location="cpu", weights_only=False)
                if round_index:
                    previous = torch.load(out / f"round_{round_index - 1:03d}" / "aggregate.pt",
                                          map_location="cpu", weights_only=False)
                    fresh = aggregate_collections(previous, fresh,
                        require_physics=getattr(args, 'sample_weight', 'none') != 'none')
                fresh["metadata"]["fresh_samples"] = fresh["metadata"]["samples"]
                fresh["metadata"]["samples"] = len(fresh["observations"])
                fresh["metadata"]["aggregation"] = "all rounds; episode IDs reindexed, fixed validation partition"
                atomic_save(fresh, aggregate)
            dataset = aggregate
        training = copy.copy(args)
        training.dataset, training.output = str(dataset), str(folder)
        training.mode, training.resume = ("bc" if args.command == "dagger" else "rma"), None
        # Preserve the previous adapter while keeping the teacher's base head.
        # fit's --initial is separate from a same-dataset optimizer resume.
        training.initial = str(current) if current else None
        last = folder / "last.pt"
        if args.resume_run and last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            if saved["iter"] + 1 >= args.epochs:
                current = folder / "best.pt"
            else:
                training.resume = str(last)
                current = fit(training)
        else:
            current = fit(training)
        marker.write_text(json.dumps({"contract": contract, "checkpoint_sha256": sha256(current)}, indent=2), encoding="utf-8")
    return current


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect", help="Collect expert trajectories / DAgger labels")
    fit_parser = sub.add_parser("fit", help="Fit BC or RMA and export an official-loadable actor")
    rma_parser = sub.add_parser("rma", help="Run teacher/student on-policy adaptation rounds")
    dagger_parser = sub.add_parser("dagger", help="Collect student-state expert labels and fit BC in rounds")
    for p in (collect_parser, fit_parser, rma_parser, dagger_parser):
        p.add_argument("--student-config", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        p.add_argument("--seed", type=int, default=1)
    for p in (collect_parser, rma_parser, dagger_parser):
        p.add_argument("--cell", required=True)
        p.add_argument("--teacher", required=True)
        p.add_argument("--teacher-config", required=True)
        p.add_argument("--student")
        p.add_argument("--steps", type=int, default=128)
        p.add_argument("--num-envs", type=int, default=32)
        p.add_argument('--action-delay-probability', type=float, default=0.,
                       help='Training-only random one-control-step command latency; default preserves the original rollout')
    for p in (fit_parser, rma_parser, dagger_parser):
        p.add_argument("--epochs", type=int, default=30)
        p.add_argument("--batch-size", type=int, default=1024)
        p.add_argument("--learning-rate", type=float, default=0.0003)
        p.add_argument("--action-weight", type=float, default=0.1)
        p.add_argument("--action-target", choices=["raw", "clipped"], default="raw",
                       help="Ablation: regress raw expert output or the HW2 clipped command")
        p.add_argument("--initial", help="Actor warm start from a previous dataset, no optimizer resume")
        p.add_argument("--sample-weight", choices=list(SAMPLE_WEIGHT_MODES), default="none",
                       help="Ablation: weight training-range samples by sampled physics (heavy = upper mass half)")
        p.add_argument("--sample-weight-gain", type=float, default=4.0,
                       help="Extra weight at the heavy edge of the training range (weight = 1 + gain there)")
    collect_parser.add_argument("--expert-probability", type=float, default=1.0)
    fit_parser.add_argument("--dataset", required=True)
    fit_parser.add_argument("--mode", choices=["bc", "rma"], default="bc")
    fit_parser.add_argument("--teacher")
    fit_parser.add_argument("--teacher-config")
    fit_parser.add_argument("--resume", help="Resume last.pt on the identical dataset/config")
    rma_parser.add_argument("--rounds", type=int, default=8)
    dagger_parser.add_argument("--rounds", type=int, default=8)
    rma_parser.add_argument("--resume-run", action="store_true", help="Continue the identical interrupted online run")
    dagger_parser.add_argument("--resume-run", action="store_true", help="Continue the identical interrupted online run")
    args = parser.parse_args(argv)
    for key in ("steps", "num_envs", "epochs", "batch_size", "rounds"):
        if hasattr(args, key) and getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if hasattr(args, "expert_probability") and not 0 <= args.expert_probability <= 1:
        parser.error("--expert-probability must be between zero and one")
    if hasattr(args, 'action_delay_probability') and not 0 <= args.action_delay_probability <= 1:
        parser.error('--action-delay-probability must be in [0,1]')
    if getattr(args, "sample_weight", "none") != "none" and (not math.isfinite(args.sample_weight_gain) or args.sample_weight_gain <= 0):
        parser.error("--sample-weight-gain must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    result = {"collect": collect, "fit": fit, "rma": rma, "dagger": rma}[args.command](args)
    print(f"Output: {result}", flush=True)


if __name__ == "__main__":
    main()
