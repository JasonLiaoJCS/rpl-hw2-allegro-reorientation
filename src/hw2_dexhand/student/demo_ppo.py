"""Warm-start PPO with a decaying raw-action demonstration loss."""
import hashlib
import math
from pathlib import Path

from tensordict import TensorDict
import torch
from torch.nn import functional as F

from hw2_dexhand.student.warm_ppo import WarmStartPPO


def demonstration_weight(completed_updates, warmup_iterations, initial, decay):
    if completed_updates < warmup_iterations:
        return 0.0
    return initial * decay ** (completed_updates - warmup_iterations)


class _AddDemonstrationLoss(torch.autograd.Function):
    """Attach an auxiliary scalar loss while leaving the PPO mean intact."""

    @staticmethod
    def forward(ctx, ppo_mean, demo_loss, weight):
        ctx.weight = weight
        return ppo_mean

    @staticmethod
    def backward(ctx, mean_gradient):
        return mean_gradient, mean_gradient.new_full((), ctx.weight), None


def load_demonstrations(checkpoint_path, dataset_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    info = checkpoint["infos"]["fit_contract"]
    digest = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()
    if info["dataset_sha256"] != digest or info.get("action_target", "raw") != "raw":
        raise ValueError("Expected the exact dataset whose stored action targets fitted the warm-start actor")
    data = torch.load(dataset_path, map_location="cpu", weights_only=True)
    observations, actions = data["observations"].float(), data["actions"].float()
    if (observations.ndim != 2 or actions.shape != (len(observations), 16) or not len(observations)
            or not torch.isfinite(observations).all() or not torch.isfinite(actions).all()):
        raise ValueError("Expected nonempty finite demonstration observations and 16-dimensional actions")
    return observations, actions, digest


class DemonstrationPPO(WarmStartPPO):
    """Add raw-action MSE to each PPO minibatch before gradient clipping."""

    def __init__(self, *args, imitation_checkpoint=None, demonstration_dataset=None,
                 bc_initial=1.0, bc_decay=.99, bc_batch_size=256, bc_seed=0, **kwargs):
        if not imitation_checkpoint or not demonstration_dataset:
            raise ValueError("Demonstration PPO requires a checkpoint and its fitted dataset")
        if (not math.isfinite(bc_initial) or bc_initial <= 0 or not math.isfinite(bc_decay)
                or not 0 < bc_decay <= 1 or not isinstance(bc_batch_size, int) or bc_batch_size <= 0):
            raise ValueError("Invalid demonstration loss schedule or batch size")
        super().__init__(*args, imitation_checkpoint=imitation_checkpoint, **kwargs)
        if self.actor.is_recurrent or self.symmetry or list(self.actor.obs_groups) != ["policy"]:
            raise ValueError("Demonstration PPO requires a feedforward policy group without symmetry augmentation")
        observations, actions, digest = load_demonstrations(imitation_checkpoint, demonstration_dataset)
        if observations.shape[1] != self.actor.obs_dim:
            raise ValueError("Demonstration observations must match the warm-start actor input width")
        self.demo_observations = observations.to(self.device)
        self.demo_actions = actions.to(self.device)
        self.bc_initial = bc_initial
        self.bc_decay = bc_decay
        self.bc_batch_size = bc_batch_size
        self.bc_generator = torch.Generator(device="cpu").manual_seed(bc_seed)
        self.bc_contract = {"dataset_sha256": digest, "initial": bc_initial, "decay": bc_decay,
                            "batch_size": bc_batch_size, "seed": bc_seed}
        print(f"Demonstrations loaded: {len(actions)} stored action targets, sha256={digest}", flush=True)

    def update(self):
        weight = demonstration_weight(self.completed_updates, self.warmup_iterations,
                                      self.bc_initial, self.bc_decay)
        if not weight:
            result = super().update()
            return result | {"bc_weight": 0.0, "bc_loss": 0.0, "bc_batches": 0.0}
        losses = []

        def add_demo_loss(mlp, _inputs, ppo_mean):
            index = torch.randint(len(self.demo_actions), (self.bc_batch_size,),
                                  generator=self.bc_generator, device="cpu").to(self.device)
            observations = TensorDict({"policy": self.demo_observations[index]}, batch_size=[len(index)])
            latent = self.actor.get_latent(observations)
            # Direct forward bypasses the active hook on the demo minibatch.
            prediction = self.actor.distribution.deterministic_output(mlp.forward(latent))
            loss = F.mse_loss(prediction, self.demo_actions[index])
            losses.append(loss.detach())
            return _AddDemonstrationLoss.apply(ppo_mean, loss, weight)

        with self.actor.mlp.register_forward_hook(add_demo_loss):
            result = super().update()
        if len(losses) != self.num_learning_epochs * self.num_mini_batches:
            raise RuntimeError("Expected one demonstration loss per PPO minibatch")
        return result | {"bc_weight": weight, "bc_loss": torch.stack(losses).mean().item(),
                         "bc_batches": float(len(losses))}

    def save(self):
        payload = super().save()
        payload["hw2_demonstrations"] = {"contract": self.bc_contract, "rng": self.bc_generator.get_state()}
        return payload

    def load(self, loaded_dict, load_cfg, strict):
        restore_iteration = load_cfg is None or load_cfg.get("iteration", False)
        if restore_iteration:
            state = loaded_dict.get("hw2_demonstrations")
            if state is None or state["contract"] != self.bc_contract:
                raise ValueError("Expected a checkpoint with the same demonstration loss contract")
        loaded_iteration = super().load(loaded_dict, load_cfg, strict)
        if restore_iteration:
            self.bc_generator.set_state(state["rng"].cpu())
        return loaded_iteration
