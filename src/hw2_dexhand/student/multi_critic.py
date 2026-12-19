"""Training-only observations for the multi-object value function."""
import torch


def active_object_one_hot(env, event_name="reset_from_grasp_caches"):
    event = env.event_manager.get_term_cfg(event_name).func
    return torch.nn.functional.one_hot(event.active_ids.long(), num_classes=3).float()
