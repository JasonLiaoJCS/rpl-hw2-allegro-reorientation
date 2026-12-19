"""Train a cell on GPU physics (mjwarp) instead of CPU MuJoCo. Training only.

The original workbench measured a CPU-physics bottleneck on its host. This is not a portable
throughput guarantee. MuJoCo Warp runs the same MJCF on the GPU, but it has
no noslip solver, and the packaged hand model sets noslip_iterations=5. So this script:

1. copies assets to $HW2_GPU_ASSET_CACHE/<hash> (default ~/.cache/rpl_hw2/mjwarp_assets/) and removes the two noslip
   attributes from that copy only;
2. redirects the ${hw2_assets:...} resolver to the copy for this process;
3. registers the mjwarp backend for the HW2 task names for this process;
4. calls the official `hw2 train` with training.sim_backend=mjwarp.

Nothing official changes: the repo's assets, the task registration and the evaluator are as
shipped, and a policy trained here is graded on CPU MuJoCo with noslip. The two simulators differ,
so every policy trained here must be checked with `hw2 eval` (and fine-tuned on CPU physics with
the normal `train` if the score drops). The checkpoint is a standard rsl_rl checkpoint.

Portable entry: python -m hw2_dexhand.student.gpu_training.train_mjwarp train <cell> ...
The historical workbench script remains unchanged; see commands.md for exact original commands.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

import hw2_dexhand

from .setup_assets import build_copy, manifest
from .train_checked import normalize_options


def training_assets() -> Path:
    source = Path(hw2_dexhand.ASSETS_ROOT)
    import hashlib
    import json
    signature = hashlib.sha256(json.dumps(manifest(source), sort_keys=True).encode()).hexdigest()[:16]
    cache = Path(os.environ.get('HW2_GPU_ASSET_CACHE', str(Path.home()/'.cache/rpl_hw2/mjwarp_assets')))
    return build_copy(source, cache/signature)


def normalize_train_args(args: list[str]) -> list[str]:
    """Keep CLI options before positional Hydra overrides, as the workbench does."""
    if not args or args[0] != 'train':
        raise SystemExit('Expected: python -m hw2_dexhand.student.gpu_training.train_mjwarp train <cell> ...')
    args = [arg for arg in args if not arg.startswith('training.sim_backend=')]
    return [*normalize_options(args),'training.sim_backend=mjwarp']


def main() -> int:
    args = normalize_train_args(sys.argv[1:])
    assets = training_assets()

    def asset_path(relative: str) -> str:
        path = assets / relative
        if not path.exists():
            raise FileNotFoundError(f"mjwarp training asset not found: {path}")
        return str(path)

    OmegaConf.register_new_resolver(hw2_dexhand.ASSET_RESOLVER_NAME, asset_path, replace=True)

    from unilab.base import registry
    from unilab.envs import make_manager_based_rl_env

    import hw2_dexhand.tasks.allegro_inhand as tasks
    from .train_checked import checked_main as hw2_main

    for name in tasks.TASK_NAMES:
        registry.register_env(name, make_manager_based_rl_env, sim_backend="mjwarp")
    print(f"[train-gpu] mjwarp physics, assets {assets}", flush=True)
    return hw2_main(args)


if __name__ == "__main__":
    sys.exit(main())
