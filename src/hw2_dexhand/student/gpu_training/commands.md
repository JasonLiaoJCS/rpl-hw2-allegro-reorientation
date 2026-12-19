# Reproducing the GPU training

Training used MuJoCo Warp (mjwarp) on an NVIDIA GeForce RTX 4090 (24 GiB). Grading always uses the official CPU MuJoCo with the original assets and `noslip`. This folder is an optional training tool; neither the actors nor the CPU evaluator import it.

## Environment and entry point

Place UniLab v1.5.2 next to this repository, as described in [report.md](../../../../report.md). In UniLab, run `env -u VIRTUAL_ENV uv sync --extra mujoco --extra mjwarp`, then run `make install` again in this repository. This installs the optional GPU dependencies from the v1.5.2 lock file without upgrading UniLab. The official CPU grade does not need the mjwarp extra.

Versions we ran: torch=2.14.0+cu130, mujoco=3.11.0, mujoco-warp=3.11.0, warp-lang=1.16.0, unilab=1.5.2.

Run the commands below from the repository root, using the UniLab environment explicitly:

```bash
alias hw2py='env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync python'
# Can point to the Linux virtual disk that holds large environments; never inside the official assets.
export HW2_GPU_ASSET_CACHE="$HOME/.cache/rpl_hw2/mjwarp_assets"
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train so3_absolute/ball --help
```

`assets/` holds the 35 files used for training. `setup_assets.py` can rebuild this copy from the official assets: it removes only `noslip_iterations` and `noslip_tolerance` and converts that XML's line endings to LF. Git may check files out with different line endings on Windows and Linux, so when the tool checks an existing copy it treats CRLF and LF as equal for the XML and for seven files confirmed to be text (ball meshes, materials and the URDF). Any other difference makes the tool refuse the existing copy. Grasp caches are read by the original resolver. `noslip.patch` shows the change with LF line endings, and `asset_manifest.json` records the SHA-256 of the original snapshot.

## Commands we actually ran

### Reproduce the five submitted policies

Run from the repository root in a Linux Bash shell after the setup above. Each
command writes to a new directory. The frozen checkpoints and the overlays
used by the CPU grader are listed in [submission.yaml](../../../../submission.yaml).
These commands reproduce the training recipes. GPU training can yield different
weights across runs. The submitted weights are already in `models/`.

```bash
# P1 ball v3 (seed 2), model_1499.pt
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train so3_absolute/ball \
  --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 \
  algo.seed=2 training.device=cuda training.log_dir=runs/reproduction/p1_ball_v3

# P1 cube v2, model_1499.pt
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train so3_absolute/cube \
  --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 \
  training.device=cuda training.log_dir=runs/reproduction/p1_cube_v2

# P1 cylinder v2 parent, model_1499.pt
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train so3_absolute/cylinder \
  --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 \
  training.device=cuda training.log_dir=runs/reproduction/p1_cylinder_parent

# P1 cylinder v3, model_2698.pt (official CPU physics)
# The shipped v2 parent reproduces the input to the original fine-tuning run.
hw2py -m hw2_dexhand.student.gpu_training.train_checked train so3_absolute/cylinder \
  --config configs/selected/p1_cylinder_v2.yaml algo.resume=true \
  algo.load_run=models/p1_cylinder_v2.pt algo.num_envs=256 algo.max_iterations=1200 \
  algo.save_interval=100 algo.algorithm.learning_rate=0.0001 algo.algorithm.entropy_coef=0.0 \
  training.device=cpu training.log_dir=runs/reproduction/p1_cylinder_v3

# P2 v5 (seed 1), model_3000.pt
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train multi/yaw_absolute \
  --config configs/research/p2_v4_object_balanced.yaml algo.seed=1 training.device=cuda \
  algo.algorithm.gamma=0.995 training.log_dir=runs/reproduction/p2_v5

# P3 asymmetric v3 (seed 1), model_999.pt
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train adapt/yaw_absolute/ball \
  --config configs/research/p3_v3_asymmetric.yaml env.sim_dt=0.0025 algo.seed=1 \
  training.device=cuda training.log_dir=runs/reproduction/p3_asym_v3
```

To reproduce the full cylinder ancestry, replace the shipped v2 checkpoint in
the CPU command with `runs/reproduction/p1_cylinder_parent/model_1499.pt`.
The CPU phase starts from the restored policy, optimiser and logged sample
counter. P3 samples only the packaged training ranges, and privileged physics
values go only to the critic. Evaluation uses the unmodified CPU path:

```bash
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync hw2 grade \
  submission.yaml --device cpu --out-dir reports
```

The sections below give the original arguments recorded by our local job runner, not commands reconstructed from the selected YAML files. The runner itself (`tools/wsl` on our machine) is not part of this repository and was not modified. The full job records, code snapshots, pinned configs and versions are in `training_commands.json`. Absolute paths there are evidence from the time of the run, not paths another machine should use. Use a new `log_dir` when re-running, so existing results are not overwritten.

| Model | Source run and checkpoint |
|---|---|
| P1 ball v3 | `p1g_ball_all_long_s2/model_1499.pt` |
| P1 cube v2 | `p1g_cube_all_long/model_1499.pt` |
| P1 cylinder v3 | Started from the GPU-trained cylinder v2 and continued with official CPU physics to `p1c_cyl_v2_cpuft/model_2698.pt`. |
| P2 v5 | `p2g_v4_balanced_gamma995_s1/model_3000.pt`, saved as `models/p2_v5.pt`. |
| P2 v4 (comparison) | `p2g_v4_balanced_s1/model_3000.pt`, saved as `models/p2_v4.pt`. |
| P2 v3 (comparison) | Resumed from `p2g_base_2048_diag/model_2300.pt` in `p2g_base_2048_r1` through iteration 2999. |
| P3 v3 | `p3g_v3_asym305_s1/model_999.pt`, saved as `models/p3_asym_v3.pt`. |
| P3 v2 (comparison) | Teacher: `p3g_teacher_research/model_999.pt`. Student after the in-range gate: `p3g_rma_research/adaptation/round_007/best.pt`. |

### p1g_ball_all_long

```powershell
tools\hw2.ps1 train-gpu so3_absolute/ball --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 training.log_dir=runs/research/p1g_ball_all_long
```

### p1g_ball_all_long_s2

Ball v3 uses the same PPO settings and GPU assets as v2. Only the seed (2) and the output directory changed: 4,096 environments collect 24 steps each for 1,500 iterations, 147,456,000 samples in total.

```powershell
tools\hw2.ps1 train-gpu so3_absolute/ball --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 training.log_dir=runs/research/p1g_ball_all_long_s2 algo.seed=2
```

The same arguments from the repository root on Linux:

```bash
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train so3_absolute/ball --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 training.log_dir=runs/reproduction/p1g_ball_all_long_s2 algo.seed=2
```

### p1g_cube_all_long

```powershell
tools\hw2.ps1 train-gpu so3_absolute/cube --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 training.log_dir=runs/research/p1g_cube_all_long
```

### p2g_v4_balanced_s1

The original training command of P2 v4: object-weighted PPO trained from scratch for 3,001 iterations, keeping `model_3000.pt`. The second training seed uses the same config with `algo.seed=2` and another output path. P2 v5 adds `algo.algorithm.gamma=0.995` (see the commands above).

```powershell
tools\hw2.ps1 train-gpu multi/yaw_absolute --config configs/research/p2_v4_object_balanced.yaml algo.seed=1 training.log_dir=runs/research/p2g_v4_balanced_s1
```

### p2g_base_2048_diag (P2 v3 comparison)

```powershell
tools\hw2.ps1 train-gpu multi/yaw_absolute --config configs/p2_base_2048_diagnostic.yaml training.log_dir=runs/research/p2g_base_2048_diag
```

### p2g_base_2048_r1

```powershell
tools\hw2.ps1 train-gpu multi/yaw_absolute --config configs/p2_base_2048_diagnostic.yaml algo.resume=true algo.load_run=runs/research/p2g_base_2048_diag/model_2300.pt algo.max_iterations=700 training.log_dir=runs/research/p2g_base_2048_diag_p2g_base_2048_r1
```

### P3 asymmetric PPO v3

Two seeds trained from scratch with the same arguments and new output paths. Each seed uses 4,096 environments × 24 steps × 1,000 iterations, 98,304,000 samples. Both use only the official training physics ranges. The actor reads only the `actor` observation group; sampled physics values go only to the critic used in training.

```bash
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train adapt/yaw_absolute/ball \
  --config configs/research/p3_v3_asymmetric.yaml env.sim_dt=0.0025 algo.seed=1 training.device=cuda \
  training.log_dir=runs/reproduction/p3g_v3_asym305_s1
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train adapt/yaw_absolute/ball \
  --config configs/research/p3_v3_asymmetric.yaml env.sim_dt=0.0025 algo.seed=2 training.device=cuda \
  training.log_dir=runs/reproduction/p3g_v3_asym305_s2
```

The submitted weights are seed 1's `model_999.pt`, SHA-256 `7a6975e4bf5af20786fd02bc057f13d47025925f446624d506c50fe258c767ed`. `configs/selected/p3_asym_v3.yaml` is byte-identical to the research config above, SHA-256 `8b92de46a7630a6287cad6d8d66d862f1eef57bf04db8b91b3fb64353e52b11e`. The official evaluation uses the frozen weights and configs listed in `submission.yaml`.

### p3g_teacher_research

```powershell
tools\hw2.ps1 train-gpu adapt/yaw_absolute/ball --config configs/p3_teacher.yaml env.sim_dt=0.0025 algo.num_envs=4096 training.log_dir=runs/research/p3g_teacher_research
```

### p3g_rma_research

```powershell
tools\hw2.ps1 module scripts.p3_rma_pipeline --teacher runs/research/p3g_teacher_research --output runs/research/p3g_rma_research
```

## Switching to this repository's entry points

Replace `tools\hw2.ps1 train-gpu` in the recorded commands with `hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train`, and `tools\hw2.ps1 train` with `hw2py -m hw2_dexhand.student.gpu_training.train_checked train`. Keep the cell, config and overrides as recorded. For the P2 resume, point the original absolute path to your re-run P2 base directory and to `configs/p2_base_2048_diagnostic.yaml` in this repository; both configs have the SHA-256 recorded in the original job.

The P3 RMA v2 comparison collects student data in CPU physics and fits the network on the GPU. Re-run it with `hw2py -m scripts.p3_rma_pipeline --teacher runs/research/p3g_teacher_research --output runs/reproduce_p3_rma`. The default is 8 rounds × 32 environments × 576 steps = 147,456 samples; the 98,304,000 samples of teacher pre-training must be counted as well. If the gate fails, no student data is collected. Only the official training ranges are used, and stress results must not be used to adjust the loss, schedule or training.

P2 v3 ends at 147,505,152 samples, 49,152 more than the nominal 3,000 iterations because the resume repeated one batch. The two 1,024-environment PPO baselines are finished; each runs 6,002 iterations × 24 steps with `configs/research/p2_baseline_samebudget.yaml`, last checkpoint `model_6001.pt`.

Seed 1 of the 1,024-environment baseline reaches 147,505,152 samples at `model_6001`, the same sample budget as P2 v3, v4 and v5. Its weights are kept in `models/p2_baseline1024_seed1.pt` for the report's comparison and re-evaluation. To re-run the baseline with a new output path:

```bash
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train multi/yaw_absolute \
  --config configs/research/p2_baseline_samebudget.yaml \
  training.device=cuda training.log_dir=runs/reproduce_p2_baseline_seed1
```

These portable entry points pass the asset SHA, config, CLI and unit-test checks; we do not claim that every long training run was repeated through them. The final grade must still be produced from a clean clone with `hw2 grade` in a separate CPU-only environment without the GPU simulator.

## Cylinder v4: GPU v2 → CPU v3 → CPU v4

**Status: v4 passed the CPU acceptance check, but its small gain on the main evaluation set did not repeat on the pre-chosen second set, so it was not adopted; the submission keeps v3.** The v4 model, config, commands and evaluations are kept for reproduction. `submission.yaml` decides which version is submitted.

In this chain, v2 is trained in GPU physics and then continued twice in the official CPU physics. The original v3 and its config are kept; v4 is saved separately as `models/p1_cylinder_v4.pt` and `configs/selected/p1_cylinder_v4.yaml`. v4 is not an independent training seed.

| Stage | Simulator and rollout | New samples in this stage | Cumulative samples | Last checkpoint |
|---|---|---:|---:|---|
| v2 | mjwarp, 4096×24×1500 | 147456000 | 147456000 | model_1499.pt |
| v3 | CPU, 256×24×1200, entropy 0, lr 1e-4 | 7372800 | 154828800 | model_2698.pt |
| v4 | CPU, 256×24×1200, entropy 0.005, lr 1e-4 | 7372800 | 162201600 | model_3897.pt |

### p1g_cyl_all_long_b

```powershell
tools\hw2.ps1 train-gpu so3_absolute/cylinder --config configs/research/t1_all.yaml env.sim_dt=0.0025 algo.max_iterations=1500 training.log_dir=runs/research/p1g_cyl_all_long_b
```

Evaluation of its final checkpoint:

```powershell
tools\hw2.ps1 eval so3_absolute/cylinder runs/research/p1g_cyl_all_long_b/model_1499.pt --config configs/research/t1_all.yaml --out ../records/research_plan/results/p1g_cyl_all_long.json
```

### p1c_cyl_v2_cpuft

```powershell
tools\hw2.ps1 train so3_absolute/cylinder --config configs/selected/p1_cylinder_v2.yaml algo.resume=true algo.load_run=models/p1_cylinder_v2.pt algo.num_envs=256 algo.max_iterations=1200 algo.save_interval=100 algo.algorithm.learning_rate=0.0001 algo.algorithm.entropy_coef=0.0 training.device=cpu training.log_dir=runs/research/p1c_cyl_v2_cpuft
```

### p1c_cyl_v3_cpuft2_ent005

```powershell
tools\hw2.ps1 train so3_absolute/cylinder --config configs/selected/p1_cylinder_v3.yaml algo.resume=true algo.load_run=models/p1_cylinder_v3.pt algo.num_envs=256 algo.max_iterations=1200 algo.save_interval=100 algo.algorithm.learning_rate=0.0001 algo.algorithm.entropy_coef=0.005 training.device=cpu training.log_dir=runs/research/p1c_cyl_v3_cpuft2_ent005
```

When re-running, finish each stage first and freeze its parent model and config from that stage's provenance. Do not read 1499, 2698 and 3897 as three iteration counts from zero: rsl_rl repeats the saved iteration index on resume, so use `tot_timesteps` in the checkpoint as the real cost. With this repository's portable entry points, use `hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train` for the GPU stage and `hw2py -m hw2_dexhand.student.gpu_training.train_checked train` for the two CPU stages, with the same cell, config and overrides, and choose a new `log_dir` so earlier runs are kept.

### Second training seed of the P2 baseline, and the SO(3) extension

These two runs were added only for the report. The yaw 1,024-environment baseline seed 2 uses 147,505,152 samples, like seed 1. The SO(3) run uses 2,048 environments from scratch for 3,000 iterations, 147,456,000 samples. Run from the repository root with new output directories:

```bash
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train multi/yaw_absolute --config configs/research/p2_baseline_samebudget.yaml algo.seed=2 training.log_dir=runs/reproduction/p2g_baseline_samebudget_s2
hw2py -m hw2_dexhand.student.gpu_training.train_mjwarp train multi/so3_absolute --config configs/selected/p2_v3.yaml env.sim_dt=0.0025 algo.max_iterations=3000 training.log_dir=runs/reproduction/p2g_so3_v3recipe
```
