# Checkpoints

The five submitted checkpoints are listed in [`submission.yaml`](../submission.yaml); each is graded with the overlay of the same name in [`configs/selected/`](../configs/selected/). The other checkpoints are the models the report compares against; each can be re-evaluated with `hw2 eval`. Results without a checkpoint here are documented by their raw episode records in `evaluations/`.

| File | Role | Report |
|---|---|---|
| **`p1_ball_v3.pt`** | **submitted**, `so3_absolute/ball` (final P1 recipe, training seed 2) | Sections 2.5–2.6 |
| **`p1_cube_v2.pt`** | **submitted**, `so3_absolute/cube` (final P1 recipe) | Section 2.6 |
| **`p1_cylinder_v3.pt`** | **submitted**, `so3_absolute/cylinder` (final recipe, then fine-tuned in the official CPU physics) | Section 2.6 |
| **`p2_v5.pt`** | **submitted**, `multi/yaw_absolute` (object-weighted PPO, object-aware critic, discount 0.995) | Section 3.8 |
| **`p3_asym_v3.pt`** | **submitted**, `adapt/yaw_absolute/ball` (asymmetric PPO) | Sections 4.4–4.8 |
| `p1_ball_v1.pt` | first ball model, packaged reward on CPU physics | Section 2.6 |
| `p1_ball_v2.pt` | final P1 recipe, training seed 1; the fixed expert for imitation learning | Sections 2.6, 6 |
| `p1_cube_v1.pt` | cube with Stage 1 recipe C | Section 2.6 |
| `p1_cylinder_v1.pt`, `p1_cylinder_v2.pt` | cylinder after Round 2 (400 iterations) and after 1500 iterations, parent of v3 | Sections 2.4, 2.6 |
| `p1_cylinder_v4.pt` | further fine-tuned cylinder, rejected on the supplementary seeds | Section 2.6 |
| `yaw_ball_gpu_C_v1.pt` | yaw-ball policy trained on the GPU simulator, checked in the official CPU evaluator | Section 1 |
| `p2_v1.pt` to `p2_v4.pt` | earlier P2 models (v2 is an intermediate Section 3.3 checkpoint; the step table lists v3 for that stage) | Sections 3.2–3.8 |
| `p2_baseline1024_seed1.pt`, `p2_baseline1024_seed2.pt` | packaged P2 recipe at the same simulator and sample budget (the TA's baseline condition) | Section 3.5 |
| `p3_rma_v1.pt`, `p3_rma_v2.pt` | RMA students | Sections 4.1–4.3, 4.6 |
| `il_ball_bc_raw_65536.pt`, `il_ball_bc_clipped_65536.pt`, `il_ball_dagger_65536.pt`, `il_ball_dagger_clipped_65536.pt`, `il_ball_dagger_clipped_s2_65536.pt` | imitation-learning pilot students on the ball (65,536 new samples each) | Section 6.2 |
| `il_ball_v2_dagger_raw_s1.pt` | DAgger student on the ball (raw labels, 65k new samples, training seed 1), shown in the IL demo | Sections 6.3, 6.8 |
| `il_multi_so3_raw4x_s1.pt`, `il_multi_so3_raw4x_s2.pt`, `il_multi_so3_raw8x_s1.pt`, `il_multi_so3_raw8x_s2.pt` | three-expert multi-object students (4× and 8× data; the 8× setting had three training seeds, two of which are included) | Sections 6.5, 6.8 |
| `p2_so3_seed1.pt`, `p3_so3_rma_seed1.pt` | full-SO(3) extension models, not graded | Section 7 |

Four of the five submitted checkpoints were saved from the GPU; to load one by hand on a CPU-only machine use `torch.load(path, map_location="cpu")`. The evaluator handles this itself.
