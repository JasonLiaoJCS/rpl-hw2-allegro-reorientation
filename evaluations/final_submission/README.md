# Final submission check

These files are the output of a full `hw2 grade submission.yaml` run on a fresh clone of `main` at commit `f7770a98c28ec1d8e47e594f25d83f285c465491`, graded on 2026-11-15 in a new CPU-only environment: UniLab v1.5.2 (`a48e54ee40210d7f3ae480bd1bb2b6525efaa679`) installed from scratch, without the GPU simulator. Later commits change only the report, `AI_history.md`, figures, scripts outside the package, documentation and evaluation records; `submission.yaml`, the five submitted checkpoints, their overlays and the package code are unchanged (compare with `manifest_model_config_hashes.json`).

| Cell | Checkpoint | Goals per episode (seed 0) | Tier |
|---|---|---:|---:|
| `so3_absolute/ball` | `models/p1_ball_v3.pt` | 15.46875 | 3 |
| `so3_absolute/cube` | `models/p1_cube_v2.pt` | 6.171875 | 3 |
| `so3_absolute/cylinder` | `models/p1_cylinder_v3.pt` | 6.625 | 3 |
| `multi/yaw_absolute` (worst object) | `models/p2_v5.pt` | 14.484375 | 3 |
| `adapt/yaw_absolute/ball` | `models/p3_asym_v3.pt` | 17.4375 | 3 |

Total: 15 / 15 points.

| File | Content |
|---|---|
| [`grade_B11501015.json`](grade_B11501015.json) | the full grader report, all cells and episodes |
| [`il_ball_seed0.json`](il_ball_seed0.json) | official evaluation of the imitation-learning ball student (`models/il_ball_v2_dagger_raw_s1.pt`) in the same environment: 13.9375 goals |
| [`manifest_model_config_hashes.json`](manifest_model_config_hashes.json) | SHA-256 of every checkpoint and overlay that was graded |
| [`checkout.json`](checkout.json), [`acceptance.json`](acceptance.json) | commits of the two fresh clones, and confirmation that tracked files were unchanged after grading |

To reproduce, follow Section 1 of [`report.md`](../../report.md) or [`STUDENT_WORKFLOWS.md`](../../STUDENT_WORKFLOWS.md).
