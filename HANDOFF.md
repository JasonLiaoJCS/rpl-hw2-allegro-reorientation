# Handoff: RPL 2026 HW2 (Allegro in-hand reorientation)

> **中文摘要（給人看）**：這個 repo 是我（B11501015）RPL 2026 HW2 的完整交件內容副本：所有程式、訓練設定、最終與對照模型權重、評估原始紀錄、圖表、英文報告和 AI 使用紀錄。官方 CPU 評分程式在全新 clone 上跑出 15/15。要接手的話，先讀這份檔案，再讀 `report.md`。作業說明在 `README.md`（課程原版）；原始投影片、中文版報告和中文 AI 紀錄另外用 Email 附件寄出。
>
> **For an AI assistant taking over:** read this file first. It tells you what the project is, where everything lives, how to rebuild the environment, how to re-grade and retrain, and which files explain each decision.

## 1. What this repository is

- **Course:** Robot Perception and Learning (RPL), Fall 2026, Homework 2.
- **Task:** a simulated Allegro hand holds an object palm-up and rotates it to goal orientations. It runs on UniLab v1.5.2 (Motphys) with MuJoCo. The homework is a UniLab *task package* (`src/hw2_dexhand`) that plugs into an unmodified UniLab checkout.
- **This snapshot:** an exact copy of the submitted course repository at commit `41bef72` (submitted 2026-11-22), without git history. Nothing was changed except this `HANDOFF.md` and one pointer line at the top of `README.md`.
- **The assignment itself:** `README.md` is the course's original assignment README (rules, graded cells, tiers, grading weights). The original slides (`RPL2026_hw2.pdf`) are sent separately by email.

## 2. Final results (official CPU evaluator, `hw2 grade`, seed 0)

| Problem | Graded cell | Checkpoint | Goals / episode | Tier-3 threshold | Tier |
|---|---|---|---:|---:|---:|
| P1 | `so3_absolute/ball` | `models/p1_ball_v3.pt` | 15.47 | 5.0 | 3 |
| P1 | `so3_absolute/cube` | `models/p1_cube_v2.pt` | 6.17 | 1.5 | 3 |
| P1 | `so3_absolute/cylinder` | `models/p1_cylinder_v3.pt` | 6.63 | 1.5 | 3 |
| P2 | `multi/yaw_absolute` (worst object) | `models/p2_v5.pt` | 14.48 | 2.0 | 3 |
| P3 | `adapt/yaw_absolute/ball` | `models/p3_asym_v3.pt` | 17.44 | 8.0 | 3 |

Total 15/15. Evidence: `evaluations/final_submission/` (full grader JSON, model and config SHA-256 hashes, fresh-clone checkout record). The imitation-learning ball student `models/il_ball_v2_dagger_raw_s1.pt` scores 13.94 in the same evaluator.

## 3. Reading order

1. `HANDOFF.md`: this file.
2. `README.md`: the assignment specification (what is graded, the rules for each problem).
3. `report.md`: the full story. Every problem lists what was tried, why, the controlled comparisons, and the conclusion. Section map:
   - Summary and Section 1: results, setup, the GPU-training asset change and the TA conditions.
   - Section 2, P1: progress reward, two rounds of ablations, the final recipe (actor sees object velocity, larger network, drop and action-rate penalties, discount 0.995, 1500 iterations). The cylinder was then fine-tuned in the official CPU physics.
   - Section 3, P2: one policy for three objects. Scaled the packaged recipe, used an object-aware critic, weighted PPO updates by object, and set the discount to 0.995. Includes a same-budget baseline and per-object failure analysis.
   - Section 4, P3: started with RMA (teacher–student). The submitted model is asymmetric PPO: the actor reads a short action/observation history, and the critic reads the physics during training only. Includes probes of what the policy infers.
   - Section 5: failure modes with clips.
   - Section 6, imitation learning: Part A learns from simulated PPO experts (BC, DAgger, PPO fine-tuning, three-expert distillation, BCO). Part B learns from video of my own hand (multi-camera CV, then retargeting to the Allegro hand, then human start states (H1) and a GAIL-style style reward (H2)).
   - Section 7: an extension with full-SO(3) goals for P2/P3 (not graded).
   - Section 8: videos.
4. `AI_history.md`: how the work was run day by day (decisions, questions, checks).
5. `submission.yaml`: the five graded checkpoints and their config overlays.
6. `models/README.md`: every checkpoint and which report section uses it.
7. `evaluations/README.md`: index of all raw evaluation records and figure source data. Some records are in Traditional Chinese.
8. `src/hw2_dexhand/student/gpu_training/commands.md`: the exact training commands that produced the submitted models.

## 4. Repository map

| Path | Content |
|---|---|
| `src/hw2_dexhand/` | the task package: tasks, configs, evaluator, CLI (`hw2`). Course-provided except `student/`. |
| `src/hw2_dexhand/student/` | **my code**: rewards (`rewards.py`), models (`models.py`), object-balanced PPO (`object_balanced_ppo.py`), object-aware critic (`multi_critic.py`), P3 diagnostics and stress evaluation, and imitation learning (`distill.py`, `multi_dagger.py`, `bco.py`, `demo_ppo.py`, `warm_ppo.py`, `video_demonstrations.py`, `state_demonstrations.py`, `motion_prior_ppo.py`). Also the interactive arrow-key demo (`interactive.py`). |
| `src/hw2_dexhand/student/gpu_training/` | MuJoCo Warp GPU training tool, the training asset copy (with `noslip` removed), `noslip.patch`, the asset manifest, and the training commands |
| `configs/` | training configs. `configs/selected/` holds the overlays for each saved model, `configs/research/` the ablation configs. |
| `models/` | 32 checkpoints: the 5 submitted ones plus every model the report compares against |
| `evaluations/` | raw official-evaluator outputs, statistics and figure source data |
| `figures/` | report figures, GIFs and the human-video pipeline figures and videos |
| `scripts/` | analysis and figure scripts. `scripts/hvil_cv/` is the human-video CV pipeline (calibration, sync, ball and hand tracking, 3-D reconstruction, retargeting); see its README. |
| `tests/` | the test suite (`scripts/run_tests.py`) |

## 5. Rebuild the environment and re-grade

Linux or WSL 2. Keep UniLab and this repo as sibling folders.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone --branch v1.5.2 https://github.com/Motphys/UniLab.git
cd UniLab && make sync && cd ..
# The UniLab commit used for grading: a48e54ee40210d7f3ae480bd1bb2b6525efaa679
git clone <this repository URL> HW2
cd HW2 && make install
alias hw2='env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync hw2'
hw2 grade submission.yaml --device cpu --out-dir reports   # about 80 s on a 28-core CPU
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync python scripts/run_tests.py
```

`report.md` Section 1 clones the original course repository, which is private. Use this repository's URL instead. Do not edit anything under `UniLab/`.

To evaluate a single checkpoint, use its matching overlay:

```bash
hw2 eval so3_absolute/ball models/p1_ball_v3.pt --config configs/selected/p1_ball_v3.yaml \
  --device cpu --seed 0 --out reports/p1_ball_seed0.json
```

## 6. Retraining

- The exact commands are in `src/hw2_dexhand/student/gpu_training/commands.md`.
- GPU training used MuJoCo Warp on one RTX 4090 with torch 2.14.0+cu130, mujoco 3.11.0, mujoco-warp 3.11.0 and warp-lang 1.16.0. Install the GPU extra with `uv sync --extra mujoco --extra mjwarp` inside UniLab, then run `make install` again.
- GPU runs are not bit-reproducible, so a retrained model will differ from the shipped weights. The shipped weights in `models/` are the ones that were graded.
- Sample budget = envs × steps per env × iterations. For example, the final P1 recipe uses 4096 × 24 × 1500 = 147,456,000 samples. Each config in `configs/` sets its own values.
- The cylinder's last stage was fine-tuned on CPU in the official physics (1200 iterations, 256 envs). See commands.md.

## 7. Rules that shaped the design (keep them if you continue)

- Grading always uses the official CPU evaluator with the original assets. Training on the GPU needed `noslip` removed from a training-only copy of the assets. The TA approved this under conditions, all listed in report Section 1.
- **P2:** the actor must not read object identity or object orientation. The critic may use training-only information.
- **P3:** the actor must not read the sampled physics values, and training must not use the held-out (grading) ranges. The critic may read the physics during training. Custom extreme scenarios were used only to evaluate finished candidates and choose between them (TA-approved).
- Never modify UniLab.

## 8. What is not included

- UniLab itself (clone it as above).
- Intermediate training runs and checkpoints (`runs/`, about 87 GB, deleted after the project). Every result in the report has its raw evaluation record in `evaluations/`.
- The 165 raw phone videos of the human demonstrations (about 10 GB, shared footage). The processed outputs, numeric data and figures from the CV pipeline are included under `evaluations/report_sources_20261115/` and `figures/hvil/`. Re-running the CV pipeline from raw video is therefore not possible with this repository alone.
- Local machine paths inside old logs and JSON files are the original paths at the time of each run.

## 9. Good starting points for further work

- The full-SO(3) versions of P2 and P3 (report Section 7) have the most headroom.
- Report Section 6.7 lists the limits of learning from human video: no actions, the human and robot hands have different geometry, and kinematic retargeting can let the hand and ball overlap. Physics-aware retargeting is the natural next step.
- P3's weakest condition is a light, slippery ball with weak motors (Section 4.7).
