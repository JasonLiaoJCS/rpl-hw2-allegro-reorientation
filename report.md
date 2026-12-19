# HW2: In-Hand Object Reorientation with the Allegro Hand

Student ID: B11501015

## Summary

The official CPU grader awarded **15/15** across the five graded cells. All five reached tier 3 on the grading seed and on every reserved seed I tested. Scores are mean goals per episode. The actor is the network that chooses actions; the critic estimates their expected return during training, and an asymmetric critic also sees information the actor cannot.

| Graded cell | Submitted model | Training method | Official score (seed 0) | Reserved evaluation seeds | Reserved-seed mean | Tier-3 threshold |
|---|---|---|---:|---|---:|---:|
| P1 `so3_absolute/ball` | `p1_ball_v3` | PPO with a progress reward and an asymmetric critic | 15.47 | 500–900 | 15.38 | 5.0 |
| P1 `so3_absolute/cube` | `p1_cube_v2` | same recipe as the ball | 6.17 | 500–900 | 6.38 | 1.5 |
| P1 `so3_absolute/cylinder` | `p1_cylinder_v3` | same recipe, then fine-tuned in the official CPU physics | 6.63 | 500–900 | 7.23 | 1.5 |
| P2 `multi/yaw_absolute` (worst object) | `p2_v5` | object-weighted PPO with an object-aware critic | 14.48 | 2500–2900 | 13.94 | 2.0 |
| P3 `adapt/yaw_absolute/ball` | `p3_asym_v3` | asymmetric PPO with a history-based actor and physics-aware critic | 17.44 | 500–900 | 15.82 | 8.0 |

I reproduced the seed-0 scores on independent CPU-only checkouts on 11-14 and 11-15 using `hw2 grade submission.yaml` with UniLab v1.5.2.

I evaluated P1 and P3 on reserved seeds after freezing the models. For each P2 revision, I chose a fresh set of seeds before comparing it with its predecessor (Section 3.8).

![Figure 1](figures/fig1_final_acceptance.png)

*Figure 1. Each dot is a reserved-seed score divided by the task's tier-3 threshold. Diamonds mark the means. Each seed covers 64 episodes per object.*

### How the experiments shaped the submission

1. **P1. Keeping the grasp during a turn.** The ball reached tier 3 with the packaged reward. Early cube and cylinder policies often held the object still or dropped it mid-turn. At the same budget, the combined changes to the reward, observations, networks and PPO update raised the cylinder's five-seed mean from 3.00 to 4.50 goals. The best separately tested variant reached 3.84 (Sections 2.3–2.5).
2. **P2. Improving the weakest object.** The packaged actor outscored the history encoder. I increased its training budget, then gave the critic object information and weighted PPO updates toward weaker objects. Increasing the discount factor improved three of four paired training runs. The mean gain was +1.66 goals, with a 95% interval spanning zero (Sections 3.3, 3.8).
3. **P3. Adapting to unfamiliar physics.** Giving the Rapid Motor Adaptation (RMA) teacher the true physics parameters gained only 0.88 goals on average (Section 4.3). I therefore gave those parameters only to the critic and trained the actor to use recent motion. It outscored RMA on average across public scenarios, with the largest gains on heavy and slippery balls. On custom extreme scenarios, the overall ranking depended on the evaluation seeds (Sections 4.5–4.6).
4. **Imitation from simulated experts.** I trained students on demonstrations from my object-specific P1 PPO policies. On the ball, a DAgger student used 0.18% as many new interactions as its expert and reached a similar score (difference +0.06 goals per episode, 95% interval −0.48 to +0.63). PPO from scratch averaged 0.02 goals on the student's budget (Section 6.3). On the full-orientation task, one student learned from all three experts and outscored both PPO runs on the weakest-object metric.
5. **Imitation from human video.** My classmates and I recorded a person turning a tennis ball from three views. The four of us shared the footage; the reconstruction of the hand and ball motion, the retargeting to the Allegro hand and the PPO experiments were done for my submission alone. The reconstructed grasps worked as starting states, but the changes in score were small relative to variation across training seeds. The logged bonus of both discriminator-based style rewards faded during training, and under the prespecified activity rule both variants stayed at two training seeds (Section 6.7).

## 1. Setup and reproduction

I used the unmodified UniLab v1.5.2 CPU evaluator to grade every submitted model. I obtained written approval from the teaching assistant (TA) to train with MuJoCo Warp using the asset change shown below.

To reproduce my grade, run the commands from the README.

```bash
git clone --branch v1.5.2 https://github.com/Motphys/UniLab.git
cd UniLab && make sync && cd ..
git clone https://github.com/RPL-Fall-2026/RPL-hw2-B11501015.git HW2
cd HW2 && make install
alias hw2='env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync hw2'
hw2 grade submission.yaml --out-dir reports
```

[`STUDENT_WORKFLOWS.md`](STUDENT_WORKFLOWS.md) gives the commands for grading the submission, evaluating an individual checkpoint and running the tests. [`models/README.md`](models/README.md) and [`evaluations/README.md`](evaluations/README.md) list the checkpoints and evaluation records, respectively. The full grading output is in [`evaluations/final_submission/`](evaluations/final_submission/).

The repository includes all three grasp caches, so grading can start immediately. Running `hw2 make-caches` regenerates missing files and skips existing ones. Use `--overwrite` to rebuild all three. The expected hashes appear in [the cache manifest](evaluations/reproducibility/cache_manifest.json).

The grader loads all checkpoints on a CPU-only machine. For the four saved on the GPU, use `torch.load(path, map_location="cpu")` when loading them directly. On a fresh checkout, `hw2 grade` took about 80 seconds on a 28-core desktop and used under 1 GB of memory. Varying the CPU thread count shifted P1 scores by up to about 0.3 goals. P2 and P3 scores were identical across the tested settings.

**Hardware.** I used one desktop with an Intel i7-14700F (28 logical cores), an NVIDIA RTX 4090 (24 GB) and 64 GB of RAM.

**Training simulator.** I used MuJoCo Warp on the RTX 4090 for most runs. Warp does not support `noslip`, so I removed `noslip_iterations` and `noslip_tolerance` from the training copy of the assets. I used the official assets for grading. The TA approved this setup in the course Discord on 2026-11-10.

| TA condition | How I met it |
|---|---|
| Limit edits to unsupported GPU settings and preserve the official assets, UniLab and the evaluator | The other 34 files have identical hashes after line-ending normalisation. |
| Name the simulator and the GPU, and show the diff | this section |
| Put the setup code, the asset copy and the training commands under `src/hw2_dexhand/student/` | [`student/gpu_training`](src/hw2_dexhand/student/gpu_training/commands.md) |
| Train the P2 baseline in the same simulator with the same sample budget | Section 3.5 |
| Load and run the actor on the CPU and run `hw2 grade` on a clean checkout | Clean CPU-only checkouts of `b21111f` and `f7770a9` reproduced the grade in the Summary. [final check](evaluations/final_submission/) |

The following patch is the full asset change. [patch file](src/hw2_dexhand/student/gpu_training/noslip.patch) · [the asset manifest](src/hw2_dexhand/student/gpu_training/asset_manifest.json)

```diff
--- official/robots/allegro_hand/allegro_right.xml
+++ training/robots/allegro_hand/allegro_right.xml
-  <option cone="elliptic" impratio="40" noslip_iterations="5" noslip_tolerance="1e-6"/>
+  <option cone="elliptic" impratio="40"/>
```

Before starting the longer GPU runs, I tested a Warp-trained yaw-ball policy after 29.5M samples. In the official CPU evaluator it averaged 23.50 goals per episode and dropped the ball in 14% of episodes. [evaluation](evaluations/research_20261110/s1g_ball_C_FINAL_iter299_cpu_eval.json)

**Physics step.** Without `noslip`, the cube's velocity became non-finite at iteration 140 with the packaged 0.005 s step. At 0.0025 s (`env.sim_dt=0.0025`), the run completed all 300 iterations at the same 20 Hz control rate. The grader restores official timing and flags the training-only `sim_dt` entry in `configs/selected/p2_v5.yaml`. I used the official CPU physics and time step for the final cylinder fine-tune. [evaluation](evaluations/research_20261110/s1g_cube_C_dt0025.json)

**Contact differences across simulators.** Ball v1 averaged 7.99 ± 0.17 goals in 1,024 GPU episodes and 9.88 in the official CPU evaluator. I therefore used GPU rollouts only for comparisons between checkpoints from the same training run. See §4b of the [benchmark notes](evaluations/report_sources_20261115/p1/env_benchmark_20261109.md).

**Evaluation protocol.** Unless specified otherwise, I report the mean over evaluation seeds 0, 100, 200, 300 and 400, with 64 episodes per seed (320 per model). For P2, I took the lowest object score within each seed before averaging, as the grader does. I also report the lowest seed score.

Spacing evaluation seeds by 100 prevents overlap between episodes. The evaluator divides 64 episodes into 4 rounds of 16 environments and assigns round *r* the seed `seed + r` ([`eval/rollout.py`](src/hw2_dexhand/eval/rollout.py), line 136). With seeds 0–4, 192 of the 320 episodes were exact repeats. I reran those evaluations with spaced seeds. [check](evaluations/research_20261110/robustness_overlap_corrected4/README.md)

**Model selection.** I set the following rules before evaluating candidates.

- **Replacement.** A new P1 model replaces the current one only if both its five-seed mean and its lowest seed are at least as high. From 2026-11-11 it must also pass the same test on five supplementary seeds (1000–1400), chosen before its results (Section 2.6 explains why).
- **Reserved seeds.** Seeds 500–900 were kept out of every P1 decision and run only after the P1 models were frozen (Figure 1).
- **Before submission.** I watched an official failure clip of each promoted model and re-ran `hw2 grade` on the new manifest.

## 2. Problem 1: single-object SO(3) reorientation

The ball learned to turn with the packaged reward. On the cube and cylinder, early policies often held the object still. Rewarding progress encouraged turning, but the hand then tended to lose its grasp. I used yaw tasks to study that trade-off, compared changes on the SO(3) cylinder at a fixed budget and tested whether the best recipe continued to improve with longer training. The cylinder benefited from a final fine-tune in the official CPU simulator.

The four questions in README §6.1 guided my comparisons.

| Question | Short answer | Sections |
|---|---|---|
| How did I compare hyperparameters? | I varied individual settings against a fixed control, matched sample budgets and set decision rules in advance. For the main comparisons I used multiple evaluation and training seeds. | 1, 2.3, 2.4, 2.6 |
| How did I choose network size and training length? | Round 2 tested a larger network directly. The curves were still rising at 400 iterations, so I extended the final runs to 1500. | 2.4, 2.5, 2.7 |
| How did I design the reward? | I retained the packaged terms, rewarded progress to discourage holding, and added drop and action-rate penalties to improve grasp stability. | 2.1, 2.2 and the P2 ablation in 3.4 |
| How did I use the hardware efficiently? | I moved the PPO update to CUDA and used GPU physics for long runs, with up to 4,096 environments. | 1, 2.8 |

### 2.1 Starting point: the object is held, then dropped

I trained every P1 policy with PPO through UniLab's packaged runner ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)). The first ball policy, v1, used the packaged reward and 36.9M samples from the official CPU simulator. It reached tier 3 with 9.88 goals on seed 0 and a five-seed mean of 9.89 (lowest 9.53). For the cube and cylinder, the README points out that holding the object still can earn reward. [evaluations](evaluations/research_20261110/)

**Why holding earns reward.** The orientation term pays `1/(error + 0.1)` every step, up to 10, even when the object stays still. Reaching a goal pays 250 once and triggers a new target. All reward terms are scaled by the 0.05 s control period. Holding a moderate error can therefore earn a steady return, while a drop during a turn ends the episode.

**How the failure changed during training.** I classified official yaw-cube episodes by their outcome (Figure 1b). At iteration 100 with the packaged reward, 27 of 64 episodes lasted the full 20 s without a drop or a goal. Their mean error was 1.30 rad against a 0.4 rad tolerance. With a progress reward and an asymmetric critic (recipe C), 25 of 64 episodes ended the same way. By iteration 299, across five training seeds, the packaged reward produced 29 such holds in 320 episodes. Adding progress reduced the count to 19, then adding the asymmetric critic reduced it to 10. Drops rose from 118 to 205 and then 226. On the SO(3) cylinder, the Round 2 control rarely held without a goal (3%) but dropped the object in 63% of episodes.

![Figure 1b](figures/p1/fig_p1_outcomes.png)

*Figure 1b. Yellow denotes episodes that lasted the full duration without a goal, red denotes drops, and blue denotes episodes with at least one goal and no drop. The top panel follows the Stage 1 yaw cube on evaluation seed 0 (one run at iteration 100 and five pooled training seeds at iteration 299). As the yellow segment shrinks, the red segment grows. The middle panel follows successive SO(3) cylinder models. On the reserved seeds in the bottom panel, only 4 ball, 7 cube and 1 cylinder episodes out of 320 per object ended with neither a drop nor a goal. [Counts](evaluations/report_sources_20261115/p1/episode_outcomes.md) · [Script](scripts/report_figures/p1_figures.py)*

### 2.2 Reward design

I kept every packaged term at its original weight. I rewarded reductions in orientation error to encourage turning, then added penalties for drops and abrupt changes in action to help the hand keep its grasp.

| Prior work | Relevant finding or method | Feature used here | Implementation difference |
|---|---|---|---|
| [OpenAI et al. (2018)](https://arxiv.org/abs/1808.00177) | reward per step of angle-error decrease, +5 at success, −20 per drop; critic with extra inputs | progress reward, drop penalty, privileged critic | progress added on top of the packaged reward, clipped, masked on goal switches |
| [Pinto et al. (2018)](https://arxiv.org/abs/1710.06542) | asymmetric actor–critic | a training-only critic group (history, object orientation and velocities) | |
| [DeXtreme (Handa et al., 2023)](https://arxiv.org/abs/2210.13702) | IsaacGymEnvs Allegro reward (`1/(abs(angle error)+0.1)`, success bonus 250, no drop penalty) plus a penalty on changes in joint targets | Penalise changes in action | I chose a separate weight because the two penalties act on different quantities. |
| HORA ([Qi et al., 2022](https://arxiv.org/abs/2210.04887)) | the packaged reward's four penalty types | all packaged terms at packaged weights | |
| AnyRotate ([Yang et al., 2024](https://arxiv.org/abs/2405.07391)); RotateIt ([Qi et al., 2023](https://arxiv.org/abs/2309.09979)) | rotation-speed reward settles into barely-turning grasps; penalties raised gradually to avoid hold-only policies | interpretation of the holding behaviour | no penalty schedules |
| DexPBT ([Petrenko et al., 2023](https://arxiv.org/abs/2305.12127)) | without population-based training, none of 8 single-seed runs reached the target | several training seeds per key comparison | no population-based training |

I considered a gravity curriculum ([Chen et al., 2021](https://arxiv.org/abs/2111.03043)) or gradually tightening the goal tolerance if the cube or cylinder stayed at zero goals. Both objects reached goals without a curriculum. The submitted P1 models use the following reward terms. [`rewards.py`](src/hw2_dexhand/student/rewards.py)

| Term | Source | Definition | Weight | Assignment goal (slide 8) |
|---|---|---|---:|---|
| `orientation` | packaged | 1 / (orientation error + ε), every step | +1 | move toward the goal |
| `success` | packaged | 1 while the error is within 0.4 rad; the goal is then resampled | +250 | reach the goal |
| `obj_linvel` | packaged | L1 norm of the object's linear velocity | −0.3 | stable grasp |
| `pose_diff` | packaged | drift of the hand joints from the reset grasp | −0.3 | stable grasp, no odd poses |
| `torque` | packaged | squared proxy PD torque | −0.1 | limited effort |
| `work` | packaged | squared proxy PD work | −2.0 | limited energy |
| `progress` | added here | error(t−1) − error(t), in rad, clipped to ±0.25 | +50 | move toward the goal; 0 for standing still |
| `drop` | added here | 1 when the episode ends early (object fell) | −100 | stable grasp |
| `action_rate` | added here | ‖a(t) − a(t−1)‖² | −0.02 | smooth finger targets |

**Reward scale and safeguards.** After scaling by the control period, reducing the error by about π rad earns roughly 50 × π × 0.05 ≈ 7.9 in progress reward. Reaching a goal earns 250 × 0.05 = 12.5, and a drop costs 5. I clip progress and mask goal switches so drawing a new target earns no progress reward. With this mask and no discount factor, the term falls outside the potential-based formulation of Ng et al. (1999) and can change the optimal policy. To check for reward hacking, the fifth goal on the assignment slide, I compared reward changes against official task scores (Section 3.4). P2 and P3 use the packaged reward.

### 2.3 Stage 1 (first round): a quick screen on the yaw tasks

I screened changes on yaw rotations before testing full-orientation goals. Each variant received about 29.5M CPU MuJoCo samples (4,096 environments × 24 steps × 300 iterations). I varied one setting at a time and used the official scores. The yaw cube has thresholds of 0.3 / 0.6 / 0.9 goals. I required the bootstrap 95% interval for the per-episode gain to lie above zero before adopting a change. I used the first training seed to choose a control for Round 2 and five training seeds to check whether a ranking held.

| Variant | yaw cube, training seeds 1 / 2 / 3 / 4 / 5 | Mean ± SD | Mean drop | Mean over 5 evaluation seeds |
|---|---|---:|---:|---:|
| A: packaged reward | 3.95 / 3.80 / 3.67 / 4.84 / 4.61 | 4.17 ± 0.52 | 37% | 3.81 |
| B: A + progress reward | 3.19 / 4.44 / 3.84 / 4.19 / 3.67 | 3.87 ± 0.48 | 64% | 3.65 |
| C: B + asymmetric critic | 3.42 / 3.78 / 3.47 / 4.89 / 5.05 | 4.12 ± 0.79 | 71% | 3.75 |
| D: C with γ = 0.995 (added later) | 5.31 / 6.19 / 4.70 / 6.12 / 7.11 | 5.89 ± 0.92 | 36% | 5.52 |

| Variant | yaw cylinder, training seeds 1 / 2 / 3 / 4 / 5 | Mean ± SD | Mean drop | Mean over 5 evaluation seeds |
|---|---|---:|---:|---:|
| A: packaged reward | 4.97 / 10.47 / 5.63 / 11.61 / 9.28 | 8.39 ± 2.95 | 38% | 8.24 |
| B: A + progress reward | 8.42 / 7.33 / 3.92 / 7.80 / 7.81 | 7.06 ± 1.79 | 36% | 7.18 |
| C: B + asymmetric critic | 6.55 / 5.48 / 6.69 / 8.52 / 5.34 | 6.52 ± 1.27 | 49% | 6.43 |
| D: C with γ = 0.995 (added later) | 12.05 / 13.27 / 9.58 / 10.19 / 10.91 | 11.20 ± 1.48 | 16% | 10.92 |

*Official CPU evaluation with 64 episodes per evaluation seed and run. The individual training-seed scores, mean ± standard deviation (SD) and mean drop rate use evaluation seed 0. The last column averages over evaluation seeds 0–400 within each run, then across runs. [A, B, C source data](evaluations/report_sources_20261114/README.md#p1_yaw_cylinder_stage1-section-23-yaw-cylinder-variants-a-b-c) · [Cube seed-0 files](evaluations/report_sources_20261115/p1/README.md)*

**Yaw cube.** On the first training seed, variants B and C dropped the cube in 62.5–70% of episodes, compared with 31% for A. This motivated the focus on grasp stability in Round 2. Before adding four more training seeds, I defined a clear lead in goals to mean that every run of one variant outscored every run of the other. To conclude that A dropped less often, I required it to have the lowest drop rate on every paired seed. A met the drop criterion both on evaluation seed 0 (A 17–53%, B 55–75%, C 62.5–73%) and on the five-seed means. The leading variant on goals varied by training seed, with the three means within 0.3 goals.

**Yaw cylinder.** On the first training seed, C led A by 1.6 goals, so I used C as the Round 2 control. The second seed reversed the ranking. Across five training seeds, all score ranges overlapped and A alone spanned 6.6 goals. Variation across training runs of a variant (SD 1.3–3.0 goals) exceeded variation across evaluation seeds within a run (mean SD 0.65). At this budget, training-seed variation outweighed the observed reward differences (Figure 2). I repeated later comparisons across training seeds where the budget allowed (Sections 2.6, 3.8).

**Changing the discount factor alone (variant D).** The best individual configuration in Round 2, `horizon`, changed both the discount factor and the PPO update schedule. To separate these changes, I trained variant D on the same five seeds as C, changing only γ from 0.99 to 0.995. For the cube, my prespecified criterion was a win on at least four of five paired training seeds. For the cylinder and ball, every D run had to outscore every C run.

On the cube, D outscored C on all five pairs by 0.8–2.6 goals (mean +1.77, 95% t-interval +0.84 to +2.70). On the cylinder, even the lowest D run (8.93) exceeded the highest C run (7.80), with a mean paired gain of +4.48 (95% t-interval +1.36 to +7.60). D also reduced drops. The rates for D and C were 35–43% vs 62–71% on the cube and 8–25% vs 43–70% on the cylinder. On the yaw ball, all four variants averaged 22.1–22.5 goals. D minus C was −0.08 goals (95% t-interval −2.77 to +2.61), and B minus A was +0.22 (−0.48 to +0.93). The submitted recipe already used γ = 0.995. [evaluations](evaluations/research_20261110/p1_stage1_gamma/)

![Figure 2](figures/charts/chart_p1_stage1.png)

*Figure 2. Stage 1 variants A–C, with five training seeds per variant. Each dot is one run evaluated on official seed 0 over 64 episodes. Diamonds and error bars give the mean and standard deviation. For yaw-cylinder and yaw-cube goals in panels (a) and (b), the spread across runs exceeds the gap between means. For yaw-cube drops in panel (c), A has the lowest rate on every training seed. [Cube data and source hashes](evaluations/report_sources/p1_stage1_cube.json)*

### 2.4 Round 2: what else limits the cylinder?

I tested four changes to recipe C on the SO(3) cylinder, first individually and then together (`all`). Each variant used one training seed and 39.3M GPU samples (4,096 environments × 24 steps × 400 iterations). I planned to extend the best one or two to about 150M samples and fine-tune in the official simulator if needed. The yaw-ball transfer test (Section 1) and the throughput benchmark (Section 2.8) supported using Warp for the comparison.

| Variant | Change against C | Suspected limit | Goals, seed 0 | Goals, 5 seeds (mean / lowest) | Drop, 5-seed mean |
|---|---|---|---:|---:|---:|
| C | control | — | 3.47 | 3.00 / 2.53 | 63% |
| vel | Add the object's linear and angular velocities to the actor input | The original input gives the actor no direct velocity measurement. | 3.11 | 2.92 / 2.62 | 63% |
| big | actor and critic 1024-512-256 instead of 512-256-128 | capacity; the update took only about 5% of each iteration | 3.44 | 3.56 / 3.08 | 49% |
| smooth | drop and action-rate penalties | drops, 60–70% in Stage 1 | 3.58 | 3.24 / 2.94 | 58% |
| horizon | γ = 0.995, 8 epochs × 8 minibatches | credit assignment over long rotations | 4.09 | 3.84 / 3.17 | 43% |
| **all** | all four changes together | — | **4.72** | **4.50 / 4.31** | **35%** |

*Official CPU evaluation, seeds 0–400, 64 episodes each, one training seed per variant, model at iteration 399. [Source data for the C, vel, smooth and horizon rows](evaluations/report_sources_20261114/README.md#p1_round2_cylinder-section-24-so3-cylinder-round-2)*

![Figure 3](figures/charts/chart_p1_round2.png)

*Figure 3. Round 2 on the SO(3) cylinder, with one training seed per variant and five evaluation seeds × 64 episodes. Panel (a) gives mean goals, with a black tick for the lowest seed. Panel (b) gives the drop rate. The combined recipe (dark bars) reached the most goals and dropped the cylinder least often.*

**Which changes carried forward.** The larger network (`big`) nearly tied the control on seed 0 but beat it on every additional evaluation seed, for a five-seed gain of 0.56 goals. Even the lowest `all` score exceeded the mean of every individual change. It beat `big` on every evaluation seed and dropped the cylinder less often. Against the control, drops fell from 203 to 113 in 320 episodes and goalless holds from 11 to 5 (Figure 1b). I selected `all` as cylinder v1 on these seeds. Figure 1 shows the later reserved-seed test of the submitted models. [selection record](evaluations/research_20261110/cylinder_comparison/selected_candidate.json)

**Where the grasp failed.** In the Round 2 clips, the policy reaches a goal, receives a new target far from its current orientation and loses its grasp during the next turn (Figure 3b). Of cube v1's 71 drops in 320 episodes, 52 followed at least one goal. I left out a reward for keeping the object centred in the palm because it would also reward holding still. [drop breakdown](evaluations/research_20261110/p1_cube_v1_drop_breakdown.json)

![Figure 3b](figures/p1/fig_p1_failure_frames.png)

*Figure 3b. Final 3 s of three official episodes. In the top row, cube v1 (recipe C, 147M samples, environment 14) reaches a goal at step 34. During the next turn, the cube rolls over the edge of the palm and falls at step 75. In the middle row, cylinder v1 (`all`, 39M samples, environment 12) reaches a goal at step 45, then tips and falls at step 100. In the bottom row, submitted cube v2 (environment 12) spends 309 steps pursuing its first goal, with an error of 1.46–1.91 rad, before dropping the cube. [Cube v1 clip](evaluations/research_20261110/cube_v1_failure_seed0/failure.gif) · [trace](evaluations/research_20261110/cube_v1_failure_seed0/trace_summary.json) · [Cylinder v1 clip](evaluations/research_20261110/cylinder_v1_failure_seed0/failure.gif) · [trace](evaluations/research_20261110/cylinder_v1_failure_seed0/trace_summary.json) · [Frames script](scripts/report_figures/p1_media.sh)*

### 2.5 Final recipe and training length

I extended `all` to 1500 iterations for the final P1 runs because its learning curves were still rising at 400. [config](configs/selected/p1_ball_v3.yaml)

- **Actor.** I added the object's linear and angular velocity to the packaged observation, as permitted in P1. The resulting input has 115 dimensions for the ball and 119 for the cube and cylinder, which have an additional 4-dimensional orientation term.
- **Critic.** During training, the critic also receives a three-step history of the hand and object, the goal, and the object's orientation and velocities. The evaluator loads only the actor.
- **Networks and PPO.** The actor and critic are MLPs with 1024-512-256 hidden units, ELU activations and observation normalisation. PPO uses a learning rate of 5×10⁻⁴ with an adaptive schedule targeting a KL divergence of 0.02, an entropy coefficient of 0.005, discount γ = 0.995, advantage-estimation parameter λ = 0.95, and 8 epochs × 8 minibatches.
- **Training budget.** 4096 environments × 24 steps × 1500 iterations = 147,456,000 samples.

Most P1 gains came in the first 50M samples, but all three curves continued to rise. Between iterations 1200–1299 and 1400–1499, mean training goals rose from 12.95 to 13.33 for the ball, 6.51 to 6.57 for the cube and 7.70 to 7.98 for the cylinder. P2 v5 approached a plateau, while the submitted P3 checkpoint came shortly after its curve peaked at about 91M samples (Figure 4). I selected models using official evaluations.

![Figure 4](figures/fig8_training_curves.png)

*Figure 4. Training goals per episode versus environment steps for the five submitted runs (P1 ball, cube and cylinder, P2 v5, and P3). Grey traces show individual updates. Blue curves show a 25-update moving average within each training segment. The dashed line marks the cylinder's switch to CPU fine-tuning. All three P1 curves continue to rise slowly after 50M samples. [Curve data](evaluations/report_sources_20261115/curves/README.md)*

On reserved seeds, P1 episodes averaged 19.5 s for the ball, 17.2 s for the cube and 17.6 s for the cylinder out of a possible 20 s. P3 averaged 13.5 s on its graded task. Section 5 examines the drops that cut episodes short. [evaluations](evaluations/final_acceptance_20261112/)

### 2.6 How each object's model evolved

I applied the replacement rules in Section 1 to each object and matched sample budgets where possible.

| Model | What changed | Samples | Official score (mean / lowest seed) | Decision |
|---|---|---:|---:|---|
| ball v1 | packaged reward, CPU physics | 36.9M | 9.89 / 9.53 | tier 3, kept as a fallback |
| ball v2 | final recipe, training seed 1 | 147.5M | 14.58 / 14.41 | became the imitation-learning expert |
| **ball v3** | same recipe, training seed 2 | 147.5M | **15.01 / 14.63** | **submitted** |
| cube v1 | Stage-1 variant C, 1500 iterations | 147.5M | 5.74 / 5.16 | replaced |
| **cube v2** | final recipe | 147.5M | **6.41 / 5.61** | **submitted** |
| cylinder v1 | final recipe, 400 iterations | 39.3M | 4.50 / 4.31 | replaced |
| cylinder v2 | final recipe, 1500 iterations | 147.5M | 5.62 / 5.34 | parent of v3 |
| **cylinder v3** | v2 + fine-tuning in the official CPU physics | +7.4M (154.8M total) | **6.67 / 6.47** | **submitted** |
| cylinder v4 | further CPU fine-tuning | +7.4M | 6.74 / 6.55, but lower on the supplementary seeds | rejected |

![Figure 5](figures/charts/chart_p1_evolution.png)

*Figure 5. Successive policies for each object, evaluated on five seeds. Bars give the mean goal count, and black ticks mark the lowest seed. The submitted models (dark bars) clear the tier-3 thresholds (dashed lines) even on their lowest seeds.*

**Ball.** The change from v1 to v2 combined a different reward, network and simulator with four times as much data. Both training seeds of the final recipe cleared the threshold on every evaluation seed. On supplementary seeds, v3 also had a higher mean and minimum than v2 (14.84 / 14.45 vs 14.34 / 13.72). I submitted v3 and kept v2 as the imitation-learning expert (Section 6).

**Cube.** Cube v1 used variant C and v2 used `all`, with one run of each at the same 147M-sample budget. The Round 2 recipe reached more goals on every paired evaluation seed. The drop counts were nearly identical (71 for v1 vs 70 for v2 in 320 episodes).

**Cylinder.** Cylinder v2 dropped the object in 162 of 320 episodes, the most of the three objects after extended GPU training. A second GPU run averaged 5.46 goals and produced 164 drops. Because removing `noslip` changes contact behaviour, I fine-tuned both GPU parents in the official CPU simulator with the original assets. Each fine-tune used 1200 updates, 256 environments and 7.4M samples (5% of the original budget), a learning rate of 10⁻⁴ and an entropy coefficient of 0. These runs test the physics and optimisation changes together. Across three CPU seeds per parent, all six branches gained +0.92 to +1.29 goals and drops fell from about 163 to 57–80 (Figure 6). I submitted the branch from GPU run 1 and CPU seed 1. [second seed](evaluations/research_20261110/cylinder_second_seed_220.md)

![Figure 6](figures/fig2_cylinder_cpu_finetune.png)

*Figure 6. Cylinder scores before and after fine-tuning in the official CPU simulator. The comparison follows two GPU-trained parents, each fine-tuned on three CPU seeds. Each bar summarises five evaluation seeds × 64 episodes. All six fine-tuned policies improved on their respective parents.*

| Before: cylinder v1 (Round 2 recipe, 39M), last 3 s before a drop | After: submitted cylinder v3, 200 steps with automatic goals |
|---|---|
| ![cylinder v1 failure](evaluations/research_20261110/cylinder_v1_failure_seed0/failure.gif) | ![cylinder v3](evaluations/research_20261110/demo322_cylinder.gif) |

*Figure 6b. On the left, cylinder v1 loses its grasp in the episode shown in the middle row of Figure 3b. On the right, the submitted v3 turns the cylinder toward successive goals. The clips begin from different states. Figure 1b compares outcomes across complete episodes. [Provenance](evaluations/research_20261110/submission_gif_provenance_322.json)*

I continued v3 with an entropy coefficient of 0.005. The resulting v4 gained about 1% on the main-seed mean but dropped the cylinder 85 times, compared with 80 for v3. On five supplementary seeds (1000–1400) chosen before scoring either model, v4 trailed v3 on both the mean and the minimum (6.70 / 5.86 vs 6.85 / 6.55). I kept v3 and applied the supplementary-seed check to later P1 replacements (Section 1). Ball v3 passed. [decision](evaluations/research_20261110/p1_cylinder_v4_decision_240.md)

| Object | Change | 5-seed mean (reference) | Drops of 320 (reference) | Note |
|---|---|---:|---:|---|
| cube | same recipe, training seeds 2 and 3 | 5.83, 6.13 (6.41) | | The three runs averaged 6.12 (SD 0.29). Of the three, v2 scored highest. |
| cube | entropy 0 | 3.96 (6.41) | 58 (70) | Action noise fell from about 1.8 to 0.12 with actions clipped to ±1. The goal count also fell. |
| cube | entropy 0.01 | 5.83 (6.41) | 121 (70) | |
| cylinder | entropy 0.01 | 4.76 (5.62) | 203 (162) | |
| cube | CPU fine-tuning, entropy 0 / 0.005 | 5.52 / 5.84 (6.41) | | three intermediate checkpoints also failed a +0.5-goal seed-0 screen fixed in advance (5.30–5.94 against 6.17) |
| ball | CPU fine-tuning | 13.65 (14.58) | 37 (21) | |
| P2, worst object | CPU fine-tuning | 9.52 (11.08) | | |
| cylinder | v3 continued with entropy 0 | 6.68, lowest 6.05 (6.67, 6.47) | | failed the main-seed test |

*Official CPU evaluation, seeds 0–400, 64 episodes per seed. The reference policies are cube v2, cylinder v2, ball v2, P2 v3 and cylinder v3. [Replications](evaluations/research_20261110/training_replications_240.md) · [Entropy and fine-tuning on other objects](evaluations/research_20261110/overnight_results_226.md) · [Entropy, cylinder](evaluations/research_20261110/entropy_followup_235.md) · [Fine-tuning pilot](evaluations/research_20261110/cpuft_pilot_results_220.md)*

Only the cylinder, which initially dropped most often, improved with CPU fine-tuning. I kept the entropy coefficient of 0.005 for the GPU recipe. The submitted cube policy v2 cleared its threshold but sometimes kept adjusting its fingers without turning far enough. In Figure 5b the error averaged 1.84 rad before the cube fell. From the same start, v1 also missed the goal but held the cube for all 400 steps. [video review](evaluations/research_20261110/p1_cube_v2_video_review.md)

![Figure 5b](figures/failures/p1_cube_v2_no_progress.gif)

*Figure 5b. Submitted cube v2 on official seed 0, round 0, environment 12. Steps 249–308 show the hand adjusting its grasp without reaching the goal, just before the cube falls at step 309. [mp4](evaluations/research_20261110/p1_cube_v2_late_failure/failure.mp4)*

### 2.7 Where to stop

Early runs reached tier 3 on all three P1 objects, earning the maximum 3 points per task. I then prioritised P2 and P3 for GPU training.

### 2.8 Training throughput

I benchmarked the PPO update and physics simulation separately on my RTX 4090 with 4,096 parallel environments.

| Setup | Environment steps per second |
|---|---:|
| CPU MuJoCo, CPU network update | ~8,700 |
| CPU MuJoCo, CUDA network update | ~18,100–18,900 |
| MuJoCo Warp (GPU), CUDA update | ~27,000–30,000 |

![Figure 7](figures/charts/chart_p1_throughput.png)

*Figure 7. Training throughput for `yaw_absolute/ball` on the RTX 4090, with 4096 environments and 24 steps per iteration. Moving the network update to the GPU increased throughput, and moving the physics there as well gave the highest rate. [Benchmark notes](evaluations/report_sources_20261115/p1/env_benchmark_20261109.md)*

- **PPO updates.** CUDA reduced the update time from about 6 s to about 0.25 s per iteration and increased overall throughput by about 2.2 times. Updates then occupied only about 5% of each iteration, so the larger Round 2 network added little wall-clock time.
- **Physics simulation.** CPU throughput levelled off at about 20,000 steps per second above 4,096 environments, so I used Warp for long runs. The three 147M-sample P1 runs took 1.35 h for the cylinder, 1.85 h for the cube and 1.87 h for the ball, compared with about 4.7 hours at the all-CPU rate. [training records](evaluations/report_sources_20261115/p1/README.md#training-curves-section-28)
- **Parallel environments.** The best throughput within the GPU's time and memory budget came at 4,096 environments. Counts of 16,384 or more exceeded that budget. Long runs used 2048 or 4096 environments. Because environment count changes the number of PPO updates per sample, I report it alongside each comparison's sample budget.
- **Official physics where accuracy matters.** The cylinder fine-tune ran in the official CPU physics with 256 environments, at about 2,000 steps per second, and took 1.03 h.

### 2.9 Conclusions for Problem 1

- **Grasp stability.** Early yaw-cube policies often held the cube still. Once the reward encouraged progress, drops became the main failure. The combined recipe improved full-orientation performance, and CPU fine-tuning further improved the cylinder. Increasing the discount factor alone also helped the yaw cube and cylinder.
- **Model selection.** A candidate had to maintain its advantage on a second set of evaluation seeds chosen in advance. Cylinder v4 lost its initial lead on those seeds, so I kept its predecessor.
- **Remaining failures.** The cube and cylinder dropped in 25% and 21% of reserved-seed episodes, respectively. The dense reward pays for standing still, and the episode counts in Section 2.1 are consistent with that incentive (Section 5).

## 3. Problem 2: one policy for three objects

The P2 grader scores the weakest of three objects. The ball was usually the easiest, so an increase in average training reward could hide a poor grasp on the cube or cylinder. I kept the actor's packaged observations and compared ways to improve its weakest object.

I first tested actor architectures and sample budgets, then changed how PPO used the data at the larger budget (Section 3.8).

- **Object-weighted updates.** I gave the largest weight to the object with the lowest recent reward.
- **Object-aware critic.** Only the critic received object identity and orientation. The actor kept the 109 packaged inputs.
- **Longer planning horizon.** Increasing the discount factor gave more weight to goals the hand could reach by holding on through the current turn.

| Section | Experimental question | Configuration | Samples | Worst-object goals | Decision |
|---|---|---|---:|---:|---|
| 3.2 | Does the actor need more structure? | History inputs, a history encoder or gated experts | 9.8M / 36.9M | History encoder 3.35 vs packaged actor 5.31 at 36.9M | Retained the packaged actor |
| 3.3 | Does more data improve the packaged recipe? | 2048 environments, 3000 iterations | 147.5M | 11.08 (v3) | Selected as v3 |
| 3.4 | Do the P1 reward terms help? | Progress, drop and action-rate terms, together and individually | 147.5M / 34M | 0.87 with all three | Retained the packaged reward. At 34M the action-rate term alone reproduced the failure. |
| 3.5 | Same-budget packaged PPO baseline | packaged 1024-env recipe, two seeds | 147.5M | 10.59 / 11.30 | reference for later comparisons |
| 3.8 | Does object information help during training? | A adds an object-aware critic. C also weights updates by object. | 147.5M | A 11.74, C 12.38 | C became v4 |
| 3.8 | Does less exploration help? | C with entropy 0.001 | 147.6M | 11.15 | rejected |
| 3.8 | Does a longer horizon help? | C with γ = 0.995 | 147.5M | 14.53 | became v5 |

*Worst-object goals per episode, mean of five evaluation seeds, training seed 1 unless noted.*

### 3.1 The task and the rules

The P2 actor receives 109 inputs covering joint positions, joint targets, object position and the goal relative to the object. The evaluator excludes object orientation, and the actor has no object identity input. Each shape occupies one third of the training environments. A ball rolls, a cube turns over an edge and a cylinder can tip over its rim. To measure how well one actor handled all three, I used the grader's lowest score across objects, with 64 episodes per object.

**Prior work.** Chen et al. ([2021](https://arxiv.org/abs/2111.03043)) showed that one policy can reorient thousands of shapes without a shape label. RotateIt ([Qi et al., 2023](https://arxiv.org/abs/2309.09979)) gives an oracle policy an encoding of shape and physics. In asymmetric actor–critic training ([Pinto et al., 2018](https://arxiv.org/abs/1710.06542) and OpenAI et al., 2018), the critic can use privileged state. Together these approaches motivated candidate A, which gives object identity and orientation to the critic alone. DeXtreme ([Handa et al., 2023](https://arxiv.org/abs/2210.13702)) penalises changes in action targets to reduce drops, which motivated my test of the P1 action-rate penalty in Section 3.4. [Literature notes in Chinese](evaluations/report_sources_20261115/p2/literature_notes_20261110.md).

**Training and evaluation.** I ran the 9.8M-sample screen in CPU MuJoCo and the 36.9M- and 147.5M-sample runs in MuJoCo Warp on the RTX 4090 (Section 2.8). A 147.5M-sample run took 2.5–4 hours with 2048 environments, compared with 5.1–5.4 hours for the 1024-environment packaged baseline. Both used the same simulator and asset copy, as required by the TA. The training files are in `student/` (Section 1).

I report the mean and minimum of the per-seed worst-object scores from the official CPU evaluation (Section 1). For each replacement I also required a comparison on five unused evaluation seeds, 1500–1900 for v4 and 2500–2900 for v5.

### 3.2 First idea: give the actor more structure

I tested whether recent hand and object motion could help the actor distinguish shapes. I compared a 10-step history with and without a separate encoder, and a learned gate over three expert heads.

| Variant (worst-object goals) | 9.8M samples, CPU | 36.9M samples, GPU |
|---|---:|---:|
| packaged recipe | 1.22 | **5.31 (v1)** |
| history MLP (history, no separate encoder) | 1.13 | |
| history (separate history encoder) | 1.38 | 3.35 |
| gated (three expert heads, learned gate) | 1.38 | |

*The 9.8M-sample screen used evaluation seed 0. The 36.9M-sample comparison used five evaluation seeds. [9.8M packaged](evaluations/research_20261110/p2_base_official.json) · [history](evaluations/research_20261110/p2_history_research_eval.json) · [history MLP](evaluations/research_20261110/p2_history_mlp_research_eval.json) · [gated](evaluations/research_20261110/p2_gated_research_eval.json) · [36.9M packaged](evaluations/research_20261110/p2g_base_multi_audit.json) · [36.9M history](evaluations/research_20261110/p2g_history_multi_audit.json)*

At 9.8M samples, goal counts were similar, but the history and gated actors dropped their weakest object more often than the packaged policy (62.5% and 34.4% vs 9.4%). At 36.9M samples, the packaged policy led on every object. I selected it as v1 because its cluster-bootstrap interval for worst-object goals had the higher lower bound, [4.87, 5.75] against [3.00, 3.70]. These are comparisons of whole configurations. The history variant also changed network width and learning rate, and the two budgets used different simulators and time steps.

### 3.3 Second step: scale the packaged recipe

The worst-object score rose at each budget I evaluated. I trained the packaged architecture for 3000 iterations with 2048 parallel environments, collecting twice as many samples per iteration as with the default 1024. Both networks were 512-256-128 ELU MLPs. PPO used a learning rate of 10⁻³ with an adaptive KL schedule, an entropy coefficient of 0.01, γ = 0.99 and λ = 0.95. [config](configs/selected/p2_v3.yaml)

| Model | Samples | Worst object, mean of 5 seeds | Lowest seed |
|---|---:|---:|---:|
| v1: packaged recipe, 1024 envs | 36.9M | 5.31 | 4.78 |
| v2: 2048 envs, checkpoint at iteration 2300 | 113.1M | 9.04 | 7.25 |
| **v3: same run, iteration 2999** | **147.5M** | **11.08** | **9.81** |

*[v2 evaluations](evaluations/research_20261110/p2g_2048_m2300_multi_audit.json) · [v3 evaluations](evaluations/research_20261110/p2g_r1_seed0.json) (seeds 100–400 in the same folder)*

The later checkpoint, v3, outscored v2 on every evaluation seed (mean paired gain 2.04 goals, 95% t-interval 0.90 to 3.18). The cube remained the lowest-scoring object on every seed even as its drop rate fell from 31% to 25%. Over the same interval, ball drops rose from 14% to 23% and cylinder drops from 15% to 32%. The v3 training curve was still rising at the endpoint, while the submitted v5 curve approaches a plateau (Figure 4).

![Figure 8](figures/charts/chart_p2_budget.png)

*Figure 8. Worst-object score versus training samples on a logarithmic horizontal axis. The packaged architecture improved as the budget increased. The short CPU screen used a single evaluation seed. The larger GPU comparison averaged five seeds. Squares mark actors with additional structure. Triangles identify the other 147.5M-sample runs in Section 3.5.*

![v3 cube failure](figures/p2/p2_v3_cube_failure.gif)

*v3 (`p2g_base_2048_diag_p2g_base_2048_r1`, iteration 2999), first dropped cube episode at CPU evaluation seed 0 (round 0, env 13), last 60 steps. A new goal (thick axes) appears 3.07 rad away at about step 82. During the rapid turn that follows, the cube tips off the fingertips at step 104. [Original clip and data](evaluations/research_20261110/p2_r1_cube_failure_seed0/)*

### 3.4 Third step: can the P1 reward cut the cube's drops?

I tested the P1 reward because v2 dropped the cube in 28–34% of episodes and the combined P1 recipe had improved cylinder retention (Section 2.4). With progress, drop and action-rate terms added to P2 at 147.5M samples, training return rose from −3.6 to 9.9, but 99–100% of official evaluation episodes ended in a drop. [comparison](evaluations/research_20261110/p2_shaped_comparison.md)

To identify which term produced the failure, I added each term separately and compared the policies at iteration 700 (about 34M samples, 2048 environments, training seed 1). I defined failure in advance as a worst-object mean below half the packaged policy's score, a cut-off of 2.14.

| Reward (iteration 700) | Worst object, mean of 5 seeds | Lowest seed | Worst object |
|---|---:|---:|---|
| packaged | 4.29 | 3.75 | cube in 5 of 5 seeds |
| packaged + all three terms | 0.94 | 0.64 | cylinder in 3 of 5 |
| packaged + progress | 3.95 | 3.14 | cube in 5 of 5 |
| packaged + drop penalty | 4.01 | 3.00 | cube in 5 of 5 |
| **packaged + action-rate penalty** | **0.58** | **0.47** | cylinder in 5 of 5 |

*Official CPU evaluation, seeds 0–400, 64 episodes per object. [Per-object ablation table](evaluations/research_20261110/p2_reward_ablation_m700_363.md)*

![Figure 9](figures/charts/chart_p2_ablation.png)

*Figure 9. Worst-object scores at iteration 700, averaged across the five official evaluation seeds. Both configurations that included the action-rate penalty fell below the prespecified failure threshold. The other individual terms stayed above it.*

**Only the action-rate penalty reproduced the failure on its own.** The policy dropped the object in 955 of 960 episodes. The packaged `action_rate_l2` penalises changes in the raw policy output before clipping to [−1, 1]. In a CPU replay on seed 0, 79–81% of command components still reached the clipping limit, but their mean change between steps fell from 0.50–0.55 to 0.21–0.34. I kept the packaged reward for P2.

![Action-rate cylinder failure](figures/p2/p2_actionrate_cylinder_failure.gif)

*The action-rate-only policy (iteration 700) on `multi/yaw_absolute/cylinder`, CPU evaluation seed 0, round 0, env 12. Within 31 steps the cylinder tilts and its height falls from 0.124 m to 0.111 m. The clip ends before it reaches the drop threshold of 0.105 m. [Clip, trace and contact sheet](evaluations/report_sources_20261115/p2/actionrate_cylinder_failure_370/)*

### 3.5 Same-budget comparison with the packaged baseline

I trained the packaged `hw2 train multi/yaw_absolute` baseline for 6002 iterations in the same simulator, with the same assets, physics step and 147,505,152-sample budget as my policies. The configuration overlay sets only the shared physics step, budget, training seed and logging options. Both v4 runs and both v5 runs beat both baseline runs on the mean and minimum worst-object score. [`p2_baseline_samebudget.yaml`](configs/research/p2_baseline_samebudget.yaml)

| Model (147.5M samples each) | Ball | Cube | Cylinder | Worst object, mean of 5 seeds | Lowest seed |
|---|---:|---:|---:|---:|---:|
| Packaged PPO, 1024 envs, seed 1 | 24.34 (24% drop) | 11.49 (26%) | 11.27 (53%) | 10.59 | 8.11 |
| Packaged PPO, 1024 envs, seed 2 | 24.30 (15%) | 11.30 (23%) | 14.33 (13%) | 11.30 | 10.25 |
| 2048 envs, seed 1 (v3) | 24.02 (23%) | 11.08 (25%) | 13.63 (32%) | 11.08 | 9.81 |
| 2048 envs, seed 2 | 22.91 (23%) | 9.96 (30%) | 12.45 (45%) | 9.96 | 9.34 |
| v4: 2048 envs, asymmetric critic + object-weighted PPO, seed 1 | 21.35 (22%) | 12.38 (17%) | 13.67 (24%) | 12.38 | 11.34 |
| v4 recipe, seed 2 | 21.31 (22%) | 14.38 (11%) | 13.42 (29%) | 13.28 | 12.69 |
| **v5: v4 with discount 0.995, seed 1 (submitted)** | 23.45 (16%) | 14.55 (12%) | 15.66 (13%) | **14.53** | **13.36** |
| v5 recipe, seed 2 | 22.68 (17%) | 15.37 (8%) | 16.09 (10%) | 15.15 | 13.33 |

*Goals per episode (drop rate), five evaluation seeds × 64 episodes per object. 1024 × 24 × 6002 and 2048 × 24 × 3001 both give 147,505,152 samples, but the 1024-environment runs make twice as many PPO updates on batches half the size. [Seed-2 2048-env evaluations](evaluations/report_sources_20261115/p2/p2g_yaw_2048_samebudget_s2_seed0.json) (seeds 100–400 alongside)*

![Figure 10](figures/fig3_p2_per_object.png)

*Figure 10. Mean goals per episode (left) and drop rate (right) for each object. The packaged baseline, v4 and v5 each have two training seeds at the same budget. The largest gains from v4 are on the weaker objects, at a cost in ball goals. Relative to v4, v5 recovers ball goals and reduces drops on every object. [Data and source hashes](evaluations/report_sources/p2_per_object_147M.json) · [Script](scripts/p2_per_object_figure.py)*

**Policy comparison.** Relative to v4, v5 recovered ball goals and dropped every object less often on both training seeds. Compared with packaged PPO, v4 gained cube goals at a cost in ball goals. Its cylinder results depended on the seed. On training seed 2, the packaged baseline scored higher on the cylinder and dropped it less often. Against the object-aware critic alone (A in Section 3.8), weighting gained +0.64 and +0.88 worst-object goals on the two training seeds.

**Parallel environments.** On the cylinder, v3 led packaged-baseline seed 1 by 2.36 goals, but packaged-baseline seed 2 outscored v3. Variation across training seeds was larger than the differences between environment counts in these runs. All four runs comfortably exceeded the 1.22 goals of the default 9.8M-sample baseline. I retained 2048 environments because training was about twice as fast (Section 3.1).

### 3.6 Where the policy fails

The ball scored highest under every training recipe, but its drops tended to come early. Cube and cylinder drops were spread over more of the episode. The cube was weakest in three of the four unweighted runs. The cylinder showed the widest variation in drop rate, from 13% to 53%.

![Figure 10b](figures/p2/p2_drop_timing.png)

*Figure 10b. Fraction of episodes in which the hand still holds the object at each control step. Each curve uses 320 episodes per object on CPU evaluation seeds 0–400 for training seed 1 of the packaged baseline, v4 or v5. The ball curves fall early. The packaged baseline continues to lose cylinders throughout the episode. [Script](scripts/report_figures/p2_report_figures.py) · [Numbers](evaluations/report_sources_20261115/p2/p2_drop_timing.json)*

Of the 51 episodes in which v5 dropped the ball, 20 ended within the first 10 steps. Among episodes ending in a drop, the median was step 27 for the ball, 148 for the cube and 150 for the cylinder. The baseline continued losing cylinders throughout the episode (170 drops, median step 220). Weighting reduced cylinder drops most, but early ball drops persisted. Within 10 steps, v4 and v5 lost the ball in 19 and 20 episodes, respectively, compared with 14 for the baseline.

A goal switch is only one setting in which the grasp can fail. The [baseline cube failure clip](evaluations/research_20261110/p2_baseline1024_cube_review_250.md) shows the cube falling while the goal remains fixed. For v5, I used prespecified selection rules to record one typical episode and one failure per object. Each replay matched all 64 official records for its object.

| | Ball | Cube | Cylinder |
|---|---|---|---|
| Typical (round 0, env 0) | ![v5 ball](figures/p2/p2_v5_ball_typical.gif) | ![v5 cube](figures/p2/p2_v5_cube_typical.gif) | ![v5 cylinder](figures/p2/p2_v5_cylinder_typical.gif) |
| First drop after ≥ 40 steps | ![v5 ball drop](figures/p2/p2_v5_ball_failure.gif) | ![v5 cube drop](figures/p2/p2_v5_cube_failure.gif) | ![v5 cylinder drop](figures/p2/p2_v5_cylinder_failure.gif) |
| What happens before the drop | In environment 7, the hand turns toward a goal about 2.9 rad away. One finger lifts and the ball slips out at step 261. | In environment 11, the cube slides toward the edge of the palm just after the fourth goal and falls at step 219. | In environment 14, the cylinder stays tilted until it falls at step 150. The hand neither turns it nor re-establishes its grasp (Section 5). |

*Submitted v5 (`models/p2_v5.pt`) on CPU evaluation seed 0. The typical clips show the first 200 control steps of episodes that lasted the full 400 steps. They reached 24, 18 and 15 goals on the ball, cube and cylinder, respectively. The failure clips show the last 60 steps before each drop. The thick axes indicate the target orientation. [Selection, replay check and per-clip numbers](evaluations/report_sources_20261115/p2/p2_v5_rollouts.json) · [Full-length mp4 clips](evaluations/report_sources_20261115/p2/rollouts/)*

### 3.7 Does the policy know which object it holds?

I trained a three-way logistic classifier to identify the object from v3's actor inputs and from each hidden layer. The 122,880 samples came from mixed-object rollouts. I used separate environment slots for training and test episodes. [probe report](evaluations/research_20261110/representation_probe_349.md)

| Features | Accuracy, all steps | First 5 steps | After step 50 |
|---|---:|---:|---:|
| current observation frame only | 69.5% | 37.7% | 72.4% |
| full actor input (109) | 71.5% | 39.2% | 74.3% |
| hidden layer 1 (512) | **79.8%** | **54.9%** | **82.2%** |
| hidden layer 2 (256) | 77.2% | 48.0% | 80.0% |
| hidden layer 3 (128) | 66.4% | 40.4% | 68.4% |

*Chance accuracy is 33.3%. A probe trained on the last hidden layer with shuffled labels reached 33.5%.*

![Figure 11](figures/charts/chart_p2_probe.png)

*Figure 11. Accuracy of the three-way object-identity probe on held-out episodes from the mixed-object rollouts, at the input and successive hidden layers of the actor. Comparing early and late steps shows that identity becomes easier to read as the episode progresses. Accuracy peaks in the first hidden layer and declines toward the action output.*

Once the hand starts manipulating the object, the first two hidden layers make its identity easier to classify than the raw input does. Accuracy falls in the final layer closest to the action. This timing suggests one possible explanation for the early ball drops in Section 3.6. At the start of an episode, when the shapes are hardest to distinguish, the actor may use a grasp shared across objects.

### 3.8 Final policy: weight PPO updates by object, then lengthen the discount

The submitted actor uses the 109 packaged inputs. I changed the critic and the policy update for v4, then increased the discount factor to 0.995 for v5.

**Motivation.** The cube scored lowest on every v3 evaluation seed, while the ball reached about twice as many goals. Ordinary PPO pools transitions from all three objects, whereas the grader scores the weakest one. I tested two ways to use object information during training at the same budget, with 2048 environments and training seeds 1 and 2.

- **A** adds the object identity (one-hot) and orientation to the critic, so it can estimate returns separately even when the actor's observations look similar.
- **C** uses the same critic and multiplies each sample's normalised advantage by an object weight. The object with the lowest recent reward gets the largest weight. Section 6.5 examines a different way to learn from object-specific experts on the full-SO(3) task.

**Computing the object weights.** For each object $k$, I track an exponential moving average $r_k$ of its raw reward per step, with decay 0.9. Let $\bar r$ be the mean across the three objects. The relative reward deficit is $d_k=(\bar r-r_k)/\max(|\bar r|,10^{-6})$. I convert the deficits to weights using $w_k=\mathrm{clip}(3\,\mathrm{softmax}(3d)_k,0.5,2)$. An object earning less than the mean receives more weight in the policy update. The environment reward and value targets retain their original definitions. I fixed the constants before training. The ball's weight stayed at the lower bound of 0.5, the cube's was usually between 1.6 and 1.9, and the cylinder's settled near 0.9 (Figure 11b). [Training configuration](configs/selected/p2_v4.yaml) · [Implementation](src/hw2_dexhand/student/object_balanced_ppo.py)

![Figure 11b](figures/p2/p2_object_weights.png)

*Figure 11b. Object weights $w_k$ during training, shown as a 25-update moving average for training seed 1 of v4 (left) and v5 (right). Dotted lines mark the clipping bounds. The ball receives the lowest weight, while the cube receives the highest. [Exported training scalars](evaluations/report_sources_20261115/p2/p2_training_curves.csv) · [Event-file hashes](evaluations/report_sources_20261115/p2/p2_training_curves_manifest.json)*

**Selection criteria.** On training seed 1, a candidate had to beat v3 on both the five-seed mean and the lowest evaluation seed. I would keep the simpler A unless C exceeded it by more than 0.30 goals. Training seed 2 checked whether the ordering held. Each subsequent candidate changed one setting of C. It had to clear the same margin over C on seed 1, match or exceed C's minimum, and also beat C on seed 2.

| Arm (seeds 0–400) | Seed 1 mean / lowest | Seed 2 mean / lowest | Change in mean (seed 1, seed 2) | Decision |
|---|---:|---:|---:|---|
| A: object-aware critic | 11.744 / 10.578 | 12.400 / 11.703 | | lost to C |
| **C: A + object weighting (v4)** | **12.384 / 11.344** | **13.275 / 12.688** | +0.641, +0.875 over A | became v4 |
| C with entropy 0.001 | 11.147 / 10.609 | 11.084 / 10.641 | −1.238, −2.191 under C | rejected |
| **C with γ = 0.995 (v5)** | **14.531 / 13.359** | **15.153 / 13.328** | +2.147, +1.878 over C | became v5 |

*Worst-object goals per episode, mean of five evaluation seeds. Two runs resumed once from a checkpoint with the same seed and settings: A seed 2 (iteration 1700) and the entropy seed-1 run (iteration 500, adding 49,152 samples for 147,554,304 in total). [A evaluations](evaluations/report_sources_20261115/p2/p2g_v4_asym_s1_seed0.json) · [C evaluations](evaluations/research_20261110/p2g_v4_balanced_s1_seed0.json) · [A/C comparison with per-object intervals](evaluations/report_sources_20261115/p2/p2_v4_a_vs_c_s12_20261113.json) · [Entropy evaluations and logs](evaluations/report_sources_20261114/README.md#p2_lower_entropy-section-38-lower-entropy-follow-up)*

**Weighting improved the weaker objects at a cost in ball goals.** On training seed 1, weighting reduced the ball score by 2.1 goals and reduced drops on all three objects, especially the cylinder. Under A, the cylinder was the weakest object on one evaluation seed. Under C, the cube had the lowest score on every seed.

| Seed 1, five evaluation seeds | Ball goals / drops | Cube goals / drops | Cylinder goals / drops |
|---|---:|---:|---:|
| A (object-aware critic) | 23.45 / 27.8% | 12.05 / 31.9% | 12.01 / 50.6% |
| C (A + object weighting) | 21.35 / 22.2% | 12.38 / 17.2% | 13.67 / 23.8% |

**Relation to previous methods.** PopArt ([Hessel et al., 2019](https://arxiv.org/abs/1809.04474)) rescales value targets by task, and GradNorm ([Chen et al., 2018](https://arxiv.org/abs/1711.02257)) adjusts task weights using gradient magnitudes. Group DRO ([Sagawa et al., 2020](https://arxiv.org/abs/1911.08731)) increases the weight on the worst-performing group, the closest analogue to the weakest-object grading rule. I used each object's recent reward deficit and clipped its weight so every object still contributed.

**Reducing the entropy bonus lowered scores.** By the end of training with C, the standard deviation of the policy's action distribution was about 45, although the environment clips actions to [−1, 1]. With an entropy coefficient of 0.001, the standard deviation stayed between 0.99 and 1.17 (Figure 11c, right). Scores nevertheless fell on all five evaluation seeds for both training seeds. The cylinder showed the largest loss. Its drop rate rose from 23.8% to 40.0% on seed 1 and from 29.1% to 50.9% on seed 2.

**Increasing the discount factor.** Each P2 episode lasts up to 400 control steps. A drop cuts off every goal the hand might reach next. At γ = 0.99 the effective horizon is about 100 steps (5 s). Raising γ to 0.995 doubles it. In P1 Round 2 the update schedule also changed (Section 2.4). Here I varied only γ. To replace v4, the seed-1 candidate also had to improve the reserved-seed mean by more than 0.3 goals and maintain the minimum.

| Reserved test (each run once) | Seeds | Old model, mean / minimum | New model, mean / minimum |
|---|---|---:|---:|
| v3 → v4 | 1500–1900 | 9.94 / 9.17 | **11.97 / 11.11** |
| v4 → v5 | 2500–2900 | 12.78 / 11.61 | **13.94 / 12.47** |

![Figure 11d](figures/p2/p2_reserved_seeds.png)

*Figure 11d. Worst-object scores for v3 and v4 (left) and for v4 and v5 (right). Each comparison uses five reserved seeds. Grey lines connect the two models evaluated on the same seed. The newer model scored higher in every pair. [v4 provenance](evaluations/research_20261110/p2_v4_421_provenance.json) · [v5 provenance](evaluations/research_20261110/p2_v5_485_provenance.json)*

On the reserved seeds, v5 gained +1.17 goals on the mean and +0.86 on the minimum, meeting both replacement criteria. A clean checkout reproduced the seed-0 gain, with the cube weakest for both models. Both actors passed the observation-isolation tests. [v5 provenance](evaluations/research_20261110/p2_v5_485_provenance.json) · [training configuration](configs/selected/p2_v5.yaml)

On training seed 1, v5 reached more goals on the cube and cylinder and dropped every object less often than v4. From about step 50 onward, the v5 curves in Figure 10b show a larger share of cubes and cylinders still in hand.

**Pooling training goals obscures the weakest object.** All five runs on training seed 1 (packaged PPO, v3, A, v4 and v5) finished in the range of 17.4–18.5 pooled training goals per episode, while their official worst-object scores ranged from 10.59 to 14.53. The v4 run finished lowest on pooled goals because it exchanged ball performance for gains on the cube and cylinder. The v5 run learned faster early in training, reaching 9.7 pooled goals at 25M samples compared with 6.1–6.3 for the other runs.

![Figure 11c](figures/p2/p2_training_curves.png)

*Figure 11c. Panel (a) shows pooled training goals per episode for training seed 1 of the packaged baseline, A, v4 and v5, with a 50-update moving average. Their final training means are close despite differences in graded worst-object performance. Panel (b) shows the mean standard deviation of the policy's Gaussian actions on a log scale. The distribution is much narrower with an entropy coefficient of 0.001 than with 0.01 (v4). [Exported training scalars](evaluations/report_sources_20261115/p2/p2_training_curves.csv)*

**Replication across training seeds.** After selection, I trained v4 and v5 on seeds 3 and 4. On seed 3, v5 scored 15.003 against 11.906 for v4. On seed 4, it scored 13.444 against 13.906. Across all four pairs, v5 won three and gained 1.66 goals on average (95% paired t-interval −0.74 to +4.07). The same change in γ improved the P1 yaw cube and cylinder, gave similar scores on the yaw ball (Section 2.3), and lowered the P3 score (Section 4.9). [per-seed evaluation files](evaluations/research_20261110/)

![Figure 11e](figures/p2/p2_all_arms_147M.png)

*Figure 11e. The 16 full-budget runs (147.5M samples) across the six main configurations. Section 3.4 reports the separate P1-reward experiment. Each dot is one run (mean of five evaluation seeds), its thin line reaches its lowest seed, and black bars are arm means. The ringed dot is the submitted v5. All plotted runs reach tier 3 (threshold 2.0). [Per-run data and source hashes](evaluations/report_sources_20261115/p2/p2_all_arms_147M.json) · [Script](scripts/report_figures/p2_report_figures.py)*

### 3.9 Conclusions for Problem 2

- **Actor inputs.** The packaged observations supported the strongest policy. A larger sample budget improved the worst-object score, while adding structure to the actor gave no advantage. After step 50, a probe identified the object from the raw input with 74% accuracy.
- **Training-side object information helps the weakest object.** Every C run (four training seeds, 11.91–13.91) beat both packaged baselines at the same 147.5M samples, and C beat A in both seeds that tested both variants.
- **Discount factor.** Raising the discount factor gave the largest single improvement. It increased scores on three of four training seeds, and the submitted run dropped every object less often than its v4 counterpart. On the fourth training seed, v5 finished 0.46 goals below v4.
- **Changes that reduced performance.** Transferring the P1 action-rate penalty caused frequent drops. Reducing the entropy bonus narrowed the action distribution but lowered task scores.
- **Remaining weaknesses.** The ball still scores 1.5–1.6 times as many goals as the cube and cylinder. When the policy loses the ball, it tends to do so earlier in the episode than when it loses either of the other objects.

## 4. Problem 3: adapting to unknown physics

I first trained an RMA student to estimate hidden physics from recent motion. Giving its teacher the true parameters gained only +0.88 goals on average. I then trained an actor directly on motion history and gave the parameters only to its critic. The submitted policy uses this simpler approach.

**Performance across conditions.** The largest public-scenario gains over RMA came on heavy and slippery balls. On the original extreme-scenario schedule, my policy matched the physics-informed teacher on a very heavy ball. RMA did better on a light, slippery ball with weak motors. Several adverse conditions combined with a heavy ball caused frequent drops for every policy (Sections 4.5–4.7).

**How the actor adapts.** Commands responded to a change in mass within a few steps, and disrupting the actor's motion history sharply reduced its score. Its activations carried little information about individual physics parameters (Section 4.8).

### 4.1 The task, the rules and the first approach: RMA

**Task and scoring.** In `adapt/yaw_absolute/ball`, the hand performs the yaw rotation task from Problem 1. At each reset, the simulator draws four hidden properties from the training ranges during learning and from wider held-out ranges on the graded cell (README §5). The public graded cell is worth 3 points, with tier 3 at 8.0 goals per episode. The hidden scenarios are worth another 3 points. Each fixes one or more properties at held-out extremes. The normalised score is `clip((candidate − ignores) / (reads − ignores), 0, 1)`, where `candidate` is my policy's mean goal count, `ignores` is the score of a reference policy without access to the physics parameters, and `reads` is the score of a reference policy with access to them.

| Property | Training range | Held-out range (grading) |
|---|---|---|
| object mass | ×0.5 to ×1.5 | ×0.3 to ×2.0 |
| object friction | ×0.6 to ×1.4 | ×0.4 to ×1.8 |
| centre-of-mass offset, each axis | −0.01 to +0.01 m | −0.02 to +0.02 m |
| motor position gain | ×0.7 to ×1.3 | ×0.5 to ×1.6 |

**Training and evaluation rules.**

- **Training range.** I retained the evaluator's randomisation events. Every policy and every DAgger dataset used physics drawn from the training range. [dataset audit](evaluations/research_20261110/p3g_dataset_contract_audit.json)
- **Actor observations.** The RMA students and the submitted actor use the same 354-value `actor` input. It combines the goal with ten frames of joint positions, joint targets and object position. The packaged default is 3 frames, and the README permits other history lengths. The six sampled physics values are available only to the critic, the teacher and the training labels. The evaluator removes them at grading time.
- **Custom extreme scenarios.** The TA permitted me to use my own held-out scenarios to evaluate and choose between fully trained policies (Section 4.6).

**Simulators.** I trained the RMA v1 teacher in official CPU MuJoCo and the v2 teacher and submitted policy in MuJoCo Warp on the RTX 4090 (Section 1). I collected the RMA students' DAgger data in the official CPU simulator. In a Warp throughput test, 4,096 environments collected four times as many samples as 1,024 in about the same time. I used official CPU evaluation throughout because `noslip` affects contacts and friction is one of the hidden properties. [probe record](evaluations/research_20261110/README.md)

**RMA teacher and student.** The teacher encodes the six sampled physics values into an 8-dimensional vector and learns to control the hand with PPO on the training ranges. The student estimates that vector from a 10-frame motion history and uses the teacher's frozen control head. I trained the student on 147k samples collected through DAgger in the official CPU simulator. Both the estimator and the controller run at every step in my implementation. [teacher config](configs/p3_teacher.yaml) · [student config](configs/selected/p3_rma_v2.yaml)

I began distillation once the teacher reached 8 goals on `in_range`. Later work on in-hand manipulation adds touch ([Yin et al., 2023](https://arxiv.org/abs/2303.10880)) or vision and touch ([Qi et al., 2023](https://arxiv.org/abs/2309.09979)). My actor uses only the supplied observations. [`scripts/p3_rma_pipeline.py`](scripts/p3_rma_pipeline.py)

| Work | Idea | How I used it |
|---|---|---|
| RMA ([Kumar et al., 2021](https://arxiv.org/abs/2107.04034)); A-RMA ([Kumar et al., 2022](https://arxiv.org/abs/2205.15299)) | Student estimates the teacher's physics encoding; A-RMA then fine-tunes the controller on the estimate. | I used the teacher–student design for RMA v1 and v2, then measured how much the teacher gained from knowing the physics (Section 4.3). |
| HORA ([Qi et al., 2022](https://arxiv.org/abs/2210.04887)) | RMA for in-hand rotation, from 30 steps of joint positions and commands. | Evidence that such history carries object information; the frozen control head. |
| Peng et al. ([2018b](https://arxiv.org/abs/1710.06537)); asymmetric actor–critic ([Pinto et al., 2018](https://arxiv.org/abs/1710.06542)); DreamWaQ ([Nahrendra et al., 2023](https://arxiv.org/abs/2301.10602)) | A privileged ("omniscient") critic; the policy adapts from memory, in one stage. | The submitted design, with PPO and a 10-frame feed-forward actor instead of recurrent DDPG; six physics values instead of 95. |
| UP-OSI ([Yu et al., 2017](https://arxiv.org/abs/1702.02453)); [OpenAI et al. (2019)](https://arxiv.org/abs/1910.07113), §9.3 | Explicit parameter estimates; probes of a policy's hidden state. | I probed the actor for individual physics parameters (Section 4.8). |

### 4.2 Making RMA work, and where it stopped improving

The student of the higher-budget GPU teacher cleared the grading threshold. None of the later RMA variants met all the criteria for replacing it.

| Version or variant | Graded cell, mean / lowest of 5 seeds | Outcome |
|---|---:|---|
| RMA v1: CPU teacher, 24.6M samples (`in_range` 15.77) | 10.44 / 9.39 | narrow tier-3 pass |
| RMA v2: GPU teacher, 98.3M samples (`in_range` 23.83) | 17.59 / 14.75 | kept |
| v2 + second GPU teacher seed | 16.38 / 15.27 | lower mean |
| v2 + further DAgger rounds | 17.80 / 15.56 | small change on the main seeds, lower score on supplementary seeds |
| same, DAgger seed 2 | 18.20 / 17.25 | lower on supplementary seeds; `in_range` −3.16 |
| same, DAgger seed 3 | 17.09 / 15.91 | lower mean; `in_range` −3.22 |
| v2 + DAgger with clipped labels | 0.28 / 0.16 | collapsed |

*Official CPU evaluator, evaluation seeds 0–400, 64 episodes each. Supplementary seeds 1000–1400 were a second check. Each DAgger variant adds 147,456 training-range samples. [Selection record](evaluations/research_20261110/README.md)*

**RMA v1 and its controls.** I first trained PPO directly with the same 10-frame actor input and a physics-informed critic. With v1's total budget of 24.7M samples, direct PPO scored 10.63 goals, with a minimum of 9.70, in a comparison with one training run per method. Changing only the CPU teacher seed produced two more students scoring 8.46 and 11.78 goals. The sample standard deviation across the three was 1.67, and the weakest student scored 7.55 on its lowest evaluation seed. [evaluation audit](evaluations/research_20261110/p3_history_control_disjoint_audit.json) · [teacher-seed data](evaluations/research_20261110/p3_cpu_teacher_seed_variation.json)

**RMA v2 and its variants.** The GPU teacher changed both the simulator and the training budget. I selected v2 because its evaluation interval had the higher lower bound. It still dropped the ball in 53% of public heavy-ball episodes and 47% of slippery-ball episodes. To replace it, a variant had to match or exceed its five-seed mean and minimum, with no public scenario more than 1.5 goals lower. Each variant missed at least one criterion.

1. **Variation across training seeds.** The three DAgger seeds had a sample standard deviation of 0.56 goals. Under the prespecified rule, the clipped-label pair had to exceed 18.255 goals (the mean plus one standard deviation) to justify further DAgger training. [protocol](evaluations/research_20261110/p3_clipped_pair_protocol.json)
2. **Clipping the training labels weakened the applied commands.** The environment clips actions to [−1, 1], but 97.95% of the teacher's raw outputs on 2,048 states lay outside ±1. Its applied commands therefore usually saturated in one direction or the other. The raw-label student's mean applied command magnitude was 0.990, compared with 0.345 for the clipped-label student. A plausible explanation is that squared-error regression averages opposing ±1 labels toward zero when the direction is ambiguous. The weaker commands are consistent with the ball sinking in the hand. [analysis](evaluations/research_20261110/p3_clipped_failure_analysis.md)
3. **The student's estimate barely tracked the teacher's encoding.** On v2, the mean squared error for the student's 8-D prediction was 0.579, compared with 0.574 for a constant prediction. With half the P3 points assigned to hidden scenarios outside the training range, I next asked how much the teacher's own controller benefited from knowing the physics. [check](evaluations/research_20261110/p3_latent_validation_273.json)

### 4.3 Does the controller actually use the physics?

I ran the same v2 teacher on the same 64 episodes at each of six training-range boundaries, first with true physics values and then with nominal values (1, 1, 0, 0, 0, 1). I set a threshold of 1 extra goal per episode on average to justify a temporal convolution encoder with about 50 steps of history. Below that threshold, I would train an asymmetric actor–critic on two seeds, with seed 1 designated in advance.

| Condition (training range) | True values | Nominal values | Difference |
|---|---:|---:|---:|
| heavy (mass 1.5) | 21.23 | 20.63 | +0.61 |
| light (mass 0.5) | 25.63 | 24.16 | +1.47 |
| slippery (friction 0.6) | 20.22 | 22.38 | −2.16 |
| weak motors (gain 0.7) | 20.48 | 21.27 | −0.78 |
| heavy + slippery | 19.42 | 17.03 | +2.39 |
| heavy + weak motors | 14.91 | 11.19 | +3.72 |

*RMA v2 teacher, goals per episode, official CPU evaluator, seed 0, the same 64 episodes per row. [Intervention data](evaluations/research_20261110/p3_training_range_diagnostic_305.json)*

The true parameters gained **+0.88 goals per episode** on average, below my threshold for training another estimator. The largest gain came with a heavy ball and weak motors, where the drop rate halved (36% vs 72%). With low friction alone, the teacher scored lower when given the true values. I proceeded with the asymmetric actor–critic.

![Figure 12](figures/charts/chart_p3_rma.png)

*Figure 12. Panel (a) compares the RMA v1 and v2 teachers on `in_range` and their students across five evaluation seeds. Panel (b) shows the difference in goals when the same teacher receives the true or nominal physics values on the same 64 episodes per condition. The difference changes sign across conditions and is small on average.*

### 4.4 The submitted approach: asymmetric PPO

I trained the actor to choose actions from recent motion while giving the critic the sampled physics parameters, following Peng et al.'s omniscient-critic design. This extends the CPU history-only control from Section 4.2 to the RMA v2 teacher's training budget.

- **Actor used for grading.** The actor receives the same 354-value input as the RMA student. Each action changes the PD joint target by a fixed step, so ten target frames expose up to nine past changes in the applied joint targets, giving the actor a history of the commands that drove the hand, as slide 10 asks. A 256-128 ELU MLP maps this input to commands.
- **Training-time critic.** The critic receives the actor input plus the six sampled physics values, for a total of 360 dimensions.
- **Training.** Each of two training seeds used the packaged reward and physics drawn from the training ranges, with 4096 environments × 24 steps × 1000 iterations = 98.3M samples. I used the final checkpoint as specified before training. The training curve in Figure 4 peaks at about 91M samples. [config](configs/research/p3_v3_asymmetric.yaml)

### 4.5 Results on the public scenarios

On evaluation seed 0 the submitted policy tied RMA v2 on the graded cell and exceeded its eight-scenario mean. The largest gains came on heavy and slippery balls.

![Figure 13](figures/fig4_p3_public.png)

*Figure 13. Mean goals per episode on the public P3 scenarios, using evaluation seed 0 and 64 episodes per scenario. The submitted policy and RMA tie on the graded scenario, labelled “standard”. Heavy and slippery balls show the largest gains for the submitted policy. [Gate data](evaluations/research_20261110/p3_v3_public_gate_316.json)*

| Scenario | RMA v2 | Asym. PPO seed 1 (submitted) | Asym. PPO seed 2 |
|---|---:|---:|---:|
| standard (graded) | 17.44 / 36% | 17.44 / 44% | 18.08 / 39% |
| in_range | 24.58 / 13% | 24.14 / 19% | 23.41 / 23% |
| light (mass ×0.3–0.5) | 25.39 / 14% | 24.41 / 19% | 27.69 / 9% |
| heavy (mass ×1.5–2.0) | 13.72 / 53% | **16.97** / 48% | 15.55 / 55% |
| slippery (friction ×0.4–0.6) | 15.53 / 47% | **18.98** / 47% | 17.70 / 45% |
| sticky (friction ×1.4–1.8) | 25.83 / 6% | 26.19 / 14% | 25.22 / 17% |
| off_center (COM up to 0.02 m per axis) | 20.56 / 25% | 19.34 / 33% | 19.08 / 34% |
| weak_motor (gain ×0.5–0.7) | 17.94 / 25% | 17.53 / 28% | 18.77 / 14% |
| strong_motor (gain ×1.3–1.6) | 23.34 / 31% | 24.11 / 34% | 24.59 / 25% |
| **Mean of 8 public scenarios** | 20.86 / 27% | 21.46 / 30% | 21.50 / 28% |

*Goals per episode / drop rate, official evaluator, seed 0, 64 episodes per scenario. Some draws in `off_center` lie within the training range.*

The two training runs met my criteria for proceeding to Section 4.6. Their public-scenario mean (21.48) exceeded RMA v2's. Every scenario retained at least 80% of v2's score, and both graded scores exceeded 9.6 goals. On training seed 1 the heavy and slippery scenarios gained +3.25 and +3.45 goals, respectively, although the overall drop rate was slightly higher. After freezing the policy, I evaluated it once on reserved seeds 500–900. It averaged 1.6 fewer goals than on grading seed 0. [acceptance data](evaluations/final_acceptance_20261112/summary.json)

**Comparison with a current-frame policy.** I trained the same recipe with an actor that sees only the current frame. Both versions used the same reward, physics ranges and critic, with comparable budgets of 98.3M–98.4M samples. For each version, I evaluated four training seeds on evaluation seeds 0, 100 and 200. [config](configs/research/p3_noadapt_asym.yaml)

| Scenario | No adaptation (current frame) | Submitted recipe (10 frames) |
|---|---:|---:|
| standard (graded) | 16.10 / 52% | 17.67 / 40% |
| light | 25.17 / 21% | 24.94 / 16% |
| heavy | 12.22 / 67% | 16.45 / 47% |
| slippery | 15.51 / 58% | 17.18 / 49% |
| **Mean of 8 public scenarios** | 19.49 / 40% | 20.82 / 30% |

*Goals per episode / drop rate, mean of four training seeds × three evaluation seeds, 64 episodes each. Two runs were resumed from their own checkpoints and used one extra rollout batch (98.4M against 98.3M samples). Other scenarios are in the [per-run data](evaluations/report_sources/p3_no_adaptation_4seeds.json).*

![Figure 13a](figures/p3/chart_p3_no_adaptation.png)

*Figure 13a. Each of the four pairs compares the same training seed's 8-scenario mean for a current-frame actor and a history-based actor (evaluation seeds 0, 100, 200). The axis labels give the paired mean difference and its 95% t-interval with 3 degrees of freedom. Individual seeds differ in both the size and direction of the goal advantage. [Script](scripts/report_figures/make_p3_figures.py)*

The first two training seeds gave opposite rankings. Before testing seeds 3 and 4, I required the 95% paired t-interval for the 8-scenario mean to exclude zero for a directional conclusion. The history-based actor reached more goals on three of four seeds (paired differences −0.62, +0.57, +2.12 and +3.24 goals, interval −1.38 to +4.03). It dropped less often on three seeds and tied on one (mean difference −10.3 percentage points, interval −22.4 to +1.8). Both intervals included zero. Across runs, history reduced drops in every scenario and increased goals in all except the light-ball scenario. The largest gain coincided with the weakest current-frame run (17.22 goals on seed 4).

### 4.6 Choosing between finished candidates on extreme conditions

Asymmetric PPO led on the original extreme-scenario schedule, while RMA v2 led on both additional schedules. The policies differed consistently on the very heavy ball and on the light, slippery ball with weak motors.

**Scenarios and references.** Following README §5, I constructed 16 scenarios that fix individual properties at held-out extremes while sampling the remaining properties from the held-out range, or combine several extremes. The suite contains six single extremes, four of the eight centre-of-mass corners at ±0.02 m, and six combinations, ending with every property at its unfavourable extreme. Each scenario has its own evaluation seed (1000, 1100, …, 2500) and uses 64 official CPU episodes per policy. For the lower reference (`ignores`), I used packaged P3 PPO at its default budget (9.8M samples, 5.06 goals on the graded cell). For the upper reference (`reads`), I used the RMA v2 teacher with the true physics. The low scores of `ignores` bring many normalised scores to the upper clip of 1. I omit `heavy_slippery_weak` and `heavy_corner_weak` from the normalised mean because `reads` scored at or below `ignores` in those scenarios. [definitions](evaluations/p3_stress_v1/scenarios.yaml) · [suite notes](evaluations/p3_stress_v1/README.md)

**Use of the scenarios.** As permitted by the TA, I used the custom scenarios only to evaluate fully trained candidates and choose between them. Here I compared RMA v2 with asymmetric PPO. Section 4.9 compares `long` and `aux` with the asymmetric PPO model. For each candidate, I fixed the training seed and acceptance rule in advance and scored the finished model once for selection. RMA v2 had already been selected on in-range and public results before the scenarios were constructed. The submitted asymmetric PPO policy was trained from scratch with the packaged reward. Evaluation runs in the separate `student/stress_eval.py` script, with isolation checked by `tests/test_training_stress_isolation.py`. [selection record](evaluations/research_20261110/README.md)

I specified that asymmetric PPO seed 1 would replace RMA v2 only if its mean normalised score was higher.

![Figure 14](figures/fig5_p3_stress.png)

*Figure 14. Normalised scores for the 14 custom extreme scenarios with ordered reference scores on the original seed schedule, using 64 episodes per policy per scenario. The other two scenarios are omitted from this mean. Asymmetric PPO leads on `mass_high`, while RMA leads on `friction_low` and `light_slippery_weak`.*

| Scenario (pinned values) | ignores | reads | RMA v2 | Asym. PPO (v3) |
|---|---:|---:|---:|---:|
| in_range (public, seed 0) | — | — | 24.58 / 13% | 24.14 / 19% |
| mass_high (2.0) | 3.53 / 59% | 10.59 / 70% | 5.94 / 84% | **10.55** / 81% |
| friction_low (0.4) | 4.31 / 70% | 10.67 / 62% | **10.98** / 72% | 9.23 / 77% |
| gain_high (1.6) | 3.77 / 73% | 15.14 / 59% | 12.92 / 61% | **15.62** / 67% |
| com_corner_6 (+, +, −) | 4.52 / 56% | 15.19 / 41% | 14.00 / 52% | **17.81** / 48% |
| heavy_slippery_weak | 1.77 / 66% | 1.55 / 97% | 1.23 / 100% | 2.03 / 98% |
| light_slippery_weak | 4.47 / 53% | 15.50 / 20% | **14.69** / 28% | 11.70 / 41% |
| all_extremes_heavy | 0.80 / 73% | 1.02 / 81% | 0.89 / 91% | 0.89 / 95% |
| **Mean of 16** | | | 10.43 / 62% | 11.37 / 64% |

*Goals per episode and drop rate on the original seed schedule. The public `in_range` row (Section 4.5) shows the two candidate policies for context. The normalised mean covers the custom scenarios where the physics-informed reference outscored the reference without physics inputs. The [per-scenario data](evaluations/research_20261110/p3_v3_stress_comparison_316.json) give results for the other nine scenarios.*

On the original schedule, asymmetric PPO averaged **0.900** in normalised score against RMA v2's **0.827**. It led on very heavy balls, strong motors and centre-of-mass corners. RMA led at very low friction and on a light, slippery ball with weak motors. Both policies scored similarly on `in_range`, and even the teacher struggled under combined heavy extremes. Based on the public results and this comparison, I submitted asymmetric PPO seed 1. A clean checkout reproduced its grade. [clean grade](evaluations/research_20261110/p3_v3_clean_cpu_grade_316.json)

**Replication across evaluation seeds.** At the TA's request, I tested whether the ranking held across seed schedules. After freezing the submission, I followed a prespecified replication plan and ran the same four policies on two additional schedules, adding 10,000 and 20,000 to the original seeds for scenarios with ordered references on the first schedule (7,168 episodes in total). Thirteen scenarios had ordered references on all three schedules. [per-scenario results](evaluations/p3_stress_multiseed/README.md)

| Seed schedule (13 scenarios) | v3 | RMA v2 | v3 − RMA v2 |
|---|---:|---:|---:|
| Original | 0.936 | 0.857 | +0.079 |
| Original + 10,000 | 0.895 | 0.910 | −0.016 |
| Original + 20,000 | 0.917 | 0.925 | −0.008 |
| Both new schedules pooled | 0.913 | 0.939 | −0.026 |

![Figure 14a](figures/p3/chart_p3_seed_schedules.png)

*Figure 14a. v3 minus RMA v2 in normalised score, per scenario, under the three seed schedules, 64 episodes per policy, scenario and schedule. Only the heavy ball (v3 ahead) and the light, slippery ball with weak motors (RMA ahead) keep a sizable gap in all three. [Data](evaluations/p3_stress_multiseed/replication_summary.json) · [Script](scripts/report_figures/make_p3_figures.py)*

On the very heavy ball, v3 led RMA v2 on every schedule (0.99 / 0.99 / 1.00 vs 0.34 / 0.73 / 0.75). On the light, slippery ball with weak motors, RMA v2 consistently led v3 (0.93 / 0.93 / 0.91 vs 0.66 / 0.62 / 0.63). Other differences were small or changed sign. Even for a fixed v3 policy, the two new schedules gave very-low-friction scores of 0.60 and 0.90. The persistent heavy-ball advantage and the public results supported my choice of v3.

### 4.7 What the policy handles well and what it does not

Relative to `in_range` (24.14 goals), the largest losses were on heavy balls (16.97) and weak motors (17.53). Low friction also lowered the score, to 18.98 goals against 15.53 for RMA v2. Its performance at the extremes depended on which properties changed together.

| Condition | Submitted policy |
|---|---|
| Public: light ball, high friction, strong motors | Near the in-range level (24–26 goals against 24.1). |
| Public: weak motors; off-centre mass | 17.5 and 19.3 goals (off-centre slightly below RMA's 20.6). |
| Public: heavy ball; low friction | 17.0 and 19.0 goals; about half the episodes end in a drop. |
| Custom: very heavy ball (mass 2.0) | Normalised score 0.99–1.00 on all three schedules, level with the physics-reading teacher. |
| Custom: light + slippery + weak motors | Below RMA on all three schedules (11.70 against 14.69 goals originally). |
| Custom: heavy + slippery + weak motors | 2.0 goals (RMA: 1.2), with a drop in 98% of episodes. |

![P3 demo](figures/demo/p3_adapt_ball.gif)

*The submitted P3 policy turns the ball toward successive automatic goals over 200 control steps on `adapt/yaw_absolute/ball`. The clip uses `models/p3_asym_v3.pt` from run `p3g_v3_asym305_s1`, iteration 999. The official CPU score for this checkpoint is recorded in [p3_v3_clean_cpu_grade_316.json](evaluations/research_20261110/p3_v3_clean_cpu_grade_316.json).*

![P3 failure](figures/p3/p3_v3_failure_seed0.gif)

*A failure of the same policy on the graded cell (official seed 0, round 0, environment 10). After two goals, the first at step 15, the ball sinks from 0.137 m to 0.126 m in the palm and drops at step 60. The replay reproduces all 64 official episode records exactly. [Trace](evaluations/research_20261110/p3_v3_yaw_s1_failure_310.json) · [MP4](evaluations/research_20261110/p3_v3_yaw_s1_failure_310.mp4)*

### 4.8 What the policy actually infers about the physics

I tested the frozen submitted actor and RMA v2 in CPU MuJoCo. The probes and behavioural interventions used training-range rollouts and the official public scenarios. [Probe report](evaluations/research_20261110/representation_probe_349.md) · [Follow-up](evaluations/research_20261110/representation_probe_followup_352.md)

**1. Which physics parameters can be recovered from the actor?** I trained linear probes on steps ≥ 20 and small MLP probes on all steps to predict the six sampled values from actor activations. I tested both on held-out episodes from step 20 onward. The probe report also includes the second hidden layer. Mass and motor gain were weakly predictable near the input and less so at the final layer. Friction and centre of mass were hard to recover even from RMA's explicit estimate. Outside the training range, predictions tended toward the training mean. For `light` and `heavy`, the true mass scales were 0.40 and 1.71, but the last-layer probe predicted 0.92 and 1.05.

| Features | Probe | Mass R² | Friction R² | COM x / y / z R² | Gain R² |
|---|---|---:|---:|---:|---:|
| v3 actor, last hidden layer (128) | linear | 0.04 | 0.01 | −0.02 / −0.00 / −0.02 | 0.02 |
| v3 actor, input (354) | small MLP | 0.11 | −0.02 | −0.07 / 0.04 / −0.05 | 0.25 |
| v3 actor, first hidden layer | small MLP | 0.14 | 0.00 | −0.07 / −0.03 / −0.07 | 0.18 |
| RMA v2, 8-D estimated context | linear | 0.16 | 0.00 | 0.00 / −0.01 / 0.01 | 0.18 |

**2. How quickly do commands respond to a change in mass?** Paired episodes began from the same observation with different ball masses (0.5 vs 1.5). Their first actions were identical. The root-mean-square difference in applied commands then grew to 0.32 at step 5, 0.61 at step 10 and 1.02 at step 20. Even a ±2% change produced differences of 0.08, 0.35 and 0.86. The actor thus responds to the motion it observes as trajectories diverge. Across episodes, however, the mean absolute clipped command remained about 0.99 in every quartile of every parameter. Its mean step-to-step change was 0.405 for the heaviest quarter of balls and 0.403 for the lightest.

**3. How much does the trained actor rely on its history?** I held the current frame and goal fixed while replacing the preceding frames. Repeating the current frame reduced goals in all eight scenarios, by 57% on average for v3 and 53% for RMA v2. Frames from another episode reduced scores further, even within the same scenario. This tests how much a trained policy relies on consistent recent motion. The separate comparison that trained single-frame actors from scratch gave a smaller difference (19.49 vs 20.82 goals in Section 4.5).

| History given to the actor | v3: goals / drop, mean of 8 public scenarios | RMA v2 |
|---|---:|---:|
| original history | 21.46 / 30% | 20.86 / 27% |
| current frame repeated ten times | 9.22 / 74% | 9.76 / 67% |
| nine frames from another episode, same scenario | 2.83 / 99% | 3.08 / 98% |
| nine frames from a different scenario | 2.71 / 99% | 3.38 / 98% |

![Figure 15](figures/charts/chart_p3_probe.png)

*Figure 15. Panel (a) gives probe R² for each physics parameter on held-out episodes. Negative values share the colour for 0. Mass and motor gain leave weak signals, while friction and centre of mass are difficult to recover. Panel (b) shows goals under each history replacement. Both policies score highest with the true history and lowest with frames drawn from another episode.*

**Interpretation.** The actor uses recent hand and ball motion to adjust its commands within a few steps. Across the trajectories each policy collected, both probe families recovered little information about the underlying physics. Together with the teacher intervention in Section 4.3, the results support adaptation through history-dependent feedback.

### 4.9 Trying for a higher hidden-scenario score

I retained v3 after comparing three successors against two criteria set in advance. Two improved the public mean but lost too much on individual extreme scenarios. The third fell below the public criterion.

**Check 1, public scenarios.** Across both training seeds, the 8-scenario mean had to exceed v3's 21.48, each scenario had to retain at least 90% of v3's score, and each graded score had to reach 9.6.

**Check 2, extreme scenarios.** I evaluated the finished candidate once on training seed 1. Its mean over the 14 usable scenarios had to exceed v3's 0.900, with no individual scenario falling by more than 0.15.

| Candidate | Change from v3 | Public mean / lowest share of v3 / graded scores | Extreme mean / largest scenario losses | Decision |
|---|---|---|---|---|
| `long` | continued to about iteration 3000 (about 295M samples) | 25.53; 114.8%; 21.38, 20.16 | 0.912; com_corner_5 −0.24, all extremes −0.43 | fails check 2 |
| `aux` | `long` plus a head predicting the six physics values (weight 0.1) | 23.59; 106.7%; 17.70, 19.05 | 0.863; mass_high −0.39, all extremes −0.29 | fails check 2 |
| γ = 0.995 | v3 trained from scratch with discount 0.995 | 16.55 / every scenario below 90% / 12.70, 15.83 | Stopped after public evaluation | Failed check 1 |

*Public: official evaluator, seed 0, 64 episodes per scenario. [`long` and `aux` files](evaluations/report_sources_20261114/README.md#p3_long_aux_candidates-section-49-candidates-long-and-aux) · [γ = 0.995 seed 1](evaluations/research_20261110/p3g_v3_gamma995_s1_public_seed0.json) · [seed 2](evaluations/research_20261110/p3g_v3_gamma995_s2_public_seed0.json)*

**Extended training (`long`).** Continuing the same run raised the extreme-scenario mean. However, the score for one centre-of-mass corner fell from 1.00 to 0.76 and the all-heavy score fell from 0.43 to 0.00. These individual losses exceeded the allowable margin for replacing v3.

**Auxiliary physics prediction (`aux`).** Before fitting the probes in Section 4.8, I set R² < 0.5 for mass or friction at v3's last hidden layer as the trigger for testing an auxiliary loss. The linear probe met that condition. The auxiliary head predicted the critic's six physics values with its loss weight fixed before training. The deployed actor used its usual observations. The very-heavy-ball score fell from 0.99 to 0.60 and the all-heavy score from 0.43 to 0.14. [probe report](evaluations/research_20261110/representation_probe_349.md) · [config](configs/research/p3_v4_physics_aux.yaml) · [code](src/hw2_dexhand/student/physics_aux_ppo.py)

**Longer discount horizon (γ = 0.995).** I tested the change that had improved P2 (Section 3.8), with a prespecified second check pooling the three seed schedules. Both training seeds scored below the public criterion, so the comparison ended at the first check.

**Selection margin.** I made the decision on the prespecified evaluation. On some scenarios v3's own score varied by up to 0.30 across schedules, while the replacement rule used the paired difference on a single schedule. The `aux` loss on the very heavy ball exceeded v3's observed range there (0.99–1.00, near the upper clip). The `long` result on the all-heavy case is sensitive to normalisation because the two reference scores differ by only 0.22 goals.

![Figure 16](figures/charts/chart_p3_candidates.png)

*Figure 16. Extended training (`long`) and auxiliary physics prediction (`aux`) compared with v3. Panel (a) gives the two-seed public mean in each scenario as a percentage of v3's score. Both candidates exceed 90% everywhere. Panel (b) shows each candidate's normalised score minus v3's on extreme scenarios for training seed 1. Each candidate falls below the allowable −0.15 difference in at least one scenario.*

### 4.10 Conclusions for Problem 3

- **Submitted policy.** Asymmetric PPO seed 1 (`models/p3_asym_v3.pt`) scored 17.44 on the public graded cell and averaged 15.82 on reserved seeds.
- **Value of explicit estimation.** The RMA teacher gained +0.88 goals on average from the true physics parameters. A single-stage policy with the same actor input as the RMA student scored higher across the public scenarios (two-seed mean 21.48 vs 20.86).
- **Extreme conditions.** Asymmetric PPO consistently handled very heavy balls better, while RMA consistently handled light, slippery balls with weak motors better. The overall ranking changed across three seed schedules, and combining adverse conditions with a heavy ball defeated every policy.
- **Adaptation mechanism.** The submitted actor relies on consistent recent motion and adjusts its commands through feedback. The probes recovered little information about individual physics parameters.
- **Scope of the comparison.** I used local reference policies for the extreme scenarios. The course uses its own scenarios and references for the official hidden score. Each candidate comparison used one or two training seeds.

## 5. Failure modes

Drops were the most common failure across all three problems. Holding the object for an entire episode without reaching a goal was common early in training, but occurred in only 12 of 960 reserved-seed episodes for the submitted P1 policies. The clips at the end of this chapter show how the grasps failed.

### 5.1 Holds the object without rotating it

- **Why it happens.** The dense orientation reward pays at every step, even when the object stays still. This can make holding a reachable pose rewarding, as in the early runs.
- **Diagnosis.** Official goal counts and replays distinguish a slow turn from a successful one. The submitted cube policy lasted 309 steps without a goal. Over its final 60 steps, the orientation error fell from 1.80 to 1.46 rad, still above the 0.4 rad tolerance. [review](evaluations/research_20261110/p1_cube_v2_video_review.md)
- **What I tried.** I added the progress reward and asymmetric critic in Section 2.3, then tested the grasp and PPO changes in Section 2.4. The combined recipe raised the SO(3) cylinder score from 3.00 to 4.50 goals. On the yaw cylinder, training-seed variation exceeded the effect of progress alone.
- **Frequency.** On reserved seeds, 4 ball, 7 cube and 1 cylinder episodes lasted until timeout without a goal, out of 320 per object. [evaluations](evaluations/final_acceptance_20261112/)

### 5.2 Drops the object

- **Why it happens.** The hand can lose its grasp during a large rotation or while repositioning its fingers. The cylinder was particularly sensitive to the training setup. After training without `noslip`, fine-tuning in official CPU physics halved its drops. The fine-tune also changed the learning rate, entropy coefficient and batch size, so the result measures their combined effect.
- **Diagnosis.** I examined object height in the steps leading up to each drop. Cylinder v2 tilted and sank from 0.127 m to 0.112 m before falling at step 151. In a ball episode replayed from the same start, v3 dropped the ball at step 79, whereas v2 reached 17 goals. [trace](evaluations/research_20261110/cylinder_v2_failure_seed0/trace_summary.json) · [review](evaluations/research_20261110/p1_ball_v3_video_review_253.md)
- **What I tried.** The Round 2 combination, which included drop and action-rate penalties, reduced cylinder drops from 63% to 35%. Fine-tuning in the official CPU simulator later reduced drops from 162 to 80 per 320 episodes (Figure 6).
- **Remaining failures.** On reserved seeds, the submitted P1 policies dropped the ball in 3% of episodes, the cube in 25% and the cylinder in 21%. On one validation set the v3 ball policy reached more goals than v2 but dropped more often (29 vs 21 drops in 320 episodes).

### 5.3 Works on one object but fails on others

- **Why it happens.** One network must control three shapes with different contact dynamics. Its joint and position history contains few cues to object identity early in an episode, when the probe in Section 3.7 found the shapes hardest to distinguish.
- **Diagnosis.** I identified the weakest object separately on each evaluation seed. In the P2 v1 clip, the cube tipped toward the edge of the palm after a goal switch and fell at step 100. A packaged-baseline episode also lost the cube while the goal stayed fixed. [trace](evaluations/research_20261110/p2_v1_cube_failure_seed0/trace_summary.json) · [review](evaluations/research_20261110/p2_baseline1024_cube_review_250.md)
- **What I tried.** After testing more elaborate actors, I increased the training budget (Sections 3.2–3.3). Adding an object-aware critic and object-weighted updates raised the worst-object score from 11.08 goals to 12.38. Increasing the discount factor raised it to 14.53 (Section 3.8).
- **Remaining differences.** The submitted v5 policy averages 23.45 goals on the ball, 14.55 on the cube and 15.66 on the cylinder.

### 5.4 Degrades under unseen physics

- **Why it happens.** Heavy or slippery balls may require different grip strength and timing. In Section 4.8, probe predictions for out-of-range parameters tended toward the training mean.
- **Diagnosis.** RMA v2 dropped the ball in 53% of public heavy-ball episodes and 47% of slippery-ball episodes (Figure 13). Giving its teacher the true parameters gained only +0.88 goals on average (Section 4.3). I also tested extreme conditions on three seed schedules (Figures 14 and 14a). In the RMA v2 very-heavy-ball clip (mass 2.0), the ball fell at step 57. [result](evaluations/p3_stress_v1/video_v2_mass_high/result.json)
- **What I tried.** Switching from RMA to asymmetric PPO gained more than 3 goals on each of the public heavy and slippery scenarios. In the very-heavy-ball scenario, the normalised score rose from 0.34 to 0.99 on the original schedule, and asymmetric PPO led on all three schedules.
- **Remaining failures.** RMA retained the advantage with a light, slippery ball and weak motors (Section 4.6). Combined heavy extremes yielded 0.9–2.1 goals and 95–98% drops. Even the teacher with access to the physics reached only 1.0–1.6 goals. On the graded cell, the submitted policy dropped the ball in 44% of seed-0 episodes (Section 4.7).

### 5.5 Training reward rises without task success

- **Why it happens.** A policy can collect reward from an added term without turning the object to its goal.
- **Diagnosis.** I scored each run with `hw2 eval`. Adding the P1 reward terms to P2 raised training return from −3.6 to 9.9 while the worst-object score fell to 0.87 goals from 11.08. Testing each term separately traced the failure to the action-rate penalty. The applied command changed less between steps, and the policy dropped the object in 955 of 960 episodes (Section 3.4, Figure 9). [ablation table](evaluations/research_20261110/p2_reward_ablation_m700_363.md)
- **What I tried.** I kept the packaged reward for P2 and the submitted P3 model. For model selection I evaluated reward changes by the official goal count.
- **Remaining limitation.** Even with the packaged reward, pooled training scores can hide a regression on the weakest object, so I selected models by per-object CPU evaluations (Section 3.8).

### 5.6 Failure clips

Before viewing the clips, I chose the first official CPU failure lasting at least 40 steps, or 200 steps for the long cube episode. Each replay matched all 64 episode records in its evaluation run. The clips show the final steps before each drop.

![Turns slowly without reaching a goal](figures/failures/p1_cube_v2_no_progress.gif)

*Turns slowly without reaching a goal. Submitted P1 cube (`models/p1_cube_v2.pt`), seed 0, round 0, env 12, steps 249–308 (the final 60 steps): the cube lasts 309 steps without reaching a goal, then drops. Over these steps the error falls from 1.80 to 1.46 rad, still above the 0.4 rad tolerance. [MP4](evaluations/research_20261110/p1_cube_v2_late_failure/failure.mp4)*

![Drops the object](evaluations/research_20261110/cylinder_v2_failure_seed0/failure.gif)

*Cylinder v2, the GPU-trained parent of the submitted model, on seed 0, round 0, environment 1. After three goals, the cylinder tilts in the hand and falls at step 151. [MP4](evaluations/research_20261110/cylinder_v2_failure_seed0/failure.mp4)*

![Works on one object, fails on others](evaluations/research_20261110/p2_v1_cube_failure_seed0/failure.gif)

*P2 v1 on the cube, seed 0, round 0, environment 13. The policy reaches two goals before the cube tips over the palm edge at step 100. [MP4](evaluations/research_20261110/p2_v1_cube_failure_seed0/failure.mp4)*

![Degrades under unseen physics](evaluations/p3_stress_v1/video_v2_mass_high/failure.gif)

*RMA v2 in the custom very-heavy-ball scenario (mass 2.0), round 0, environment 4. After two goals, the ball drops at step 57. Across this scenario, RMA v2 dropped the ball in 84% of episodes and v3 in 81%, with mean goal counts of 5.94 and 10.55, respectively. [MP4](evaluations/p3_stress_v1/video_v2_mass_high/failure.mp4)*

The submitted P3 policy's failure on the graded cell is in Section 4.7 ([MP4](evaluations/research_20261110/p3_v3_yaw_s1_failure_310.mp4)). Reviews of other clips: [P1 ball](evaluations/research_20261110/p1_ball_v3_video_review_253.md), [P1 cube](evaluations/research_20261110/p1_cube_v2_video_review.md), [P2 cube](evaluations/research_20261110/p2_baseline1024_cube_review_250.md), [P3 RMA DAgger seed 2](evaluations/research_20261110/p3_seed2_video_review.md).

## 6. Advanced challenge: imitation learning

I tried two forms of imitation learning. With simulated experts, I could ask for an action label even when the student had steered the hand into an unfamiliar grasp. With video of my own hand, I could reconstruct how the fingers and ball moved. I tested whether those states could help PPO through its starting grasps or its reward.

| Method | Demonstration data | Comparison with PPO | Sections |
|---|---|---|---|
| Part A. BC, DAgger, PPO fine-tuning with and without a demonstration loss, three-expert distillation, and observation-only BCO | Demonstrations from the PPO experts trained for Problem 1 | On the ball, DAgger scored about as well as its expert and far above PPO trained from scratch on the student's budget. The multi-object student outscored PPO on the worst-object metric, then lost ground with PPO fine-tuning. | 6.1–6.6 |
| Part B. Human starting grasps (H1) and a GAIL-style discriminator reward (H2) | Synchronized views of my hand turning a marked ball, reconstructed in 3-D and retargeted to the Allegro hand | The score differences between H1 and standard PPO fell within training-seed variation. The logged H2 bonus faded once the discriminator separated human motion from policy motion. | 6.7 |

**Part A. Learning from simulated experts**

### 6.1 Question and setup

I counted both the new samples needed to train a student and the total cost including expert training. This distinction matters when an existing expert can be reused, especially in P2, where the student has fewer inputs.

- **Task and score.** I evaluated policies on `so3_absolute/ball` with the official CPU evaluator (`hw2 eval`).
- **Expert.** I used the same frozen PPO policy, `p1_ball_v2`, throughout Sections 6.3–6.4. It trained on 147,456,000 samples, averaged 14.58 goals per episode, and dropped the ball in 6.6% of episodes. The submitted ball policy was v3.
- **Student.** The student was a randomly initialized multilayer perceptron (1024-512-256) with the same 115-dimensional observation and 16-dimensional action as the expert. I minimized mean squared error against the expert's actions using Adam with a learning rate of 3×10⁻⁴ and a batch size of 1024. I selected the checkpoint with the lowest loss on the 20% of episodes held out for validation.
- **Behavioral cloning (BC) and DAgger.** For BC, I collected 65,536 samples from the expert in the CPU simulator (32 environments × 2,048 steps) and trained on that fixed dataset for 100 epochs. In DAgger ([Ross et al., 2011](https://proceedings.mlr.press/v15/ross11a.html)), the expert also labels states the student visits. I collected 8 rounds × 256 steps × 32 environments (65,536 samples). In round *r*, the expert supplied the executed action with probability 1 − r/7. After each round, I retrained the student for 30 epochs on all samples collected so far. The 4× runs used 1,024 steps per round (262,144 samples).
- **Action labels.** The environment clips each action component to [−1, 1]. In 8,192 samples from the v1 pilot (Section 6.2), 92% of the expert's raw action components lay outside this range, and their median absolute value was 8.1. I tested both the expert's raw outputs and the clipped commands as training labels. [diagnostic](evaluations/research_20261110/il_bc_65536_action_diagnostic.json)
- **Fine-tuning (6.4).** I ran PPO in MuJoCo Warp (Section 1) and tested a decaying demonstration loss based on DAPG ([Rajeswaran et al., 2018](https://arxiv.org/abs/1709.10087)). I used squared error against the expert actions in place of the original log-likelihood term.
- **Implementation.** [`distill.py`](src/hw2_dexhand/student/distill.py), [`multi_dagger.py`](src/hw2_dexhand/student/multi_dagger.py), [`warm_ppo.py`](src/hw2_dexhand/student/warm_ppo.py), [`demo_ppo.py`](src/hw2_dexhand/student/demo_ppo.py), [`bco.py`](src/hw2_dexhand/student/bco.py), and [`multi_capacity.py`](src/hw2_dexhand/student/multi_capacity.py) implement the experiments. [`advanced_il.md`](src/hw2_dexhand/student/advanced_il.md) gives the design and reproduction commands.

### 6.2 Pilot results and evaluation design

A pilot with the weaker v1 expert showed that the student ranking could reverse when I changed the evaluation seed.

The v1 expert averaged 9.88 goals after 36.9M training samples. Each pilot student used a 256-128 network and 65,536 new samples. On evaluation seed 0, raw-label DAgger and clipped-label BC both outscored raw-label BC. On seed 17, raw-label BC outscored both. The table shows the effect of changing the training seed as well. [statistics](evaluations/research_20261110/il_dagger_vs_bc_65536_statistics.json)

| Pilot method (v1) | First training seed, evaluation seed 0 | First training seed, evaluation seed 17 | Second training seed, evaluation seeds 0 / 17 |
|---|---:|---:|---:|
| BC, raw | 6.47 (50% drops) | 8.25 | 7.27 / 7.16 |
| BC, clipped | 8.50 (11%) | 7.86 | 7.80 / 8.09 |
| DAgger, raw | 8.47 (27%) | 7.52 | 7.56 / 8.89 |
| DAgger, clipped | 9.19 (12.5%) | — | — |

![Figure 16b](figures/il/fig_il_pilot_reversal.png)

*Figure 16b. Each point shows mean goals over 64 episodes for one training seed in the v1 pilot. Filled markers indicate raw action labels and hollow markers indicate clipped labels. On evaluation seed 17, raw-label BC overtakes both clipped-label BC and raw-label DAgger.*

The evaluator seeds each 16-episode round with the base seed plus the round index. Base seeds 0–4 therefore yielded only 128 distinct episodes among 320 records. I chose base seeds 0, 100, 200, 300 and 400 for the main comparison so that no rounds overlapped. [audit](evaluations/research_20261110/il_dagger_clipped_disjoint_audit.json)

**Main protocol.** Before training the v2 students, I fixed the expert, student architecture, and base budget of 65,536 new samples per method. I trained BC and DAgger with both raw and clipped labels on training seeds 1 and 2. I also specified one clipped-label DAgger run with 4× the data, five non-overlapping evaluation seeds of 64 episodes each, and a rule for selecting the demo checkpoint from the winning method's lower-numbered training seed.

I trained PPO controls from random weights at both budgets, with two seeds each. At 2,048 environments × 32 steps, the budgets allowed one and four PPO updates, respectively. I subsequently added raw-label 4× DAgger on two training seeds. The comparison spans 80 official evaluations (5,120 episodes) and matches new simulator samples across methods. Gradient steps and wall time varied. The v1 and v2 experiments also differed in expert, student architecture, and observation.

### 6.3 Results on the ball

With 262,144 new samples, raw-label DAgger averaged 14.64 goals per episode, close to the expert's 14.58. PPO trained from scratch on the same budget averaged 0.02. At 65,536 samples, DAgger outscored BC with either type of label, and both students scored higher with raw labels. The ranking held on both training seeds.

![Figure 17](figures/fig6_il_ball.png)

*Figure 17. Mean goals per episode on `so3_absolute/ball`. Each method used two training seeds (one for clipped DAgger at 262k), with five evaluation seeds × 64 episodes per training seed. The drop rate appears beneath each method. Student sample counts exclude the 147M samples used to train the expert.*

| Method | New samples | Mean goals (95% interval) | Goals by training seed | Drop rate | Total samples including expert training |
|---|---:|---:|---|---:|---:|
| PPO from scratch | 65,536 | 0.01 (0.01–0.02) | 0.02 / 0.01 | 99% | 65,536 |
| PPO from scratch | 262,144 | 0.02 (0.01–0.03) | 0.02 / 0.03 | 77% | 262,144 |
| BC, raw labels | 65,536 | 12.86 (12.48–13.24) | 12.79 / 12.92 | 21% | 147.5M |
| BC, clipped labels | 65,536 | 11.60 (11.25–11.96) | 11.40 / 11.80 | 18% | 147.5M |
| DAgger, clipped labels | 65,536 | 12.36 (12.01–12.71) | 12.31 / 12.41 | 15% | 147.5M |
| DAgger, raw labels | 65,536 | 13.85 (13.48–14.19) | 13.87 / 13.83 | 11% | 147.5M |
| DAgger, clipped labels (one seed) | 262,144 | 13.85 (13.41–14.28) | 13.85 | 7.5% | 147.7M |
| **DAgger, raw labels** | **262,144** | **14.64 (14.31–14.95)** | 14.61 / 14.66 | **7%** | 147.7M |
| PPO expert | 147,456,000 | 14.58 (14.09–15.00) | 14.58 | 7% | 147.5M |

*I estimated uncertainty from evaluation episodes by resampling whole 16-episode rounds within each run (10,000 draws). The individual training-seed scores show how much the results varied across runs. [Method table](evaluations/research_20261110/ilv2_current_comparison.json) · [raw 262k evaluations](evaluations/report_sources_20261115/il/) · [statistics](evaluations/report_sources_20261115/il/il_ball_statistics_20261115.json)*

| Comparison | Difference in goals | 95% interval |
|---|---:|---:|
| DAgger raw − BC raw, 65k | +1.00 | +0.48 to +1.51 |
| BC raw − BC clipped, 65k | +1.26 | +0.74 to +1.78 |
| DAgger raw − DAgger clipped, 65k | +1.49 | +0.99 to +1.98 |
| DAgger raw 262k − DAgger raw 65k | +0.79 | +0.31 to +1.26 |
| DAgger raw 262k − expert | +0.06 | −0.48 to +0.63 |

**Why clipping can weaken commands.** The expert's output typically lies outside the environment's clipping range, so most clipped labels are ±1. When similar observations carry labels with opposite signs, a squared-error fit averages the ±1 labels toward 0. Averaging raw labels can still leave a command large enough to reach the clipping limit. I saw this difference directly in a P3 distillation run. On the same 2,048 states, the clipped-label student's executed commands averaged 0.35 in magnitude, compared with 0.99 for the raw-label student. On the P3 task, the clipped-label student averaged 0.28 goals. [analysis](evaluations/research_20261110/p3_clipped_failure_analysis.md)

![Figure 17b](figures/il/fig_il_ball_samples.png)

*Figure 17b. Mean goals versus new training samples on a logarithmic scale. Small markers show individual training seeds, large markers show their means, and hollow markers identify clipped labels. The 7.4M PPO control is from Section 6.4.*

![Figure 17c](figures/il/fig_il_ball_drops.png)

*Figure 17c. Fraction of the 320 (or 640) evaluation episodes that ended in a drop. Hollow bars indicate clipped labels, dots show individual training seeds, and black lines give the 95% intervals obtained by resampling whole evaluation rounds.*

**Cost of reusing the expert.** The student's 262,144 samples amount to 0.18% of the expert's training budget. Including expert training brings the total to 147.7M samples. On a shared machine, the expert took 6,006 s of GPU training and a 65k DAgger student took about 2 minutes.

**A drop during a goal change.** The 65k student averaged 95% of the expert's score. In one replayed official episode, it reached 12 goals before dropping the ball at step 311: the error had come close to the 0.4 rad tolerance, the goal then changed, and the ball fell shortly afterwards. [frames](evaluations/research_20261110/ilv2_raw_dag_s1_failure/sheet.png) · [clip](evaluations/research_20261110/ilv2_raw_dag_s1_failure/failure.mp4) · [review](evaluations/research_20261110/ilv2_video_review.md)

### 6.4 Can PPO improve the student further?

Plain PPO lost much of the student's score at the first actor update. Capping the actor's learning rate or adding a decaying demonstration loss kept performance near 14 goals per episode. Every fine-tuned student finished below the expert.

**Experimental design.** The initial runs used the actor and observation normalizer from the 65k raw-label DAgger student and a newly initialized critic. The table identifies later runs that used the 262k student or a longer budget. The standard run used 1024 environments × 24 steps × 300 iterations (7,372,800 new samples), with two training seeds per setting. The initial exploration standard deviation was 0.25, and only the critic was updated during the first 10 iterations. Of the two PPO controls trained from scratch at the same budget, one used the same exploration noise and critic warm-up as the student, and the other used standard PPO settings.

**The first actor update.** I saved every iteration of one run. On evaluation seed 0, the student averaged 13.94 goals after the critic warm-up and 4.05 immediately after the first actor update. Although no weight changed by more than 8.4×10⁻⁴, the mean action on fixed observations changed by 1.33. Across 2,048 fixed observations, replacing only the normalizer gave KL(old‖new) = 4.38 between the action distributions. Replacing the weights and exploration parameters gave 379.31. PPO's training KL is computed within each minibatch. [evaluations and audit](evaluations/report_sources_20261115/il/)

| Training configuration | Mean goals, seed 1 | Mean goals, seed 2 | Drop rate (seed 1 / 2) |
|---|---:|---:|---:|
| PPO from scratch, same noise and warm-up | 0.06 | 0.03 | 9% / 3% |
| PPO from scratch, standard settings | 4.52 | 0.82 | 18% / 42% |
| Warm start, plain PPO | 0.89 | 5.23 | 98% / 73% |
| Warm start, normaliser frozen | 4.02 | 1.39 | 61% / 97% |
| Warm start, normaliser frozen and actor learning rate capped at 3×10⁻⁶ | 14.02 | 13.99 | 12% / 13% |
| Warm start, decaying demonstration loss (65k student) | 13.75 | 13.86 | 14% / 13% |
| Warm start, decaying demonstration loss (262k student) | 14.23 | 14.45 | 9% / 8% |
| Same from the 262k student, 1000 iterations (24.6M samples), decay 0.997 | 14.36 | 14.11 | |
| *Students before fine-tuning (65k / 262k samples)* | *13.87 / 14.61* | *13.83 / 14.66* | |

*Each run used 7.37M new samples unless otherwise indicated. Each score averages five evaluation seeds. [Source](evaluations/research_20261110/il_followup_296.json) · [1000-iteration runs](evaluations/research_20261110/il_followup_300.json)*

Freezing the normalizer alone still produced large performance losses. Capping the actor's learning rate preserved the starting policy's score more closely. For the demonstration-loss runs, each PPO minibatch included 256 DAgger samples. I weighted the squared error between the actor's deterministic outputs and the expert labels by 0.99^j at the j-th iteration that updated the actor, and added the two gradients before clipping.

Each fine-tuned policy that started from a 262k student finished below its own starting score, including the longer runs with slower demonstration-loss decay.

![Figure 17d](evaluations/research_20261110/il_pilot_curves_296.png)

*Figure 17d. Fine-tuning the DAgger student with two training seeds. The curves show scores on evaluation seed 0. The horizontal line gives the expert's mean over five evaluation seeds.*

![Figure 17e](evaluations/research_20261110/il_long_curves_300.png)

*Figure 17e. Demonstration-loss PPO over 1000 iterations, starting from the 262k student. Points show scores on evaluation seed 0 and diamonds show final means over five evaluation seeds. Compare the diamonds with the dashed line marking the student's starting score.*

### 6.5 Three experts into one multi-object student

Could one student learn the ball, cube, and cylinder from separate experts while using only the observations available in P2?

**What the student observes.** The ball v3, cube v2, and cylinder v3 experts each read 115 or 119 inputs. The student receives the 109-dimensional P2 observation, which omits object identity and orientation. In the official CPU simulator, the first 109 entries of each P1 observation match the P2 observation exactly, and the action spaces are identical. I used object identity to select the expert, collected labels in its P1 cell, and gave the student only the shared inputs. [layout check](evaluations/report_sources_20261115/il/advanced_il_feasibility_265.json) · [test description](src/hw2_dexhand/student/advanced_il.md)

The student uses the P2 actor architecture (512-256-128). I trained PPO from scratch with the P2 v3 settings for comparison (147,456,000 samples per training seed, two seeds). Following the grading rule, I took the lowest per-object mean goal count on each evaluation seed and averaged those minima over five seeds.

**The first student frequently dropped the ball.** With 65,536 samples per object (1×), the student averaged 2.63 on the worst-object metric, compared with 5.10 for PPO. The ball was its weakest object, with drops in 89% of episodes. All three experts produced similarly large raw actions. For the ball, cube, and cylinder, respectively, 78%, 72% and 79% of action components exceeded the range ±1. [audit](evaluations/report_sources_20261115/il/il_initial_audit_289.json)

![Multi-object ball failure](figures/il/il_multi_1x_ball_failure_frames.png)

*First three-expert student (1×), evaluation seed 0, round 0, environment 4. The frames are spaced 5 steps apart. After the target switches, the ball rolls toward the palm and drops at step 53. [Clip](figures/il/il_multi_1x_ball_failure.mp4) · [episode record](evaluations/report_sources_20261115/il/il_multi_so3_failure278_result.json)*

**Choosing the training data and network.** I varied one factor at a time. Clipped labels improved the worst-object score at 1×, but raw labels scored higher at 4× and 8×. I increased the dataset size only when every training seed cleared the score for the smaller dataset. The 8× dataset (524,288 samples per object) met this criterion across three seeds. In the single 16× run, the ball score rose and the worst-object score fell. I kept the original network. Widening it to 1024-512-256 yielded no consistent gain across the two seeds.

| Model on `multi/so3_absolute` | Samples per training seed | Training seeds | Worst-object score (mean over 5 evaluation seeds) | Lowest evaluation-seed score |
|---|---:|---:|---:|---:|
| PPO from scratch, 1,000 iterations | 49.2M | 2 | 4.48 / 4.29 | 4.19 / 4.20 |
| PPO from scratch, 3,000 iterations | 147.5M | 2 | 5.10 / 4.87 | 4.98 / 4.75 |
| DAgger 1×, raw / clipped | 0.20M + experts | 1 / 1 | 2.63 / 3.29 | 2.36 / 2.78 |
| DAgger 4×, raw | 0.79M + experts | 2 | 5.56 / 5.33 | 5.22 / 5.03 |
| DAgger 4×, clipped | 0.79M + experts | 2 | 4.88 / 4.90 | 4.39 / 4.33 |
| **DAgger 8×, raw** | **1.57M + experts** | **3** | **5.64 / 5.63 / 5.66** | **5.44 / 5.05 / 4.88** |
| DAgger 8×, clipped | 1.57M + experts | 1 | 5.55 | 4.66 |
| DAgger 8×, raw, wider network | 1.57M + experts | 2 | 5.64 / 5.49 | 5.11 / 5.27 |
| DAgger 16×, raw | 3.15M + experts | 1 | 5.46 | 5.06 |
| 8× student + demonstration-loss PPO, 1,000 iterations | 49.2M | 2 | 4.13 / 4.77 | 3.88 / 4.42 |
| 8× student + demonstration-loss PPO, 3,000 iterations | 147.5M | 2 | 4.55 / 4.57 | 4.33 / 4.16 |

*Entries marked “experts” also require the three teachers' combined 449.7M PPO samples. [1× and 4×](evaluations/research_20261110/il_followup_296.json) · [4× seed 2, 8× clipped](evaluations/research_20261110/il_followup_300.json) · [8×, 16×, wider network, 1,000-iteration runs](evaluations/research_20261110/il_followup_305.json) · [3,000-iteration runs](evaluations/research_20261110/il_dapg_3k_316.json) · [8× seed 3 per episode](evaluations/research_20261110/il_multi_so3_raw8x_s3_eval.json)*

![Figure 18](figures/fig7_il_multi.png)

*Figure 18. Worst-object score on `multi/so3_absolute`, averaged across training seeds. The 1× budget is 65,536 samples per object. The 8× raw-label student scores higher than PPO.*

The 8× student used 1.6M new samples, about 1% of the PPO training budget. Including the experts' 449.7M samples brings the total to 451.3M, about 3.1 times the cost of PPO. Checkpoints for training seeds 1 and 2 are in `models/`. The record for seed 3 contains per-episode evaluation data.

**Fine-tuning shifted performance toward the ball.** The 8× students still scored well below their individual experts. I fine-tuned them with demonstration-loss PPO for 1,000 iterations (decay 0.997) and 3,000 iterations (decay 0.999, matching the 147.5M samples used by PPO from scratch). Both budgets lowered the worst-object score relative to the starting students. At 3,000 iterations, both runs also scored below PPO from scratch. At 1,000 iterations, the ball gained about 3 goals and its drop rate fell from about 60% to 34%, while the cube lost 1.3–1.6 goals. These runs used the standard object weighting. Section 3.8 describes the alternative weighting used in P2 v5.

![Figure 18b](figures/il/fig_il_multi_per_object.png)

*Figure 18b. Goals per episode (a) and drop rate (b) for each object on `multi/so3_absolute`. Each model was evaluated on five seeds. Dots show individual training seeds and bars show their means.*

**Why the student leads on the grading metric.** The distilled student dropped the ball in about 60% of episodes, compared with 14–16% for PPO. Its advantage was on the cube, PPO's weakest object. The student averaged 5.91 cube goals to PPO's 4.99. This cube advantage gave the student the higher worst-object score (Section 7).

### 6.6 Learning from observations only

I tested two ways to learn from motion alone. First I inferred the expert's actions from successive states. Then I kept the action labels and reconstructed parts of the student's training observation.

**Inferring actions with BCO.** Behavioral cloning from observation (BCO) ([Torabi et al., 2018](https://arxiv.org/abs/1805.01954)) learns an inverse dynamics model from the learner's transitions, then uses it to infer action labels for expert demonstrations. My learner was a PPO policy trained from scratch on 7.37M samples. I used 16,384 learner transitions and 8,192 expert states, and evaluated students on seeds 0, 100 and 200. The inverse model saw consecutive observations with the goal and joint-target history removed, since the target update would otherwise reveal the action.

On held-out learner data, the model's mean squared error was 0.078, compared with 0.479 for a constant prediction. On expert states, which the weak learner did not encounter during training, the error rose to 0.96. The BCO student averaged 0.03 goals, compared with 1.67 for a student given the expert's true actions. Both students had only one eighth of the 65k dataset. [record](evaluations/research_20261110/bco_ball_pilot_300.json)

**Reconstructing training inputs from motion.** I used 64 simulated expert episodes to test the effect of replacing individual observation components with estimates derived from motion. I trained BC on clipped expert actions (23,792 samples, 20 epochs). I fixed the cutoff for a substantial loss at half the native-observation score (0.582). All students received native simulator observations at evaluation, so the comparison includes the mismatch between reconstructed training inputs and native evaluation inputs.

| Training observation for BC | Mean goals (2 evaluation seeds) |
|---|---:|
| native observation | 1.164 |
| goal reconstructed from simulated motion | 0.883 |
| velocity estimated from neighbouring frames | 1.094 |
| joint-target history inferred from simulated motion | 0.008 |
| joint-target history, with a per-joint correction fitted on 55 takes | 0.133 |
| everything from simulated motion | 0.031 |

![Figure 19](figures/charts/chart_il_video_bc.png)

*Figure 19. BC on `so3_absolute/ball` with video-like training observations, evaluated on seeds 0 and 100 with 64 episodes each. Of the three inputs replaced individually, only reconstructed joint-target history took the score below the cutoff. The per-joint correction reduced held-out target error (0.085 → 0.042 rad), but the corrected student's score also fell below the cutoff.*

A camera records finger motion, but the robot's joint-target history records the commands that produced it. Reconstructing those commands caused the largest loss in this test. For the human footage, I therefore used the observed motion to supply starting states and define a style reward.

### 6.7 Part B. Learning from video of my hand

My classmates and I recorded my hand turning a marked tennis ball with three phones. The four of us shared the footage and the recording procedure. Everything after that, from synchronizing the views and reconstructing the motion to retargeting the grasps, testing them in physics and training the policies, was done for my submission alone, separately from my classmates.

The 165 raw files (about 10 GB) are stored outside the repository. The reconstruction code, calibration and tracking records, retargeting reports, and physics-check manifests are available here. [`evaluations/report_sources_20261115/hvil/`](evaluations/report_sources_20261115/hvil/README.md) · [`scripts/hvil_cv/`](scripts/hvil_cv/README.md)

#### 6.7.1 Designing a demonstration the cameras could measure

The ball task requires a hand pose and a ball orientation, both of which change as the fingers cover different parts of the ball. Before filming, I worked out which measurements would let me reconstruct both from video.

| Prior work | How it informed this experiment |
|---|---|
| DexMV ([Qin et al., 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136990562.pdf)) estimates poses from human video, retargets them through optimization, and uses the demonstrations for RL. | I used these stages with a marked tennis ball and three calibrated phones. |
| BCO and generative adversarial imitation from observation (GAIfO) ([Torabi et al., 2018](https://arxiv.org/abs/1805.01954) and Torabi et al., 2018, GAIfO) learn from observed states. | I tested BCO in Section 6.6 and used state transitions for the H2 human-style reward. |
| DAPG ([Rajeswaran et al., 2018](https://arxiv.org/abs/1709.10087)) combines RL with a decaying demonstration loss. | This informed my initial plan to fine-tune a cloned policy. |
| DeepMimic ([Peng et al., 2018a](https://arxiv.org/abs/1804.02717)) initializes the learner from demonstration states. AMP ([Peng et al., 2021](https://arxiv.org/abs/2104.02180)) uses a discriminator on consecutive states to define a style reward. | These ideas motivated H1 (human start states) and H2 (human-style bonus), respectively. |
| Qi et al. (2022) use stored grasps as starting states. Dasari et al. (2023) identify pre-grasp states as particularly informative, while Nair et al. (2018) discuss how demonstration resets can slow learning on tasks that are already easy to start. | I used the official grasp cache as the baseline for testing whether human grasps improved training. |

My initial plan was to clone observation–action pairs and fine-tune the policy with a DAPG-style loss. In Section 6.6, even the corrected joint-target history left BC below the prespecified cutoff. Before reconstructing the human states, I chose two uses for the video that required no action labels and specified how I would evaluate them (H1 and H2, Section 6.7.7).

**Recording requirements**

| Required measurement | Recording setup | Purpose |
|---|---|---|
| The ball's full 3-D orientation | Six distinct blue tape symbols (一, 二, 十, T, L, △), arranged like the faces of a die | A plain sphere looks the same from all directions, and a ring pattern looks the same after half a turn. |
| The ball's 3-D position under occlusion | Three phones recording from different angles | When a finger hides the ball from one camera, the other two can still observe it. |
| Fingertip positions | 11 red dots on the hand and arm, including four on the nails, four on the middle knuckles, two placed 3.0 cm apart on the wrist crease, and one on the forearm | The dots provide hand landmarks and a measured distance for checking scale. Using a small set makes identical dots easier to distinguish when fingers cross. |
| Metric calibration and timing | A printed checkerboard with a measured square and a pen tap at the start of every clip | The checkerboard gives the lens geometry and metric scale. The tap provides a common event in all three audio tracks. |
| A reference orientation, a complete tape map, and bone lengths | Clip C4 shows the stationary ball with 一 up and 十 toward the main camera. C1 shows every symbol. In C3, the empty hand moves one finger at a time. | These references establish the tape locations and the demonstrator's hand proportions without requiring precise marker placement. |
| Changes in camera position | Calibration clips at the start and end of the session | Comparing the two calibrations reveals changes in the rig. |

I used the four nail dots for the final hand fit. I reserved the wrist-crease dots for the scale check in Section 6.7.4 and excluded the knuckle and forearm dots from the fit.

**Recorded motions.** The filming guide covered sustained rotation, changes in target orientation, and recovery near a drop.

| Code | Recorded motion | Clips | Relevance to the robot task |
|---|---|---:|---|
| A1–A4 | Turn the ball clockwise or counter-clockwise about the vertical axis at normal speed (one turn in 3–4 s) or slowly (8–10 s). | 3 each | Continuous rotation in either direction at two speeds |
| A5 | half turns back and forth | 2 | stopping and reversing |
| B1 | Turn each side symbol toward the main camera and hold it there for 1 s. | 3 | Reaching and holding a target orientation |
| B2 | turn each symbol to the top | 4 | targets anywhere on the sphere, as in `so3_absolute` |
| D1–D4 | roll forward, back, toward the thumb, toward the little finger | 2 each | rotations about horizontal axes |
| E1–E3 | rescue the ball from the fingertip edge or the side edge, also while turning | 3 each | recovery states that PPO mostly sees just before a drop |
| E4 | a poke from the other hand, then steady the ball | 2 | reaction to a disturbance |
| F1 | real drops onto a towel | 3 | what failure looks like |

**Equipment and software.** The three iPhones recorded at 1080p and 60 fps. I extracted audio and frame timestamps with FFmpeg and ffprobe, then fitted the geometry with OpenCV and SciPy. MediaPipe Hands ([Zhang et al., 2020](https://arxiv.org/abs/2006.10214), built on the framework of Lugaresi et al., 2019) required no additional training data and ran on all 291,472 frames with a hand. Occlusion by the ball motivated the nail markers and the joint fit across camera views. I used MediaPipe for all fits. HaMeR ([Pavlakos et al., 2024](https://arxiv.org/abs/2312.05251)) was the filming guide's fallback.

For retargeting, I computed forward kinematics from the course MJCF model. I checked the resulting grasps in the official UniLab CPU simulator with MuJoCo, the same physics used for grading. The repository includes the implementation and software versions. [`allegro_fk.py`](scripts/hvil_cv/allegro_fk.py) · [`scripts/hvil_cv/README.md`](scripts/hvil_cv/README.md)

#### 6.7.2 Measuring the setup

The hand measurements gave me an independent check on the reconstruction's scale and camera geometry.

The rig held three phones on tripods and an A4 checkerboard (10 × 7 squares, 9 × 6 inner corners) taped flat to a laptop lid. I rested my right forearm palm-up on a cloth-covered support so that only my fingers moved. The tape strips on the ball measured about 1 cm × 3 cm. Black cloth made the yellow ball and red hand markers easy to distinguish, except in the left-front view, where a yellow chair interfered with tracking (Figure 20). A towel caught the drops.

![Figure 20](figures/hvil/fig_hvil_prep.jpg)

*Figure 20. Hand and ball markers in the reference clips. (a) The left-front view of empty-hand clip C3 shows the thumb, wrist-crease, and forearm dots, with the yellow chair that the initial tracker mistook for the ball in the background. (b) In main-camera clip C4, the 一 symbol points up and 十 faces the camera. Together they define the reference orientation.*

The real ball measured 7.0 cm in diameter and the simulated ball 8.0 cm, giving a distance scale of 8/7. Each printed checkerboard square measured 24.08 mm because the printer scaled the page to 96.3%. The two wrist dots were 3.0 cm apart. My hand measured 18.7 cm from wrist crease to middle fingertip, compared with about 24.6 cm for the Allegro hand (1.31×). The corresponding palm widths were 10.0 cm and about 11.3 cm (1.13×). These different proportions motivated matching each fingertip relative to the ball in Section 6.7.5.

The table gives the measured camera positions in cm relative to the ball center, with x toward the main camera, y to my left, and z upward.

| Phone | Position | x | y | z | Tilt down | Angle to the main axis (top view) |
|---|---|---:|---:|---:|---:|---:|
| cam1, iPhone 14 Pro Max | front (main) | 27 | 0 | 26 | 51° | 0° |
| cam2, iPhone 14 | right-front, thumb side | 24.5 | −23 | 0 | 0° | 30° |
| cam3, iPhone 17 | left-front, little-finger side | 10 | 39 | 12.5 | 29° | 60° |

The main phone looked down on the fingertips. The low right-front phone saw the thumb and the ball's height above the palm, while the left-front phone saw the ring-finger side. The hand measurements agreed with calibration to within 5° for camera tilt and 3.6° for the angles between optical axes.

![Figure 20b](figures/hvil/fig_hvil_rig.png)

*Figure 20b. Camera positions from the hand measurements. Panel (a) shows the rig from above. Panel (b) plots camera height against distance from the ball. Arrows show the measured viewing directions, and dotted lines point to the ball center. All three phones used the main 1× lens at 1080p and 60 fps.*

#### 6.7.3 The recording session and the data

On 2026-11-12, each phone recorded 55 clips, with calibration footage at both ends of the session. Each take began with the clip code in view of the main camera and a pen tap on the table. I held the ball still for about 2 s before the motion and again afterward. The pauses marked the motion boundaries and provided sharp frames for mapping the tape.

The session began with calibration (C0a once, C0b four times), followed by the reference clips C1–C4 and the motions, and ended with another calibration (C0b twice, C0a once). The F1 drops were intentional.

| Recording summary | cam1 | cam2 | cam3 |
|---|---:|---:|---:|
| Clips (calibration / reference / motion) | 55 (8 / 4 / 43) | 55 (8 / 4 / 43) | 55 (8 / 4 / 43) |
| Recorded time | 35.7 min | 36.1 min | 35.3 min |
| Frames | 128,391 | 129,727 | 127,169 |

*The three phones recorded 385,287 frames. The 43 motion clips on the main phone covered 29.1 minutes. Every file decoded successfully, and each take had a matching clip from all three phones. [`takes.json`](evaluations/report_sources_20261115/hvil/work/takes.json) · [`derived_counts.json`](evaluations/report_sources_20261115/hvil/derived_counts.json)*

![Figure 21](figures/hvil/fig_hvil_setup.jpg)

*Figure 21. The three phones capture the same instant during the clockwise rotation in clip `08_A2_1`. The different angles show how much of the hand and ball each camera can see.*

#### 6.7.4 From video to 3-D states

I aligned frames from the three phones and fitted a single hand configuration and ball pose to the available views. These estimates supplied the targets for the Allegro hand in Section 6.7.5.

| Step | Method | Result |
|---|---|---|
| Pairing and timing | Grouped 165 files into 55 three-camera takes and used each frame's timestamp | 55 clips × 3 phones |
| Synchronization | Cross-correlated the audio around the pen tap and checked the offsets around the camera loop | Median loop error of 0.23 ms |
| Calibration | Fitted a checkerboard model with bundle adjustment, then refined camera poses for each clip using the ball | Reprojection error of 0.61 px on held-out board frames. For the ball, median error was 1.7–1.9 px per camera across clips (1–5 px per clip). |
| Ball position | Segmented the ball by color, fitted a circle with RANSAC, and triangulated the center | Detected the ball in 97.2% of left-front motion frames |
| Ball orientation | Mapped the tape pattern onto a sphere and searched for the best-fitting rotation | Median proportion of low-confidence frames per clip was 0.7% |
| Hand | Fitted a hand with fixed bone lengths to MediaPipe 2-D landmarks and nail markers | Median residual of 18 px for landmarks and 10 px for nails |

**1. Synchronization.** The phones began recording at different times, and their file start times were recorded only to the nearest second. Cross-correlating the onset of the pen tap against the main phone's audio gave sub-millisecond estimates of the side-phone offsets. I obtained 107 of the 110 offsets directly and recovered two through the third phone. I excluded one clip (`09_A3_2`) because its right-front recording had no clear tap. I then aligned frames using their individual timestamps. The phones' frame timing differed from nominal 60 fps by up to 540 ppm, enough to produce a drift of 1–3 frames over a 90 s clip.

I checked the alignment against both sound and motion. The three pairwise audio offsets should sum to zero. Across 53 clips, the median loop error was 0.23 ms, and 90% were below 1.6 ms. Shortening the correlation window changed the estimated offset by a median of 0.5 ms. For the moving checkerboard, frame timestamps kept the best triangulation shift within ±0.5 frame, while frame numbers drifted by more than a frame (Figure 22b). In the first ball-calibration clip, reprojection error was lowest at zero shift and rose to 9–12 px at ±1 frame.

![Figure 22](figures/hvil/fig_hvil_sync.png)

*Figure 22. Audio synchronization in clip `07_A1_1`. In (a), the same pen tap appears at a different time in each phone's audio file. In (b), the three peaks align after applying the offsets estimated by cross-correlation.*

![Figure 22b](figures/hvil/fig_hvil_sync_check.png)

*Figure 22b. (a) Each dot shows the loop error of the three pairwise offsets for one clip. A single frame spans 16.7 ms. (b) For each side phone, I estimated the best frame shift in 10 s windows of the opening checkerboard clip. Alignment by frame number (dashed) drifts by 1.25–1.5 frames. Alignment by timestamp (solid) stays in the gray ±0.5 frame band. [`sync.json`](evaluations/report_sources_20261115/hvil/work/sync.json) · [`sync_window_check_01_C0a_1*.json`](evaluations/report_sources_20261115/hvil/work/)*

**2. Camera calibration.** From the checkerboard, I estimated the lens parameters of each phone and the relative poses of the cameras. The board appeared at too narrow a range of angles to constrain the usual five-parameter lens model. One fitted focal length exceeded 9,700 px. I therefore constrained the horizontal and vertical focal lengths to be equal, fixed the principal point at the image center, and fitted two radial distortion terms. On held-out views, fixing the principal point increased the error by only 0.01–0.06 px.

On 100 held-out frames, the 54 board corners had a reprojection error of 0.61 px. The reconstructed square size was 24.072 ± 0.060 mm, close to the measured 24.08 mm. As an independent scale check, I triangulated the ball radius. The estimate of 33.2–33.6 mm was slightly below the measured 35 mm, consistent with fitting a circle just inside the outline. I retained the uncorrected estimate.

Between the opening and closing calibrations, the right-front camera pose shifted by 9.9 mm and 1.1° relative to the main phone, and the left-front pose shifted by 21.9 mm and 2.0°. When I used a single checkerboard calibration throughout, the main/right-front epipolar error for the ball center was 1–11 px in most clips but reached 33–46 px in 13 of 52 (Figure 23b). The error stayed nearly constant within each clip even when I shifted the timing by up to ±4 frames. This pattern points to a change in camera geometry, consistent with slight camera movement at the start of recording or with image stabilization.

I re-estimated both side-camera poses in each clip from the moving ball. I kept the main phone as the reference and constrained the camera translations to stay close to the checkerboard estimates to preserve metric scale. Across the 51 passing clips, median ball reprojection errors were 1.9 px (main), 1.7 px (right-front), and 1.9 px (left-front). The median angular changes from the checkerboard estimates were 1.5° and 1.4° for the two side cameras. The remaining clip, `09_A3_2`, had already failed the synchronization check. [`calib_report.md`](evaluations/report_sources_20261115/hvil/work/calib_report.md) (in Chinese) · [`ball3d_report.json`](evaluations/report_sources_20261115/hvil/work/ball3d_report.json) · [`epi_scan_start.json`](evaluations/report_sources_20261115/hvil/work/epi_scan_start.json)

![Figure 23](figures/hvil/fig_hvil_calib.jpg)

*Figure 23. The three cameras see the same checkerboard at the same instant. The marked 9 × 6 inner corners supply corresponding image points for calibration.*

![Figure 23b](figures/hvil/fig_hvil_camera_check.png)

*Figure 23b. (a) With a single checkerboard calibration, the main/right-front epipolar error reaches 33–46 px in 13 clips (orange). (b) After refining the camera poses from the ball in each clip, the median reprojection error is 1–5 px in every clip except `09_A3_2`, which was excluded.*

**3. Ball position and orientation.** In each view, I segmented the ball by color and fitted a circle to its outline. I then triangulated its center from the available views. Across the 42 motion clips used for retargeting, all three cameras contributed in 90% of reconstructed frames and at least two contributed in 96%.

The initial tracker sometimes followed the yellow chair in the left-front view (Figure 20). It returned a circle in 99% of frames, giving little indication of the error until I checked agreement across views. In the 15 motion clips with saved output from the initial tracker, its circle actually covered the ball in only 78% of frames. I raised the lower hue threshold, required visible blue tape inside each candidate circle, and checked continuity from the preceding frame. The revised tracker detected the ball in 97.2% of left-front frames across all 43 motion clips and in 98.7% of frames in the same 15 clips.

![Figure 24](figures/hvil/fig_hvil_chair.jpg)

*Figure 24. Left-front view from clip `07_A1_1`. Compare the circle on the yellow chair in the initial tracker's output with the circle on the ball after adding the tape and continuity checks.*

![Figure 24b](figures/hvil/fig_hvil_tracking.png)

*Figure 24b. (a) Left-front ball detection in the 23 clips with saved output from the initial tracker. The plot compares the fraction of frames in which its circle covered the ball with the final tracker's detection rate. The final rate is lower only in calibration clips C0b and C2, which were excluded from training. (b) MediaPipe hand detection by view and motion code. Detection was consistently higher in the side views than in the main view.*

To estimate orientation, I mapped the tape onto a sphere using still frames from C4, which defines the reference orientation, and C1. In each subsequent frame, I searched from the previous orientation, first coarsely and then at finer resolution, for the rotation that best aligned the map with the tape in all three views. The median proportion of low-confidence frames per clip was 0.7%. The highest proportion, 14%, occurred among the rescue and drop clips.

![Figure 25](figures/hvil/fig_hvil_tape.png)

*Figure 25. (a) The tape pattern reconstructed from video, shown as an unwrapped sphere with all six symbols visible. (b) The camera crops on the left are paired with the predicted tape pattern at the estimated orientation on the right. Agreement between the blue overlay and the visible tape provides a visual check on the estimate.*

**4. Hand reconstruction.** MediaPipe detected the hand in over 99% of side-view frames but only 24% of main-camera frames, where the camera looked toward the fingertips of the upturned hand. Landmark estimates disagreed across views by 10–55 px. I fitted a single 3-D hand to all three views, fixing the bone lengths from clip C3. I gave less weight to landmarks hidden by the ball and used a soft penalty for joints inside it.

The red nail dots help locate fingertips, but the detector assigns no finger identity to a red blob. I first matched dots visible in at least two views and triangulated them as 3-D targets for the fit. For the remaining blobs, I scored each possible assignment against both the MediaPipe fingertip and the predicted nail in that view. I used the closest match when its score was at most 0.6 ball radii. The table shows how the best view changes with the finger.

| Nail dot within 2.1 cm of MediaPipe's fingertip | Thumb | Index | Middle | Ring |
|---|---:|---:|---:|---:|
| main | 38% | 66% | 74% | 73% |
| right-front (thumb side) | 62% | 97% | 70% | 69% |
| left-front (little-finger side) | 17% | 66% | 93% | 97% |

Across the 42 motion clips, median residuals were 18 px for hand landmarks and 10 px for nail dots. The median acceptance rate per clip was 89%. Fitted nails lay a median of 1.9 mm from the triangulated targets used in the fit. In the still reference clip, palm orientation varied by a median of 3.0°.

To accept a hand reconstruction, I required a landmark residual below 30 px, a nail-dot residual below 45 px, penetration of at most 3 mm for every joint, and a confident ball pose. All conditions had to hold for at least five consecutive frames. [`hands2d_detection_report.md`](evaluations/report_sources_20261115/hvil/work/hands2d_detection_report.md) · [`hands2d_fingertip_vs_dots.md`](evaluations/report_sources_20261115/hvil/work/hands2d_fingertip_vs_dots.md) · [`hand3d_report.json`](evaluations/report_sources_20261115/hvil/work/hand3d_report.json)

![Figure 26](figures/hvil/fig_hvil_hand.jpg)

*Figure 26. The fitted 3-D hand projected into all three camera views. Green lines show bones, magenta markers show fingertips and predicted nail dots, red crosses mark detected dots, and gray points mark MediaPipe landmarks. The blue circle shows the triangulated ball.*

![Figure 26b](figures/hvil/fig_hvil_dots_vs_mediapipe_09_A3_1.jpg)

*Figure 26b. The same instant in clip `09_A3_1`, with one row per phone and labels in Chinese. The left column shows MediaPipe landmarks, colored orange where they fall on the ball. The middle column shows red-marker detections in cyan and predicted nails in magenta. Matched detections have finger labels (拇 thumb, 食 index, 中 middle, 無 ring). Unmatched detections are excluded. The right column projects the hand fitted across all views back into each image.*

![Figure 27](figures/hvil/hvil_reconstruction_08_A2_1.gif)

*Figure 27. Reconstruction of the first 5 s of clip `08_A2_1`. Each row pairs one phone's footage (left) with the reconstruction from that viewpoint (right). The inset tracks the ball center and fingertips as the ball turns.*

![Figure 28](figures/hvil/fig_hvil_traj.png)

*Figure 28. Clockwise rotation in clip `08_A2_1`. (a) Summing the frame-to-frame rotation magnitudes gives 4178° in 40.7 s, or one turn every 3.5 s, close to the instructed pace of one turn in 3–4 s. (b) Once the ball is in the hand, the median distance from its median center position is 8.3 mm and the 95th percentile is 15.9 mm.*

Fingertip contact was the least certain measurement. The fitted index and middle fingertips often reached the ball's nonpenetration constraint, so the estimated contact points depended partly on the ball geometry. The two wrist dots never triangulated together in a motion frame. I therefore checked scale against the independent measurements and used agreement across views as an indirect check on ball orientation and fingertip trajectories.

#### 6.7.5 Retargeting to the Allegro hand and the physics check

A grasp that looks plausible in a kinematic replay can still drop the ball as soon as physics takes over. I tested three retargeting methods against the same short rollout and compared the surviving grasps with the official grasp cache.

I expressed each clip in the palm frame and exported it on a 15 Hz grid. Each row contains 16 Allegro joint angles, the ball position and orientation, and a validity flag. I solved inverse kinematics for each robot finger using the official hand model. The targets were the human fingertips scaled relative to the ball by 8/7, omitting the human little finger. A valid row required an accepted hand fit, confident ball tracking, and robot fingertips within 30 mm of their targets. The 42 usable motion clips (all except `09_A3_2`) yielded 24,443 rows. I resampled valid segments to 20 Hz and took every fifth control step as a candidate start state.

**Testing starts in physics.** Before the checks, I defined a usable state as one whose joint angles satisfy the official limits within 0.01 rad and whose grasp survives a short replay in the official CPU simulator. The ball had to remain at or above the 125 mm drop height initially and after each of three control steps (0.15 s), move at most 2 cm, and still touch the hand at the end. I required at least 10% of candidates to pass before training. As a positive control, 4,956 of 5,042 states from simulated expert episodes passed the same check. [`hvil_state_only_396.md`](evaluations/research_20261110/hvil_state_only_396.md)

**Direct retargeting (v1).** Of 5,737 candidates, 0 passed. Every ball started below the 125 mm drop height, with a median height of 85 mm. I held the ball low in my palm. The Allegro fingers are about 1.6 times longer, and the robot's own grasps place the ball 125–157 mm above the palm. [`hvil_real_replay_399.md`](evaluations/research_20261110/hvil_real_replay_399.md)

**Adjusting grasp height (v2).** Of 5,586 candidates, 4,524 passed (81.0%). In v2, I added a per-frame offset δ(t) to the ball's position in the palm frame and shifted all fingertip targets by the same δ. This preserved the ball's orientation and each fingertip's position relative to the ball. I solved for the offset and joint angles in five rounds of block coordinate descent, smoothed the offset over 2.5 s, and constrained ball height to [130, 157] mm. Official cached grasps span 125–157 mm. Pass rates ranged from 58% for edge rescues to 97% for slow turning. Of the 1,062 failed states, 583 fell below the height limit, 401 moved more than 2 cm, and 78 lost contact.

| Retargeting | v1 | v2 |
|---|---:|---:|
| Ball height above the palm, median | 85 mm | 130 mm |
| Frames with at least one joint at a limit | 91.4% | 33.2% |
| Index-finger base joint at its lower limit | 81.5% | 0.0% |
| Fingertip error, median (index / middle / ring / thumb) | 14.3 / 5.5 / 6.4 / 10.7 mm | 6.8 / 6.0 / 9.0 / 11.9 mm |
| Converted samples (saturated actions) | 14,876 (15.8%) | 15,932 (11.6%) |

*“Converted samples” are action labels obtained by applying the task's joint-target update to human joint angles resampled to 20 Hz. The saturation rate is the fraction of action components clipped at ±1. H1 and H2 use only the states. [`hvil_real_replay_v2_404.md`](evaluations/research_20261110/hvil_real_replay_v2_404.md)*

![Figure 29](figures/hvil/fig_hvil_height.png)

*Figure 29. Ball height above the palm after retargeting. The v1 distribution lies below the 125 mm drop height. Most v2 frames are concentrated at the 130 mm lower bound imposed by the retargeting method.*

![Figure 30](figures/hvil/fig_hvil_replay.png)

*Figure 30. Fraction of v2 start states that passed the physics check for each recorded motion. The dashed line marks the 10% pass rate required before training.*

**Why so many v2 grasps passed.** The height constraint placed the ball at its 130 mm lower bound in 79.2% of valid v2 frames. Before evaluating any policy trained with human data, I compared the passing states with the official grasps.

- **Fingertips penetrated the ball.** A human fingertip touching the surface mapped to a target 43 mm from the simulated ball's center. An Allegro fingertip capsule has a radius of 12 mm and touches the ball when its center is 52 mm away. The v2 targets therefore put the fingertips about 9 mm inside the surface. Among passing states, the median deepest overlap was 10.5 mm, and 99.4% had an overlap greater than 3 mm. In the official grasp cache, the corresponding values were 0.46 mm and 0.5%.
- **The retargeted grasps were easier to hold.** After 3 s with zero action, 94.0% of 1,000 passing v2 states still held the ball above the drop height, compared with 48.0% of 1,000 official grasps.
- **The robot made more fingertip contacts.** Across three clips (1,558 frames), three or more human fingertips touched the ball in 33% of frames. I also supported the ball on my palm and finger pads. In the corresponding v2 robot states, three or more fingertips touched in 88.5% of frames.
- **The starting configurations differed.** A linear classifier distinguished retargeted states from official grasps with an AUC of 1.000. Using the ball position alone gave an AUC of 0.924.

![Figure 30b](figures/hvil/fig_hvil_overlap.png)

*Figure 30b. Fingertip penetration computed from the official geometry before physics replay. (a) The deepest overlap is below 1 mm for nearly all official grasps (10,000 grasps) and v3 frames (19,895 valid frames). Across all 20,242 valid v2 frames, the median is 10.7 mm. (b) Median fingertip gaps show that v2 places all fingertips inside the ball. With v3, the index and middle fingers touch the surface while the ring finger and thumb retain a small clearance, as in the human grasp. [`derived_counts.json`](evaluations/report_sources_20261115/hvil/derived_counts.json)*

The v2 runs were already underway when I found the problem. I kept them as planned and fixed the v3 correction and the amended evaluation before evaluating any human-data policy.

**Correcting fingertip contact (v3).** Of 5,497 candidates, 3,480 passed (63.3%). The v3 method kept the v2 ball offset and height bounds but changed the fingertip targets. A human fingertip in contact mapped to an Allegro fingertip center 51.5 mm from the ball center, giving the 0.5 mm contact depth typical of official grasps. A lifted fingertip retained its clearance scaled by 8/7.

During optimization, a one-sided penalty discouraged deep overlap. I reduced the posture weights from 0.02 and 0.005 to 0.008 and 0.003 because the larger weights pulled touching fingertips away from the surface. Smoothing could shift a fingertip back inside the ball, so I solved each frame again after smoothing and reapplied the 30 mm fingertip-error criterion. This final check removed 12 of 19,907 previously valid frames.

I chose the weights using geometry from three clips. Most reconstructed human grasps had only two fingertips in contact. As expected, correcting the penetration reduced the replay pass rate. The largest decreases occurred for A1 (84% → 28%) and D4 (76% → 28%). Of the 2,017 failed states, 1,825 fell below the drop height. For the H1-v3 training condition, I retained the 3,281 passing states whose deepest overlap was at most 3 mm (median 0.77 mm).

![Figure 30c](figures/hvil/fig_hvil_replay_v2_v3.png)

*Figure 30c. Physics-check pass rates for v2 and v3 by motion type. Removing the roughly 9 mm fingertip overlap reduced the number of grasps that held the ball, but every motion type still exceeded the prespecified 10% floor. [`h1_h2_404_prepared_manifest.json`](evaluations/report_sources_20261115/hvil/manifests/h1_h2_404_prepared_manifest.json) · [`h1v3b_prepared_manifest.json`](evaluations/report_sources_20261115/hvil/manifests/h1v3b_prepared_manifest.json)*

| Hold test, zero action for 3 s (1,000 states each) | Official grasps | v2 states | v3 states |
|---|---:|---:|---:|
| Initial overlap above 3 mm | 0.5% | 99.4% | 5.6% |
| Ball pushed in the first control step (median) | 0.21 mm | 5.4 mm | 0.96 mm |
| Ball above drop height and still in hand contact after 3 s | 48.0% | 94.0% | 80.2% |

*The v3 hold test used the state set before the 12-frame correction, which affected under 0.1% of frames. Official grasps are designed for an active policy. The zero-action test measures passive retention and shows how the correction reduced both excessive overlap and initial ball displacement in v3. [`hvil_v3_hold_test_20261113.log`](evaluations/report_sources_20261115/hvil/hvil_v3_hold_test_20261113.log)*

**From motion clips to training states.** A valid trajectory row met the tracking and retargeting criteria. A training start also had to survive the physics replay, and H1-v3 imposed a further overlap limit.

| Stage | v1 | v2 | v3 |
|---|---:|---:|---:|
| Valid rows | 85.0% | 82.8% (20,242 frames) | 81.4% (19,895 frames) |
| Start-state candidates | 5,737 | 5,586 | 5,497 |
| Pass the physics check | 0 | 4,524 (81.0%) | 3,480 (63.3%) |
| Used as start states | — | 4,524 (H1) | 3,281 with overlap ≤ 3 mm (H1-v3) |

![Figure 30d](figures/hvil/fig_hvil_funnel.png)

*Figure 30d. Starting states retained from 42 motion clips. The three retargeting methods retain similar fractions of valid trajectory rows. Their largest differences emerge when the simulator tests whether the grasp holds.*

![Figure 30e](figures/hvil/fig_hvil_per_take.png)

*Figure 30e. Results by clip for v3 retargeting. (a) The fraction of valid rows ranges from 30–98%, with the greatest losses in drops (F1) and forward rolls (D1). (b) Candidate counts and passing counts show how many starts remain after physics replay. [`derived_counts.json`](evaluations/report_sources_20261115/hvil/derived_counts.json)*

**Playback of the v2 retargeted motions**

![Figure 31](figures/hvil/hvil_allegro_playback_08_A2_1.gif)

*Figure 31. Kinematic playback of clip `08_A2_1` on the Allegro hand. The animation displays the reconstructed joint angles and ball pose directly. The following clip tests a grasp from this clip in the simulator.*

![Figure 32](figures/hvil/hvil_allegro_physics_08_A2_1.gif)

*Figure 32. Slow-motion physics replay of the pose at 9.02 s in clip `08_A2_1`. The official simulator advances the state for 0.15 s (three control steps). The ball stays in contact with the hand, and this state passes the check.*

Section 6.8 includes the full reconstructions, Allegro playbacks, and physics replays as MP4s.

#### 6.7.6 Errors exposed by cross-view and physics checks

The tracker could follow the yellow chair convincingly in one camera. Checking whether the fitted ball agreed across views exposed the mistake. Motion blur also biased the tape map, so I built it from still frames only.

The retargeting checks caught different errors at different stages. Raising the ball corrected its starting height, but v2 still placed the fingertips inside it. Correcting their contact geometry in v3 reduced passive retention toward the level of official grasps. Rechecking fingertip error after smoothing also removed 12 frames that had kept their earlier valid flag.

#### 6.7.7 Imitation learning with the human data

I tested two ways for human states to enter PPO training. H1 changed the starting grasp. H2 kept the task reward and added a bonus for transitions that resembled the recorded motion.

I specified the training conditions and evaluation criteria before seeing the results.

| Method | How the human data enters training | Idea from |
|---|---|---|
| PPO (control) | I trained PPO from scratch using the P1 ball v3 recipe and the official grasp cache. | — |
| H1, human start states | The 40,000-row start table draws 25% of resets from the 4,524 passing human-derived states and the remainder from the official grasp cache. | Reference state initialization in DeepMimic ([Peng et al., 2018a](https://arxiv.org/abs/1804.02717)) |
| H2, human-style bonus | A discriminator learns to distinguish the policy's consecutive states from 25,695 human transition pairs. Each state contains joint angles and ball pose in the palm frame. The bonus equals the discriminator's probability of a human transition × 0.1 × the batch's mean absolute task reward. | Adversarial motion priors ([Peng et al., 2021](https://arxiv.org/abs/2104.02180)) |

I first tested H1 and H2 on simulated expert states. For the human-data comparison, every run trained `so3_absolute/ball` from scratch for 36,864,000 samples (4096 environments × 24 steps × 375 iterations, MuJoCo Warp, physics step 0.0025 s). The official CPU evaluator scored each run on seeds 0, 100, 200, 300 and 400. I selected the submitted P1 ball policy independently of this comparison. [`hvil_state_only_396.md`](evaluations/research_20261110/hvil_state_only_396.md)

**Evaluation design.** I revised the original two-seed rule before evaluating any run. Even if methods were exchangeable, a specified method would take both top places by chance one time in six.

1. I extended PPO and H1 to five training seeds and scored each training seed by its mean over five evaluation seeds. For H1 to count as an improvement, both the 95% bootstrap interval over training seeds and the 95% Welch *t* interval for the difference had to lie above zero. I also computed an exact permutation p-value over all 252 splits.
2. I defined an activity check for H2. A mean discriminator loss below 0.05 after iteration 50 meant the discriminator separated human and policy transitions too easily (chance loss is ln 2 = 0.693). H2b added a gradient penalty, input normalization, and relative transition features, using 14,459 transition pairs from v3 frames that passed the physics check. I required both initial runs to pass the activity check before extending that comparison to five seeds.
3. I added H1-v3, which used only passing v3 starts whose deepest fingertip overlap was at most 3 mm.
4. If a method using human data met its improvement criterion, I would repeat the start-state experiment with states drawn from PPO rollouts as a control.

For the learning curve, I selected checkpoints 50, 100, 200 and 300 on evaluation seed 0 after training began and before seeing any H1 or H2 score. The comparison used the final scores across evaluation seeds.

**Results.** The official CPU evaluator scored 19 runs on five evaluation seeds, for 95 evaluations of 64 episodes each.

| Arm | Training seeds | Mean score | SD over seeds | Lowest / highest seed | Drop rate |
|---|---:|---:|---:|---:|---:|
| PPO (control) | 5 | 9.88 | 0.19 | 9.66 / 10.18 | 7.6% |
| H1, v2 human starts | 5 | 10.05 | 0.34 | 9.56 / 10.48 | 7.7% |
| H1-v3, v3 human starts (≤ 3 mm overlap) | 5 | 9.70 | 0.39 | 9.13 / 10.08 | 9.4% |
| H2, style bonus | 2 | 9.61 | — | 9.16 / 10.07 | 7.5% |
| H2b, style bonus with gradient penalty | 2 | 10.02 | — | 9.94 / 10.09 | 9.4% |

*The underlying records give the score of each training seed and the discriminator curves. [`hvil_il_chart_data.json`](evaluations/research_20261110/hvil_il_chart_data.json)*

| Five-seed test | Difference | Bootstrap 95% | Welch 95% | Exact permutation p (252 splits) | Decision |
|---|---:|---:|---:|---:|---|
| H1 − PPO | +0.17 | [−0.13, +0.46] | [−0.25, +0.59] | 0.35 | intervals span zero |
| H1-v3 − PPO | −0.18 | [−0.54, +0.14] | [−0.66, +0.30] | 0.41 | intervals span zero |

![Figure 32b](figures/hvil/fig_hvil_il_scores.png)

*Figure 32b. (a) Dots show the official score for each training seed, bars show the mean for each condition, and the dashed line gives the PPO mean. (b) The exploratory curves show scores on evaluation seed 0 at checkpoints 50, 100, 200, 300 and the final checkpoint, 374. Thin lines show individual training seeds and thick lines show means.*

H1 would have passed the original two-seed rule. On training seeds 1 and 2, its scores (9.92, 10.16) exceeded both PPO scores (9.66, 9.87). Across five seeds, both intervals spanned zero for H1 and H1-v3. No human-data condition met the criterion for the follow-up control using PPO starts.

**How much reward did the discriminator supply?**

| | H2 seed 1 | H2 seed 2 | H2b seed 1 | H2b seed 2 |
|---|---:|---:|---:|---:|
| Mean discriminator loss after iteration 50 (gate 0.05, chance 0.693) | 0.0072 | 0.0048 | 0.034 | 0.041 |
| Mean bonus per step after iteration 50 | 0.000054 | 0.000035 | 0.00028 | 0.00040 |
| Logged bonus at iteration 0 | 0.0239 | 0.0248 | 0.0236 | 0.0248 |

![Figure 32c](figures/hvil/fig_hvil_il_discriminator.png)

*Figure 32c. (a) Discriminator loss on a logarithmic scale. H2 first fell below the 0.05 activity threshold at iteration 33. The H2b runs crossed at iterations 118 and 165. (b) The bonus per control step declined as the discriminator learned to distinguish the transitions. Values logged as zero are plotted at 10⁻⁵.*

After iteration 50, the mean H2 bonus fell below 1/400 of its initial value. H2b first crossed the loss threshold 85 to 132 iterations later than H2, but its mean bonus still fell to about 1/62 to 1/84 of its initial value. Both discriminators separated the sampled human and policy transitions so readily that PPO received little style reward. Under the planned activity rule, each variant therefore ran on two training seeds.

**What the human demonstrations contributed.** On the filmed ball task, standard PPO already averaged about 10 goals per episode from official grasps. Neither set of human starts produced a consistent gain across training seeds, and the transition-based bonus faded during training. Qin et al. (2022) also refine demonstrations in physics and reward tracking of the object's trajectory. My experiments tested starting grasps and a transition-based reward.

Physics replay showed why a high pass rate alone could give the wrong impression of grasp quality. Raising the ball let the robot hold it, but v2 also drove the thicker robot fingertips into the ball. Correcting their placement brought median overlap down to 0.83 mm, close to the official grasps' 0.46 mm, even as fewer states passed.

### 6.8 Demo

**Part A. Policies learned from simulated experts.** I rendered separate episodes in the official CPU simulator to show the DAgger students following automatic goals. Section 8 includes the interactive recording in which I set the P1 policy's goals from the keyboard.

![IL demo](evaluations/research_20261110/ilv2_raw_dag_s1_preview.gif)

*Ball DAgger student on `so3_absolute/ball`, trained on 65k raw-label samples with training seed 1 (`models/il_ball_v2_dagger_raw_s1.pt`). The automatic demo changes the target at frames 0 and 150 in the 300-frame, 20 fps MP4. The GIF resamples the same footage to 120 frames. After each change, the orientation error falls from about 1.68 rad to within the 0.4 rad tolerance. In a separate official evaluation on seed 0, the frozen checkpoint reproduced its original score of 13.94 goals exactly. [Provenance](evaluations/research_20261110/ilv2_raw_dag_s1_preview.json) · [MP4](evaluations/research_20261110/ilv2_raw_dag_s1_preview.mp4) · [Frame sheet](evaluations/research_20261110/ilv2_raw_dag_s1_preview_sheet.png)*

![IL multi-object demo](evaluations/research_20261110/il_multi_so3_raw4x_s1_demo_300.gif)

*Multi-object DAgger student in three separately rendered official CPU scenes, each with 10 s of automatic goals. The footage shows the 4× raw-label student from training seed 1 (run `ilc_multi_raw4x_1647_s1`, weights `models/il_multi_so3_raw4x_s1.pt`, configuration overlay `configs/selected/p2_v3.yaml`). [Provenance](evaluations/research_20261110/il_multi_so3_raw4x_s1_demo_300.json) · Per-object MP4s for the [ball](figures/il/il_multi_raw4x_s1_ball.mp4), [cube](figures/il/il_multi_raw4x_s1_cube.mp4), and [cylinder](figures/il/il_multi_raw4x_s1_cylinder.mp4).*

These failure clips replay individual episodes from the official evaluator. [ball student, drop after 12 goals](evaluations/research_20261110/ilv2_raw_dag_s1_failure/failure.mp4) · [first multi-object student, ball](figures/il/il_multi_1x_ball_failure.mp4) · [4× multi-object student, cylinder dropped at step 49 with a fixed goal](evaluations/research_20261110/il_raw4x_cylinder_failure_296.mp4)

The following command reproduces training for the ball DAgger student.

```bash
env -u VIRTUAL_ENV uv run --project ../UniLab --no-sync python \
  -m hw2_dexhand.student.distill dagger --cell so3_absolute/ball \
  --teacher models/p1_ball_v2.pt --teacher-config configs/selected/p1_ball_v2.yaml \
  --student-config configs/selected/il_ball_v2_dagger_raw.yaml \
  --rounds 8 --steps 256 --num-envs 32 --epochs 30 --batch-size 1024 \
  --learning-rate 0.0003 --action-target raw --device cuda --seed 1 \
  --output runs/reproduce_il_dagger_raw_seed1
```

The repository includes commands for reproducing the multi-object student, PPO fine-tuning, and BCO. The plotting script builds the imitation-learning figures from the evaluation files. [`advanced_il.md`](src/hw2_dexhand/student/advanced_il.md) · [`scripts/report_figures/il_report_figures.py`](scripts/report_figures/il_report_figures.py)

**Part B. From human footage to robot grasps.** Figures 27, 31 and 32 in Section 6.7 show the reconstruction, kinematic playback and physics check for the same recorded motion. The MP4s below show each stage.

- **Three-view reconstruction of the ball, tape, and hand.** [`08_A2_1`](figures/hvil/videos/hvil_08_A2_1_reconstruction.mp4) shows clockwise turning at normal speed, [`13_B2_2`](figures/hvil/videos/hvil_13_B2_2_reconstruction.mp4) shows each symbol turning to the top, and [`09_A3_1`](figures/hvil/videos/hvil_09_A3_1_reconstruction.mp4) shows slow counter-clockwise turning.
- **Allegro kinematic playback.** [`08_A2_1`](figures/hvil/videos/hvil_08_A2_1_allegro_playback.mp4) · [`13_B2_2`](figures/hvil/videos/hvil_13_B2_2_allegro_playback.mp4)
- **Physics replay from a passing start state.** [`08_A2_1`](figures/hvil/videos/hvil_08_A2_1_allegro_physics.mp4) · [`13_B2_2`](figures/hvil/videos/hvil_13_B2_2_allegro_physics.mp4)
- **Human and robot motion in a single vertical video** (42 s, 1080×1920). From top to bottom, the panels show the three synchronized phones, the reconstructed motion, kinematic playback on the Allegro hand at the same timestamp, and the ball center over time. [`08_A2_1`, human to robot hand](figures/hvil/videos/hvil_08_A2_1_human_to_allegro_vertical.mp4)

## 7. Extension: full SO(3) goals for P2 and P3

I extended P2 and P3 from yaw targets to arbitrary 3-D orientations. Goal counts fell to about half their yaw-task levels or lower. The three-expert student earned the highest P2 worst-object score in this comparison, and asymmetric PPO outscored RMA in P3.

### 7.1 Tasks and training conditions

The graded P2 and P3 tasks rotate the target only about the vertical axis. The evaluator also supports `multi/so3_absolute` and `adapt/so3_absolute/<object>`, which allow any target orientation. The README gives no calibrated thresholds for the P2 extension. I trained separate models for this comparison and kept the graded checkpoints in `submission.yaml`.

I used the settings from the corresponding yaw task to train the PPO policies from scratch on full 3-D goals. The official CPU evaluator scored the extension on seeds 0–400, with 64 episodes per object for P2 and the standard held-out evaluation for P3.

- **P2 baseline.** I trained the packaged v3 recipe with 2048 environments × 3000 iterations (about 147.5M samples) on two training seeds.
- **P2 submitted recipe.** I trained the v5 combination of object weighting, an object-aware critic, and γ = 0.995 on one training seed. Its budget exceeded the PPO baseline by one iteration (about 0.03% more samples).
- **P2 three-expert student.** I evaluated the DAgger student described in Section 6.5.
- **P3 RMA.** I used the pipeline in Section 4.1. The SO(3) teacher averaged 9.08 goals on the training range, clearing the required score of 8. I distilled the student using 147,456 new samples drawn entirely from that range.
- **P3 asymmetric PPO.** I trained the submitted P3 recipe (Section 4.4) on two training seeds. Only the critic received the physics parameters.

### 7.2 Results

| Task | Method | Mean over 5 evaluation seeds | Lowest evaluation-seed score |
|---|---|---:|---:|
| P2 `multi/so3_absolute` (worst object) | PPO, 147M samples, seed 1 / seed 2 | 5.10 / 4.87 | 4.98 / 4.75 |
| P2 `multi/so3_absolute` (worst object) | submitted P2 recipe (Section 3.8), training seed 1 | 5.32 | 4.92 |
| P2 `multi/so3_absolute` (worst object) | three-expert DAgger student, 8× data, training seed 1 (Section 6.5) | 5.64 | 5.44 |
| P3 `adapt/so3_absolute/ball` | RMA | 6.90 | 6.08 |
| P3 `adapt/so3_absolute/ball` | asymmetric PPO, seed 1 / seed 2 | 7.29 / 7.30 | 7.13 / 6.69 |

![Figure 33](figures/charts/chart_so3_extension.png)

*Figure 33. Mean goals reached with full SO(3) targets over five evaluation seeds. For P2, each evaluation seed contributes its worst-object score. For P3, it contributes the ball score. Black ticks mark the lowest evaluation-seed score for each run.*

On targets spanning arbitrary orientations, asymmetric PPO outscored RMA in P3 and dropped the ball less often (45% vs 50%). On the public yaw scenarios, asymmetric PPO also scored more goals but had a higher drop rate (30.3% vs 26.8%). [P3 SO(3) summary](evaluations/research_20261110/p3_so3_asymmetric_322.json)

**The submitted P2 recipe.** In both baseline PPO runs, the cube was the weakest object on every evaluation seed.

Before training on seed 1, I required the submitted recipe to beat the mean worst-object scores of both PPO runs to count as an improvement on that seed. It met that criterion, but its lowest evaluation-seed score fell 0.06 goals below the corresponding PPO minimum. The cylinder became the weakest object on three of the five evaluation seeds and the cube was weakest on the other two. [Evaluations](evaluations/research_20261110/p2_so3_v5recipe/)

Figure 33b shows how the submitted recipe changed performance by object. Cube scores rose from 5.10 and 4.87 goals in the two PPO runs to 5.63, while ball scores fell from about 9.9 to 8.4. The ball's drop rate rose from 14–16% to 29%, and the cylinder's rose from 16–26% to 33%. On yaw goals, the same recipe had reduced the drop rate for every object (Section 3.5).

![Figure 33b](figures/p2/p2_so3_per_object.png)

*Figure 33b. Mean goals per episode (a) and drop rate (b) for each object on `multi/so3_absolute`. Each result averages five evaluation seeds with 64 episodes per object per seed. The ball and cylinder drop more often with the submitted recipe than in either PPO baseline run. [Data](evaluations/report_sources_20261115/p2/p2_so3_per_object.json) · [Packaged seed-2 evaluations](evaluations/report_sources_20261115/p2/p2g_so3_v3recipe_s2_seed0.json) (companion files cover seeds 100–400)*

**Two failure replays.** For each cell, I reproduced all 64 official seed-0 episodes and selected the first that lasted at least 40 steps and ended in a drop. In P2 (packaged recipe, training seed 1), the cube tilted between the fingers and fell at step 43. In P3 (RMA), the ball turned, drifted toward the palm, and fell at step 66. Neither reached its first goal. The minimum orientation errors were 2.45 rad for the cube and 2.55 rad for the ball, against a tolerance of 0.4 rad. Across the full evaluation, the P2 cube averaged 5.10 goals with 44 drops in 320 episodes.

| P2 SO(3) cube, packaged recipe | P3 SO(3) ball, RMA |
|---|---|
| ![P2 SO(3) cube failure](evaluations/research_20261110/p2_so3_failure265/failure.gif) | ![P3 SO(3) ball failure](evaluations/research_20261110/p3_so3_failure273/failure.gif) |

*[P2 clip review](evaluations/research_20261110/p2_so3_video_review_265.md) · [P3 clip review](evaluations/research_20261110/p3_so3_video_review_273.md)*

### 7.3 What carried over from yaw goals

The P3 advantage carried over to arbitrary orientations. Both asymmetric PPO runs outscored RMA with an actor that used observation history and a critic that also saw the physics parameters.

In P2, the submitted recipe again raised the cube score, but the ball and cylinder dropped more often on full 3-D goals. The highest worst-object score came from a single student trained by separate object experts. This suggests that learning each object's manipulation skill may matter more here than balancing objects within a shared PPO update.

## 8. Videos

Each GIF below shows a checkpoint from `submission.yaml` pursuing automatic goals. The table also locates the student policies, human demonstrations, and failure replays.

| Problem | Cell or demonstration | Model | Location |
|---|---|---|---|
| P1 | `so3_absolute/ball`, `cube`, `cylinder` | `p1_ball_v3`, `p1_cube_v2`, `p1_cylinder_v3` | below |
| P2 | `multi/yaw_absolute` | `p2_v5` | below |
| P3 | `adapt/yaw_absolute/ball` | `p3_asym_v3` | below and Section 4.7 |
| Imitation learning | `so3_absolute/ball`, `multi/so3_absolute` | DAgger students | Section 6.8 |
| Human-video demonstrations | reconstruction, retargeting and physics replay | (no policy) | Section 6.7, Figures 27, 31 and 32 |
| Failure modes | P1, P2, P3 | as captioned | Section 5 and Section 4.7 |

Each P1 clip and the P2 mixed-pool playback cover 200 control steps. Each GIF below has a label strip identifying the cell, training run, iteration, and checkpoint. The labeling script adds the strip and re-encodes the GIF while preserving frame order and per-frame timing. The manifest, `labels.json`, pairs each labeled GIF with the SHA-256 hash of its source. [the original GIF provenance](evaluations/research_20261110/submission_gif_provenance_322.json) · [mixed-pool playback record](evaluations/research_20261110/p2_v5_485_provenance.json) · [`scripts/label_demo_gifs.py`](scripts/label_demo_gifs.py) · [`figures/demo/labels.json`](figures/demo/labels.json)

**P1 ball.** Cell `so3_absolute/ball`, run `p1g_ball_all_long_s2`, iteration 1499, checkpoint `models/p1_ball_v3.pt`.

![P1 ball](figures/demo/p1_ball.gif)

**P1 cube.** Cell `so3_absolute/cube`, run `p1g_cube_all_long`, iteration 1499, checkpoint `models/p1_cube_v2.pt`.

![P1 cube](figures/demo/p1_cube.gif)

**P1 cylinder.** Cell `so3_absolute/cylinder`, run `p1c_cyl_v2_cpuft`, iteration 2698, checkpoint `models/p1_cylinder_v3.pt`.

![P1 cylinder](figures/demo/p1_cylinder.gif)

**P2 mixed pool.** Cell `multi/yaw_absolute`, run `p2g_v4_balanced_gamma995_s1`, iteration 3000, checkpoint `models/p2_v5.pt`. The three hands in the foreground hold the ball, cube, and cylinder.

![P2 v5 mixed pool](figures/demo/p2_mixed_pool.gif)

**P3 unknown physics.** Cell `adapt/yaw_absolute/ball`, run `p3g_v3_asym305_s1`, iteration 999, checkpoint `models/p3_asym_v3.pt`. The clip shows 200 control steps with automatic goals. The clean CPU evaluation used this same checkpoint. [p3_v3_clean_cpu_grade_316.json](evaluations/research_20261110/p3_v3_clean_cpu_grade_316.json)

![P3 unknown physics](figures/demo/p3_adapt_ball.gif)

**Imitation learning.** The ball DAgger student runs on `so3_absolute/ball` (`models/il_ball_v2_dagger_raw_s1.pt`) and the multi-object DAgger student runs on `multi/so3_absolute`. Both GIFs and their provenance are in [Section 6.8](#68-demo).

### Interactive video (arrow keys)

YouTube (unlisted): **https://youtu.be/QZD6x-1TH-k**

In the recording, I set each target from the keyboard. The submitted P1 ball policy (`models/p1_ball_v3.pt` on `so3_absolute/ball`) controlled the fingers throughout. Each target stayed fixed until my next rotation command or episode reset.

**Reading the recording.** The video shows the first 69 seconds of the raw recording. As in the example on slide 17, the MuJoCo viewer is on the left and the live terminal on the right. An entry such as `frame 183: key 262 -> goal rotated +45 deg about z` identifies the command behind the change on screen.

**Keyboard controls**

| Key | Effect on the goal |
|---|---|
| ← / → | rotate the goal 45° about the world vertical axis (yaw) |
| ↑ / ↓ | rotate the goal 45° about the world y axis (pitch) |
| Q / E | rotate the goal 45° about the world x axis (roll) |
| P | pause or resume |
| Backspace | reset the episode from a new grasp |
| Esc | finish the recording |

- **World-frame rotations.** Each rotation key left-multiplies the current goal quaternion by the quaternion for a 45° rotation about the selected world axis.
- **Holding a target.** In official evaluation, reaching a goal triggers a new sample. In the interactive session, automatic sampling is disabled so the policy can reach a target and hold it until the next command.
- **Reading orientation error.** The thick coordinate axes above the ball show the target orientation and the thin axes show the ball's current orientation. The overlay displays their angular error in radians and the success tolerance (0.4 rad).
- **Following the key log.** Each rotation entry gives the frame number and the resulting target quaternion. Pause, reset, and finish appear as separate events.

**Recorded session.** The log covers 1,126 control steps (56.3 s of simulated time) and records `automatic_smoke: false`, the checkpoint's SHA-256 hash (`5bd2f7c4…`), and every key event. I issued 54 rotations across all three axes and reset the episode twice. Early on, I waited for the ball to reach one target. Later I changed targets in succession while the ball was still turning. [`evaluations/interactive_video/`](evaluations/interactive_video/)

**Running the interactive demo.** UniLab's standard keyboard commander controls velocity. My script loads the submitted checkpoint and configuration overlay, opens the passive MuJoCo viewer, and converts key presses into target orientations. It disables automatic goal resampling after success and writes the keyboard-selected orientation at each control step. [`student/interactive.py`](src/hw2_dexhand/student/interactive.py)

```bash
uv run --project ../UniLab --no-sync python -m hw2_dexhand.student.interactive --cell so3_absolute/ball \
  --checkpoint models/p1_ball_v3.pt --config configs/selected/p1_ball_v3.yaml \
  --step-degrees 45 --seconds 240 --output interactive_ball.mp4 --event-log interactive_ball_keys.jsonl
```

## AI usage

I describe how I used AI during this assignment in [AI_history.md](AI_history.md).

## References

- Chen, Badrinarayanan, Lee, Rabinovich. *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks.* ICML 2018.
- Chen, Xu, Agrawal. *A System for General In-Hand Object Re-Orientation.* CoRL 2021.
- Dasari, Gupta, Kumar. *Learning Dexterous Manipulation from Exemplar Object Trajectories and Pre-Grasps.* ICRA 2023.
- Handa et al. *DeXtreme: Transfer of Agile In-hand Manipulation from Simulation to Reality.* ICRA 2023.
- Hessel, Soyer, Espeholt, Czarnecki, Schmitt, van Hasselt. *Multi-task Deep Reinforcement Learning with PopArt.* AAAI 2019.
- Kumar et al. *Adapting Rapid Motor Adaptation for Bipedal Robots.* IROS 2022.
- Kumar, Fu, Pathak, Malik. *RMA: Rapid Motor Adaptation for Legged Robots.* RSS 2021.
- Li et al. *Learning Agile Skills via Adversarial Imitation of Rough Partial Demonstrations.* CoRL 2022.
- Lugaresi et al. *MediaPipe: A Framework for Building Perception Pipelines.* arXiv 2019.
- Nahrendra, Yu, Myung. *DreamWaQ: Learning Robust Quadrupedal Locomotion with Implicit Terrain Imagination via Deep Reinforcement Learning.* ICRA 2023.
- Nair et al. *Overcoming Exploration in Reinforcement Learning with Demonstrations.* ICRA 2018.
- Ng, Harada, Russell. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping.* ICML 1999.
- OpenAI et al. *Learning Dexterous In-Hand Manipulation.* IJRR 2020 (arXiv 2018).
- OpenAI et al. *Solving Rubik's Cube with a Robot Hand.* arXiv 2019.
- Pavlakos et al. *Reconstructing Hands in 3D with Transformers.* CVPR 2024.
- Peng, Abbeel, Levine, van de Panne. *DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills.* SIGGRAPH 2018 (2018a).
- Peng, Andrychowicz, Zaremba, Abbeel. *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization.* ICRA 2018 (2018b).
- Peng, Ma, Abbeel, Levine, Kanazawa. *AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control.* SIGGRAPH 2021.
- Petrenko et al. *DexPBT: Scaling up Dexterous Manipulation for Hand-Arm Systems with Population Based Training.* RSS 2023.
- Pinto, Andrychowicz, Welinder, Zaremba, Abbeel. *Asymmetric Actor Critic for Image-Based Robot Learning.* RSS 2018.
- Qi et al. *General In-Hand Object Rotation with Vision and Touch.* CoRL 2023.
- Qi, Kumar, Calandra, Ma, Malik. *In-Hand Object Rotation via Rapid Motor Adaptation.* CoRL 2022.
- Qin et al. *DexMV: Imitation Learning for Dexterous Manipulation from Human Videos.* ECCV 2022.
- Rajeswaran et al. *Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations.* RSS 2018.
- Ross, Gordon, Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.* AISTATS 2011.
- Sagawa, Koh, Hashimoto, Liang. *Distributionally Robust Neural Networks for Group Shifts.* ICLR 2020.
- Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv 2017.
- Torabi, Warnell, Stone. *Behavioral Cloning from Observation.* IJCAI 2018.
- Torabi, Warnell, Stone. *Generative Adversarial Imitation from Observation.* arXiv 2018.
- Yang et al. *AnyRotate: Gravity-Invariant In-Hand Object Rotation with Sim-to-Real Touch.* CoRL 2024.
- Yin et al. *Rotating without Seeing: Towards In-hand Dexterity through Touch.* RSS 2023.
- Yu, Tan, Liu, Turk. *Preparing for the Unknown: Learning a Universal Policy with Online System Identification.* RSS 2017.
- Zhang. *A Flexible New Technique for Camera Calibration.* IEEE TPAMI 2000.
- Zhang, Bazarevsky, Vakunov, Tkachenka, Sung, Chang, Grundmann. *MediaPipe Hands: On-device Real-time Hand Tracking.* arXiv 2020.
