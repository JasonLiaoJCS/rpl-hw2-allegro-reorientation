# How much action information is lost when reconstructing video labels?

> Capture correction, 2026-11-12. The original simulation capture held ball orientation at its first frame, making its sliding goal and reconstructed angular velocity invalid. The original video-style BC scores below are retained as a record of that run. The action-label and joint-target errors only use measured joint positions, expert commands, targets and contact. The [follow-up observation ablation](hvil_observation_ablation_381.md) reports the corrected capture and scores.

## Protocol

A frozen P1 ball expert (`models/p1_ball_v3.pt`, official CPU MuJoCo) ran 64 slots for 400 control steps with collection seed 23019. Capture retains only each slot's first episode and stores the simulator's pre-step target, the raw expert command and four fingertip contact bits alongside the video-style pose arrays. The comparator clips the recorded expert action to the same [−1, 1] domain as the inverse label. The first two steps and the last 20 valid steps in each take are excluded by the three-frame history and one-second sliding goal. All 64 takes contributed, yielding 23,792 matched examples.

| Joint | Clipped command MAE | Command Pearson r | Target MAE (rad), all | Target MAE (rad), contact | Signed target gap (rad), contact | Signed target gap (rad), no contact |
|---|---:|---:|---:|---:|---:|---:|
| ffj0 | 0.622 | 0.468 | 0.088 | 0.103 | -0.088 | -0.027 |
| ffj1 | 0.726 | 0.290 | 0.075 | 0.084 | 0.038 | 0.007 |
| ffj2 | 0.633 | 0.427 | 0.083 | 0.086 | -0.007 | 0.014 |
| ffj3 | 0.590 | 0.482 | 0.084 | 0.087 | -0.008 | 0.007 |
| mfj0 | 0.730 | 0.267 | 0.080 | 0.095 | -0.028 | 0.007 |
| mfj1 | 0.629 | 0.507 | 0.100 | 0.131 | 0.111 | 0.030 |
| mfj2 | 0.596 | 0.478 | 0.095 | 0.095 | 0.043 | 0.021 |
| mfj3 | 0.567 | 0.499 | 0.097 | 0.100 | 0.019 | 0.012 |
| rfj0 | 0.670 | 0.394 | 0.089 | 0.104 | 0.079 | 0.025 |
| rfj1 | 0.732 | 0.279 | 0.070 | 0.085 | 0.012 | 0.004 |
| rfj2 | 0.607 | 0.457 | 0.095 | 0.105 | -0.043 | 0.016 |
| rfj3 | 0.558 | 0.513 | 0.097 | 0.116 | 0.004 | 0.011 |
| thj0 | 0.719 | 0.306 | 0.068 | 0.076 | 0.008 | -0.003 |
| thj1 | 0.624 | 0.468 | 0.083 | 0.097 | -0.020 | -0.015 |
| thj2 | 0.640 | 0.413 | 0.090 | 0.096 | -0.035 | 0.015 |
| thj3 | 0.613 | 0.452 | 0.087 | 0.094 | -0.015 | 0.010 |

The signed gap is true target minus reconstructed target. A fingertip contact bit applies to that digit's four joints. Mean command MAE across joints is 0.641 and mean per-joint correlation is 0.419. The expert saturates 76.9% of command components, compared with 39.4% for the inverse labels. Target MAE is 0.0865 rad overall, 0.0971 rad on contacting digits and 0.0803 rad on other digits. On contacting digits the mean of the per-joint target-to-measured-angle MAEs is 0.091 rad for the expert and 0.010 rad for the reconstruction. The reconstruction closely follows the observed angles and loses much of the target deflection present during contact.

[Per-joint and take-level evidence](hvil_kinematic_label_diagnostic_370.json)

## Matched short behavior-cloning comparison

Both BC fits use identical 115-column observations, episode-disjoint take split, model, training seed 1, 20 epochs and batch size 1,024. Only the label tensor changes. The selected checkpoints are the minimum validation-MSE checkpoint from each fit. Each official CPU score below uses 64 episodes.

| Action label | Evaluation base seed | Goals / episode | Drop rate | Mean episode seconds |
|---|---:|---:|---:|---:|
| Clipped expert | 0 | 0.00000 | 98.44% | 0.840 |
| Clipped expert | 100 | 0.00000 | 100.00% | 0.507 |
| Inverse kinematic | 0 | 0.01563 | 98.44% | 1.347 |
| Inverse kinematic | 100 | 0.00000 | 100.00% | 0.991 |

Both policies fail quickly. One inverse-label episode reaches a single goal across 128 episodes, while the expert-label fit reaches zero. This experiment cannot rank the label methods by task success. Their validation MSEs (0.3985 for expert, 0.0507 for inverse) compare prediction against different targets. The smaller inverse error is consistent with easier-to-predict commands and provides no evidence of a better controller. For a future decomposition, an aligned control with exact simulated observations, original task goals and clipped expert labels can establish whether this small BC budget is sufficient before testing target or goal substitutions one at a time.

Official evaluation JSONs and fit logs are in the local `records/research_plan/hvil_{expert,kinematic}_bc_seed{0,100}_370.json` and `hvil_bc_{expert,kinematic}_370.log`. The separate held-goal conversion smoke used four simulated takes, retained 1,439 examples, and preserved the mode and random seed in the dataset. Its goal switching and terminal pause are covered by a regression test. Held goals were not used in these two BC fits.

## Proposed simulation-only correction

The signed target gap changes with joint and contact. For example, on contact the middle proximal joint `mfj1` has a mean gap of +0.111 rad (vs +0.030 rad without contact), while index base joint `ffj0` has −0.088 rad (vs −0.027 rad). A shared offset across all joints would miss these directions. A first correction can fit a regularized per-joint target residual on **simulated** expert takes, using inputs also available after retargeting, such as hand angles, recent changes, and fingertip-to-sphere distance. Compare its held-out error with the no-offset baseline, splitting by take. Clip the corrected desired target to the Allegro limits, apply the official action scale, and test grasp retention in a CPU replay before fitting a policy. Contact sensors and expert targets remain diagnostic labels. This proposal has no implementation or measured benefit in this experiment.

## Reproduction

Use `hw2_dexhand.student.video_demonstrations capture-expert --envs 64 --steps 400 --seed 23019` with the P1 v3 checkpoint and overlay, then `scripts.video_label_diagnostic --takes ... --config ... --out ...` through the HW2 workbench. The generated `expert.pt` and `kinematic.pt` use identical kinematic observations, take splits and sliding hindsight goals. Only their action labels differ. This controls the labels under a video-like observation stream. It leaves the expert labels conditioned on the expert's original live target and goal, which are absent or relabelled in the shared input. It therefore does not measure how BC would perform with the full original simulator observations.
