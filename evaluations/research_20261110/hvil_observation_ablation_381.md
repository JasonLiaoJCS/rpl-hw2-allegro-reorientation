# Which reconstructed observation groups matter for video BC?

## Matched design

The native simulation baseline in [the first control](hvil_native_bc_control_376.md) reached 1.1640625 goals per episode across official evaluation seeds 0 and 100. We fixed the diagnostic cutoff at half that mean (0.58203125) before the new fits. The three independent replacements change one block in the 115-column **training** observation: goal quaternion (4 columns), integrated joint target history (48), or object velocity (6). Labels are the same clipped expert commands and the 23,792 rows, take split, CPU fit, seed 1, 20 epochs and batch size 1,024 are fixed. The official evaluator supplies the normal simulator observation to all fitted policies. A performance change can therefore include a training-to-evaluation observation mismatch.

## Simulation capture correction

The original capture kept a view of the first ball quaternion. Joint angles and ball position were sampled live, but reconstructed angular velocities were effectively zero and the sliding goal was the identity. The capture now queries the live quaternion on every step and checks the resulting goal-relative quaternion against the official actor observation. The fresh 64-take capture reproduced all valid timestamps, joint angles, ball positions, raw expert actions, true joint targets and fingertip contacts. The previously published joint/label diagnostic still uses those unchanged signals.

The native and target-only dataset tensors match the prior ones exactly, including all observations, labels and take IDs. The corrected one-second sliding goal has mean relative angle 1.469 rad, compared with 1.621 rad for the native goal. Corrected finite-difference angular velocity MAE is 0.218, 0.235 and 0.249 rad/s across the three world axes, with Pearson correlations 0.944, 0.963 and 0.979. Only the affected goal, velocity and full video-observation fits were repeated. The original output files and flawed results are kept separately.

## Official single-group results

Each base seed uses 64 episodes. Parentheses give the drop rate.

| Training input group replaced | Seed 0 goals/ep (drop) | Seed 100 goals/ep (drop) | Mean goals/ep | Below 0.58203 |
|---|---:|---:|---:|---|
| Native baseline | 1.09375 (64.06%) | 1.23438 (62.50%) | 1.16406 | No |
| goal | 0.68750 (70.31%) | 1.07813 (62.50%) | 0.88281 | No |
| target | 0.01563 (75.00%) | 0.00000 (85.94%) | 0.00781 | Yes |
| velocity | 0.85938 (56.25%) | 1.32813 (54.69%) | 1.09375 | No |

The reconstructed integrated target history is the only replacement that crosses the predeclared loss cutoff. Its mean is 0.00781 goals per episode. The hindsight-goal arm still loses about 0.28 goals relative to the native arm and the velocity arm loses about 0.07. These two-seed results leave open the effect of the same substitutions with other training budgets or real video. Because the target arm crosses the cutoff, the conditional two-group interaction run was unnecessary.

The isolated target replacement keeps the live goal and native object velocities. A seed-0 replay confirms the fitted policy can move its fingers and briefly hold the ball; one illustrated grasp drops at step 24. The experiment identifies target-history reconstruction as a bottleneck in this matched setup. It cannot establish the performance of a target-offset estimator until that correction is trained and tested.

## Corrected full video-observation rerun

Both policies below train on all corrected reconstructed observations. Only their action labels differ.

| Training action labels | Seed 0 goals/ep (drop) | Seed 100 goals/ep (drop) | Mean episode seconds |
|---|---:|---:|---:|
| Clipped expert | 0.03125 (78.13%) | 0.03125 (85.94%) | 4.256 |
| Inverse kinematic | 0.01563 (100.00%) | 0.00000 (100.00%) | 0.469 |

The clipped-expert arm holds the ball longer in this run, but both arms stay near zero goals and tier 0. These results supersede the two original video-style BC scores in the capture diagnostic. No real-video training was used. The held-goal conversion also completed on four corrected takes (1,439 examples).

## Reproduction

Use the P1 expert and overlay with `video_demonstrations capture-expert --envs 64 --steps 400 --seed 23019`, then build the clipped-expert video-style and native datasets with `scripts.video_label_diagnostic` and `scripts.native_video_bc_control`. Run `scripts.video_observation_ablation` with `--native`, `--video` (clipped expert arm) and `--out-dir`. It checks the config and reference SHA-256, actions, take IDs, and exact substituted columns. Fit each dataset with the same BC settings and evaluate `so3_absolute/ball` on CPU. Logs and raw evaluator JSON are stored under `HW2/records/research_plan`. Corrected results carry the suffix `381fix`; the target-only result carries `381` because the underlying data were identical.
