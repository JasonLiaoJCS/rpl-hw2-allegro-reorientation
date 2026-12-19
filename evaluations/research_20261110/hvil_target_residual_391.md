# Per-joint target correction from simulated video poses

The target-history replacement in [the single-group test](hvil_observation_ablation_381.md) reduced the short BC policy from 1.16406 to 0.00781 goals per episode. We tested a correction fitted on the same simulated takes, using only inputs recoverable after hand and ball retargeting.

## Method and split

The baseline reproduces the kinematic target history using the official joint limits and maximum target change of 0.041666667 rad per control step. At each frame, four fingertip-to-ball gaps come from Allegro forward kinematics, the capsule fingertip geometry and the retargeted ball position. Inputs are joint angles, backward finite differences, those gaps and their backward differences, and proximity-weighted joint angles and velocities. The model has one ridge-regression output per joint, with coefficient 0.01 on standardised features. The training label is the recorded simulator target minus the baseline target. No contact bit, simulator velocity or true target enters the correction at inference.

The corrected desired target is the baseline plus the predicted residual. The output remains inside the joint limits and changes by at most the official action scale from its previous value. The regressor fits 20,390 rows from 55 takes. The other 3,402 rows from nine takes are held out, using the same take split as the downstream BC experiment. On those rows, the mean absolute current-target error falls from 0.08480 to 0.04153 rad (51.0% lower). Each of the 16 joints has lower held-out MAE. These are simulated pose measurements.

## BC comparison protocol

The new arm replaces only the target-history columns [48:96] of the native training observations with the corrected values. It uses the same 23,792 rows, clipped expert actions, original task goals, native velocities, CPU, take split, training seed 1, 20 epochs and batch size 1,024. The predeclared criterion is a mean of at least 0.58203125 goals per episode over official evaluation seeds 0 and 100, 64 episodes each. The evaluator uses its normal observation stream.

## Official CPU results

Parentheses give drop rates. Each seed contributes 64 episodes.

| Target history in BC training | Seed 0 goals/ep (drop) | Seed 100 goals/ep (drop) | Mean goals/ep |
|---|---:|---:|---:|
| Native simulation | 1.09375 (64.06%) | 1.23438 (62.50%) | 1.16406 |
| Kinematic reconstruction | 0.01563 (75.00%) | 0.00000 (85.94%) | 0.00781 |
| Reconstruction with ridge residual | 0.17188 (56.25%) | 0.09375 (59.38%) | 0.13281 |

The residual improves held-out target accuracy and raises the goals-per-episode average over the uncorrected kinematic arm. The corrected policy still misses the prespecified 0.58203 threshold and both seeds are tier 0. Its drop rate is lower than the two controls in these rollouts. The policy can hold the ball for longer without achieving enough goals. This result concerns a simulated, fixed-budget diagnostic. The remaining work on the captured real videos can assess retargeting and replay independently.

The corrected dataset SHA-256 is `c8ec2ce53f4a13b7621b5628e7e6ce780b4759a0e32ee92ff584681f92546bb0`. In that tensor all non-target observation columns, labels and take IDs match the native dataset exactly. The maximum stored target increment is 0.04166675 rad after float32 rounding.
- Official seed 0 JSON SHA-256 `4b02274af12b2cee686ff770e2ce382afb6531af27d5950fa00c8fb7cca6f529`.
- Official seed 100 JSON SHA-256 `09553cfc4ebb127daefdc7ca94d54606fb0688724e6ec1f881e893a187c7ad1a`.

## Reproduction

`scripts.video_target_residual` accepts the corrected simulated take directory, the native dataset, the matching target-only dataset and the P1 overlay. It checks the source hashes and reconstructs the original 48 columns before fitting. The generated `corrected.pt` uses the usual BC format, `ridge_model.npz` preserves the fit, and `diagnostic.json` gives each joint's validation error. Output data, fit logs and evaluator JSON are in the local `HW2/human_video_il/smoke_391/` and `HW2/records/research_plan/hvil_*_391` files.
