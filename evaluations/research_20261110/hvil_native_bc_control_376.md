# Native simulation BC control for the video-label diagnostic

> Capture correction, 2026-11-12. The video-style comparison rows below used a stale ball quaternion in the original pose capture. The native control reads the official observation directly, including its true goal and velocity. The [follow-up observation ablation](hvil_observation_ablation_381.md) rechecks the native rows against the corrected capture and reports the corrected video-style comparisons.

The comparison in [the video-label diagnostic](hvil_kinematic_label_diagnostic_370.md) used reconstructed observations and sliding hindsight goals for both fits. The first control here restores the complete native policy observation, including the simulator's integrated position target, velocities and original task goal. It keeps the clipped expert labels and takes from the expert-label arm.

## Matched data and fit

The official CPU expert capture was repeated with the same checkpoint, 64 slots, 400 control steps and seed 23019. All 64 takes reproduced the original valid flags and each valid row's times, joint angles, ball pose, raw action, joint target and fingertip contact exactly. The native dataset retained the identical 23,792 row indices, 16-dimensional clipped action labels and take IDs. It has 115 observation columns. The fit uses the same overlay, CPU, training seed 1, take-disjoint split, 20 epochs and batch size 1,024. Its best validation MSE was 0.2238, compared with 0.3985 for the video-style observations with the same expert labels.

## Official CPU rollouts

Each cell has 64 episodes for the listed evaluation base seed. The parentheses give the drop rate.

| BC observations / action label | Seed 0 goals/ep (drop) | Seed 100 goals/ep (drop) |
|---|---:|---:|
| Video-style, inverse-kinematic labels | 0.01563 (98.44%) | 0.00000 (100.00%) |
| Video-style, clipped expert labels | 0.00000 (98.44%) | 0.00000 (100.00%) |
| Native simulation and task goal, clipped expert labels | **1.09375 (64.06%)** | **1.23438 (62.50%)** |

Both native seeds exceed the 0.1 goals-per-episode diagnostic floor. Across the two evaluations, mean episode time rises from 0.673 s for the video-style expert-label arm to 8.656 s with native inputs. The two native evaluations are still tier 0. A seed-0 failure replay shows a grasp that persists for 58 steps in one episode, with orientation error remaining near 2 rad in its final 45 frames. The ball's centre is at 0.1275 m in the last pre-terminal frame, just above the official drop height of 0.125 m.

The control establishes that this data and BC budget can produce measurable progress with the full native input. It restores several inputs together. The result leaves open the contributions of the reconstructed joint targets, estimated velocities and sliding goal. The next comparison can hold the expert labels fixed and replace one input group at a time. This experiment uses simulated demonstrations only.

## Reproduction and evidence

Use the same capture command as the prior diagnostic, with a separate output directory, then run `scripts.native_video_bc_control` through the workbench with `--reference` set to the original paired `expert.pt`, and both `--original-takes` and `--native-takes`. Fit the resulting dataset with `hw2_dexhand.student.distill fit --mode bc --action-target raw --epochs 20 --batch-size 1024 --seed 1` and the matching overlay. The stored expert labels have already been clipped.

- Native data SHA-256: `9612b95cb4dd04e7b9baa308a467a00c66d8eb70e7a826c0b9f842318ca9e7ac`.
- Official result in `HW2/records/research_plan/hvil_native_bc_seed0_376.json` (SHA-256 `0763b794a61fa25726f0810ad170e0b530a83637f7ef1e64956b0a83bace7de1`).
- Official result in `HW2/records/research_plan/hvil_native_bc_seed100_376.json` (SHA-256 `10fde734a9658f1adf6b45a9fec77ae0a4b64db7149497fd3ecefafa4004bb60`).
- Capture, alignment, fit and visual replay are in `HW2/records/research_plan/hvil_native_*_376.log` and `hvil_native_bc_video_376/`.
