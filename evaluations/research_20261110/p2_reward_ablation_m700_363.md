# P2 reward ablation at checkpoint 700

Each row uses the official CPU `multi/yaw_absolute` evaluator, with 64 episodes per object. Cell values are goals per episode / drop rate. The last column is the minimum of the three object means, which was checked against `score.value` in every source JSON.

| Reward | Eval seed | Ball | Cube | Cylinder | Worst object / goals |
|---|---:|---:|---:|---:|---:|
| Packaged reward | 0 | 16.531 / 35.9% | 4.313 / 46.9% | 7.203 / 53.1% | cube / 4.313 |
| Packaged reward | 100 | 13.281 / 53.1% | 4.156 / 50.0% | 6.031 / 51.6% | cube / 4.156 |
| Packaged reward | 200 | 14.234 / 46.9% | 4.500 / 45.3% | 5.703 / 53.1% | cube / 4.500 |
| Packaged reward | 300 | 16.781 / 32.8% | 4.719 / 54.7% | 7.328 / 59.4% | cube / 4.719 |
| Packaged reward | 400 | 15.656 / 40.6% | 3.750 / 50.0% | 5.922 / 60.9% | cube / 3.750 |
| All three additions | 0 | 1.891 / 100.0% | 0.938 / 100.0% | 1.094 / 98.4% | cube / 0.938 |
| All three additions | 100 | 2.219 / 100.0% | 1.203 / 96.9% | 1.156 / 98.4% | cylinder / 1.156 |
| All three additions | 200 | 2.297 / 100.0% | 1.156 / 98.4% | 0.641 / 98.4% | cylinder / 0.641 |
| All three additions | 300 | 1.953 / 100.0% | 1.297 / 100.0% | 0.844 / 98.4% | cylinder / 0.844 |
| All three additions | 400 | 2.469 / 100.0% | 1.141 / 100.0% | 1.203 / 96.9% | cube / 1.141 |
| Progress only | 0 | 11.953 / 62.5% | 4.813 / 50.0% | 6.766 / 54.7% | cube / 4.813 |
| Progress only | 100 | 12.422 / 60.9% | 3.563 / 48.4% | 6.016 / 56.3% | cube / 3.563 |
| Progress only | 200 | 11.609 / 70.3% | 4.625 / 43.8% | 7.047 / 46.9% | cube / 4.625 |
| Progress only | 300 | 12.141 / 62.5% | 3.141 / 48.4% | 6.609 / 54.7% | cube / 3.141 |
| Progress only | 400 | 12.016 / 65.6% | 3.609 / 54.7% | 6.984 / 57.8% | cube / 3.609 |
| Drop only | 0 | 15.109 / 26.6% | 4.766 / 35.9% | 5.219 / 39.1% | cube / 4.766 |
| Drop only | 100 | 14.141 / 43.8% | 4.016 / 40.6% | 5.891 / 39.1% | cube / 4.016 |
| Drop only | 200 | 16.000 / 31.3% | 4.297 / 43.8% | 5.984 / 54.7% | cube / 4.297 |
| Drop only | 300 | 14.656 / 37.5% | 3.000 / 45.3% | 5.953 / 46.9% | cube / 3.000 |
| Drop only | 400 | 15.406 / 26.6% | 3.969 / 42.2% | 6.906 / 45.3% | cube / 3.969 |
| Action rate only | 0 | 1.172 / 100.0% | 0.781 / 98.4% | 0.625 / 98.4% | cylinder / 0.625 |
| Action rate only | 100 | 1.203 / 100.0% | 0.781 / 100.0% | 0.594 / 98.4% | cylinder / 0.594 |
| Action rate only | 200 | 1.141 / 100.0% | 0.906 / 98.4% | 0.594 / 100.0% | cylinder / 0.594 |
| Action rate only | 300 | 0.953 / 98.4% | 0.500 / 100.0% | 0.469 / 100.0% | cylinder / 0.469 |
| Action rate only | 400 | 0.906 / 100.0% | 0.891 / 100.0% | 0.641 / 100.0% | cylinder / 0.641 |

| Reward | Mean of five worst-object means | Minimum across seeds | Maximum across seeds |
|---|---:|---:|---:|
| Packaged reward | 4.28750 | 3.750 | 4.719 |
| All three additions | 0.944 | 0.641 | 1.156 |
| Progress only | 3.950 | 3.141 | 4.813 |
| Drop only | 4.00938 | 3.000 | 4.766 |
| Action rate only | 0.58438 | 0.469 | 0.641 |

Under the preregistered rule, the cutoff for a single reward addition is half the packaged mean, 2.14375 goals per episode. Action rate alone crosses that failure cutoff at 0.58438, while progress and drop alone remain above it. The cylinder is worst at all five action-rate seeds and all three objects drop in 98.4–100% of episodes. The cube remains the limiting object in all five seeds for the packaged, progress-only and drop-only runs. These results cover one training seed per variant and five evaluation seed groups.

Source file stems in `HW2/records/research_plan/results/`: `p2g_base_m700_seed`, `p2g_shaped_m700_seed`, `p2g_rew_progress_m700_seed`, `p2g_rew_drop_m700_seed`, `p2g_rew_actionrate_m700_seed` plus `0`, `100`, `200`, `300` or `400` and `.json`. The comparison follows the checkpoint and cutoff in the 11/12 10:55 research plan entry. Model selection follows the separate submission criteria.

## Why the action-rate checkpoint underperformed

Both arms replayed official CPU seed 0. Across all six object-by-arm cells, every episode record matched the original evaluator. Statistics below include each live step through termination, excluding post-reset steps. Applied command refers to the actor output clipped to [−1, 1], before multiplication by the action scale and joint-limit clipping.

| Object | Mean absolute applied command, packaged → rate | Mean absolute applied change per step, packaged → rate | Rate-only command saturation | Rate-only weighted penalty / net reward per step, before dt | Magnitude / net |
|---|---:|---:|---:|---:|---:|
| ball | 0.949 → 0.905 | 0.503 → 0.341 | 81.1% | -1.856 / 18.837 | 9.9% |
| cube | 0.930 → 0.890 | 0.550 → 0.228 | 78.5% | -0.825 / 5.551 | 14.9% |
| cylinder | 0.936 → 0.896 | 0.522 → 0.214 | 79.9% | -0.768 / 6.585 | 11.7% |

The official `action_rate_l2` penalizes changes in **raw** policy output before the integrated action clips it. The rate-only actor still issues large applied commands, with mean magnitudes 0.890–0.905, and clips 78.5–81.1% of components. Its applied commands change less between steps, especially on the cube and cylinder. Nearly every evaluation episode ends in a drop, including all 64 ball episodes at seed 0. The observed failure is frequent loss of grasp alongside smoother commands. The rollouts do not establish that the penalty prevented a specific corrective action.

The original GPU training logs and TensorBoard contain total reward only. The mean logged training reward over iterations 650–700 was 6.004 for the rate-only run and 109.053 for the packaged run. The exact action-rate share during GPU training is unavailable. The last two columns instead come from the unchanged seed-0 CPU trajectories, instrumented with the rate-only training reward. Weighted by active CPU rollout steps, the magnitude of the penalty was 11.6% of net reward. The evaluation-only audit is reproduced with `scripts.p2_reward_action_diagnostic`. Raw summaries are in the local `records/research_plan/p2_{actionrate,baseline}_observer_370.json` files.
