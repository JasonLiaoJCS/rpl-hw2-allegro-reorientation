# P3 follow-up on history use and physics information

## Nonlinear probes on frozen actors

The same CPU MuJoCo collection and slot holdout as the [ridge study](representation_probe_349.md) were used for both frozen actors. The 64-unit SiLU regressor fits all reset ages for 20 epochs. The table evaluates held-out observations at age ≥20, weighting episodes equally. Its paired controls use the same regressor with episode-shuffled training labels and a constant training mean. The JSON files preserve all age windows, controls, checkpoint hashes and row counts. Each rollout contains 122,880 observations, with 279 completed episodes for v3 and 253 for RMA v2, plus 192 episode prefixes per model. Labels are the actual sampled parameters from the reset buffers.

| Model and features | Mass R² | Friction R² | COM x | COM y | COM z | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Asymmetric PPO, input | 0.114 | −0.018 | −0.068 | 0.043 | −0.053 | 0.254 |
| Asymmetric PPO, hidden 1 | 0.142 | 0.004 | −0.070 | −0.031 | −0.074 | 0.176 |
| Asymmetric PPO, hidden 2 | 0.047 | −0.022 | −0.045 | −0.021 | −0.058 | 0.039 |
| RMA v2, input | 0.208 | −0.123 | −0.002 | −0.037 | −0.031 | 0.355 |
| RMA v2, hidden 1 | 0.176 | −0.057 | −0.041 | −0.035 | −0.027 | 0.202 |
| RMA v2, hidden 2 | 0.065 | −0.029 | −0.034 | −0.066 | −0.074 | 0.021 |
| RMA v2, 8-D estimated context | 0.172 | 0.012 | −0.010 | −0.018 | −0.006 | 0.214 |

The small nonlinear probe recovers part of the variation in mass and motor gain from early features and the RMA context. The fitted probe has little predictive power for these parameters at the final hidden layer, and little or none for friction and COM there. This conclusion is limited to the two probe families, available data, and the held-out slots. The two policies collected their own trajectories, so input-layer differences between policies may reflect how they move as well as what is observable. The ridge study's pre-registered age-20 gate fits specifically on age ≥20. It is a distinct fitting protocol from the all-age MLP.

- [Asymmetric PPO nonlinear scores and behavior](p3_v3_nonlinear_probe_352.json)
- [RMA v2 nonlinear scores and behavior](p3_rma_v2_nonlinear_probe_352.json)

## Action and tracking statistics

Among age ≥20 observations, the highest versus lowest gain quartile shows a smaller mean absolute joint tracking error for both v3 (0.0866 vs 0.1095 rad) and RMA v2 (0.0865 vs 0.1072 rad). The applied command magnitude averages about 0.99 on a scale clipped to [−1, 1] in each quartile. For v3, the mean step-to-step command change for the highest versus lowest mass quartile is 0.4046 vs 0.4030, and for friction it is 0.4045 vs 0.4011. For RMA v2 the corresponding values are 0.3887 vs 0.3781 and 0.3832 vs 0.3748. These are rollout associations. Gain can change tracking error directly through the actuator, and the statistics also depend on which episodes survive to age 20.

The matched-reset v3 experiment starts each arm from the same seed (23019) and requires its initial actor observation to match. Friction, COM and gain remain fixed in the mass comparisons. The table reports RMS post-clamp command differences. Each curve uses pairs still in their first episode at that step. This leaves 58 large-mass pairs and 63 small-mass pairs at step 50.

| Step | Mass 0.5 vs 1.5 | Mass 0.98 vs 1.02 | Friction 0.6 vs 1.4 |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | 0.0069 | 0.0003 | 0.0024 |
| 5 | 0.3223 | 0.0763 | 0.1401 |
| 10 | 0.6141 | 0.3466 | 0.4960 |
| 20 | 1.0243 | 0.8648 | 0.8975 |
| 50 | 1.3583 | 1.3249 | 1.3328 |

The early mass difference is larger for the wider intervention. By step 50 even the ±2% perturbation leads to substantially different trajectories and commands. The late action divergence alone cannot establish system identification. All scales in this intervention are within the packaged training ranges.

- [Wide interventions](p3_v3_behavior_probe_349.json)
- [Small mass intervention](p3_v3_small_mass_probe_356.json)

## History ablation on the official public scenarios

The seed-0 evaluator runs 64 episodes per scenario and arm, using the frozen actor, the official CPU physics and the unmodified reward, success and termination logic. The intervention is applied only to the actor observation at inference time. The current goal and current sensor readings are identical to what the environment supplies in every arm.

- **Original** uses the recorded ten-frame history.
- **Repeat current** fills all ten history positions with the latest frame of each sensor term.
- **Same-scenario donor** replaces the oldest nine frames with a donor rollout from the same public scenario. The scenario defines a distribution, so the donor can still have a different exact parameter draw.
- **Other-scenario donor** uses the same procedure with an in-range donor for each public variation and a heavy donor for the in-range case.

Donors use a separate rollout seed (7001). The lookup matches episode age and chooses the nearest current frame over 35 sensor values, standardized by the donor bank's dispersion. It preserves the current goal and latest sensor frame, but can break temporal consistency. The two donor arms therefore help assess how much disruption comes from inserting a foreign trajectory into the history.

Results are goals per episode / drop rate. The original arms reproduce the prior public evaluation exactly for all eight scenarios of both actors. All 4,096 episodes were recorded, and every donor lookup had a candidate of the requested age.

### Asymmetric PPO v3

| Public scenario | Original | Repeat current | Same-scenario donor | Other-scenario donor |
|---|---:|---:|---:|---:|
| in_range | 24.14 / 18.8% | 9.94 / 71.9% | 2.36 / 100.0% | 3.66 / 96.9% |
| light | 24.41 / 18.8% | 14.86 / 53.1% | 4.53 / 96.9% | 3.11 / 98.4% |
| heavy | 16.97 / 48.4% | 3.84 / 90.6% | 2.28 / 100.0% | 1.42 / 100.0% |
| slippery | 18.98 / 46.9% | 6.11 / 89.1% | 2.64 / 100.0% | 2.69 / 100.0% |
| sticky | 26.19 / 14.1% | 12.98 / 65.6% | 2.94 / 100.0% | 2.66 / 98.4% |
| off_center | 19.34 / 32.8% | 8.23 / 78.1% | 2.58 / 100.0% | 2.81 / 100.0% |
| weak_motor | 17.53 / 28.1% | 9.47 / 53.1% | 2.91 / 92.2% | 2.38 / 96.9% |
| strong_motor | 24.11 / 34.4% | 8.36 / 90.6% | 2.39 / 100.0% | 2.97 / 100.0% |
| **Mean** | 21.46 / 30.3% | 9.22 / 74.0% | 2.83 / 98.6% | 2.71 / 98.8% |

### RMA v2

| Public scenario | Original | Repeat current | Same-scenario donor | Other-scenario donor |
|---|---:|---:|---:|---:|
| in_range | 24.58 / 12.5% | 8.67 / 71.9% | 3.30 / 98.4% | 3.91 / 96.9% |
| light | 25.39 / 14.1% | 15.34 / 50.0% | 4.44 / 98.4% | 5.55 / 92.2% |
| heavy | 13.72 / 53.1% | 4.25 / 92.2% | 1.98 / 100.0% | 1.70 / 100.0% |
| slippery | 15.53 / 46.9% | 8.17 / 79.7% | 2.44 / 98.4% | 3.41 / 100.0% |
| sticky | 25.83 / 6.3% | 14.11 / 57.8% | 3.86 / 96.9% | 3.59 / 93.8% |
| off_center | 20.56 / 25.0% | 7.50 / 56.3% | 2.33 / 100.0% | 2.89 / 100.0% |
| weak_motor | 17.94 / 25.0% | 10.13 / 39.1% | 3.83 / 92.2% | 2.67 / 96.9% |
| strong_motor | 23.34 / 31.3% | 9.91 / 89.1% | 2.50 / 100.0% | 3.31 / 100.0% |
| **Mean** | 20.86 / 26.8% | 9.76 / 67.0% | 3.08 / 98.0% | 3.38 / 97.5% |

Replacing history with a repeated current frame reduces goals and increases drop rate in every public scenario for both policies. It cuts mean goals by 57% for v3 and 53% for RMA v2. This establishes that consistent recent observations matter for the frozen policies under this intervention. Replacing history with a different trajectory from the same scenario causes nearly as many drops as using a donor from another scenario. The effect of inserting an inconsistent sequence dominates this contrast, so it does not isolate recognition of the donor's physics. Together with the probe results, the evidence supports history-dependent closed-loop control and limited recoverability of individual physics values.

- [Asymmetric PPO full history ablation](p3_v3_history_probe_352.json)
- [RMA v2 full history ablation](p3_rma_v2_history_probe_352.json)

## Reproduction

From the HW2 workbench, use distinct output names for replays:

```powershell
tools/hw2.ps1 module scripts.p3_probe_followup p3_v3 nonlinear --out evaluations/research_20261110/p3_v3_mlp_replay.json
tools/hw2.ps1 module scripts.p3_probe_followup p3_rma_v2 nonlinear --out evaluations/research_20261110/p3_rma_v2_mlp_replay.json
tools/hw2.ps1 module scripts.representation_probe p3_v3 --paired --paired-small-mass --envs 64 --steps 100 --seed 23019 --out evaluations/research_20261110/p3_v3_small_mass_replay.json
tools/hw2.ps1 module scripts.p3_probe_followup p3_v3 history --out evaluations/research_20261110/p3_v3_history_replay.json
tools/hw2.ps1 module scripts.p3_probe_followup p3_rma_v2 history --out evaluations/research_20261110/p3_rma_v2_history_replay.json
```

For a trained auxiliary-loss checkpoint, select `p3_v3` and supply both `--checkpoint` and `--config` to the nonlinear, history and ridge commands. The P2 A/C actors can be probed with the same P2 mixed-pool procedure as v3 using the corresponding overrides. Re-run on trained checkpoints before drawing performance conclusions.
