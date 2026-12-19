# P3 frozen-policy replication across evaluation seeds

The same four frozen policies were evaluated with 64 episodes per role, scenario and seed.
The two added seed schedules use the original scenario-specific seed plus 10,000 or 20,000.
A normalized score is omitted when the physics-reading reference does not outscore the
physics-ignoring reference. The outcomes are a robustness analysis for the report.

| Scenario | Original v3 | Original RMA v2 | +10,000 base seed | +10,000 v3 | +10,000 RMA v2 | +20,000 base seed | +20,000 v3 | +20,000 RMA v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mass_low` | 0.881 | 0.887 | 11000 | 0.984 | 1.000 | 21000 | 1.000 | 1.000 |
| `mass_high` | 0.993 | 0.341 | 11100 | 0.993 | 0.726 | 21100 | 1.000 | 0.746 |
| `friction_low` | 0.774 | 1.000 | 11200 | 0.596 | 0.984 | 21200 | 0.898 | 0.804 |
| `friction_high` | 1.000 | 1.000 | 11300 | 1.000 | 1.000 | 21300 | 1.000 | 1.000 |
| `gain_low` | 0.993 | 0.957 | 11400 | 0.940 | 1.000 | 21400 | 1.000 | 1.000 |
| `gain_high` | 1.000 | 0.805 | 11500 | 0.894 | 0.930 | 21500 | 0.850 | 0.970 |
| `com_corner_6` | 1.000 | 0.889 | 11600 | 1.000 | 1.000 | 21600 | 1.000 | 0.888 |
| `com_corner_1` | 1.000 | 0.802 | 11700 | 0.943 | 0.780 | 21700 | 0.792 | 1.000 |
| `com_corner_5` | 1.000 | 0.908 | 11800 | 1.000 | 0.848 | 21800 | 1.000 | 1.000 |
| `com_corner_3` | 1.000 | 1.000 | 11900 | 1.000 | 1.000 | 21900 | 0.896 | 0.853 |
| `light_sticky_strong` | 1.000 | 1.000 | 12100 | 0.915 | 0.895 | 22100 | 1.000 | 1.000 |
| `light_slippery_weak` | 0.656 | 0.926 | 12300 | 0.621 | 0.931 | 22300 | 0.628 | 0.906 |
| `heavy_sticky_strong` | 0.875 | 0.630 | 12400 | 0.743 | 0.740 | 22400 | 0.861 | 0.859 |
| `all_extremes_heavy` | 0.429 | 0.429 | 12500 | N/A | N/A | 22500 | N/A | N/A |

| Evaluation | Scenarios | v3 | RMA v2 | v3 − RMA v2 |
|---|---:|---:|---:|---:|
| Original, all normalizable | 14 | 0.900 | 0.827 | +0.073 |
| Original, matched to the new schedules | 13 | 0.936 | 0.857 | +0.079 |
| Added +10,000 seed schedule | 13 | 0.895 | 0.910 | −0.016 |
| Added +20,000 seed schedule | 13 | 0.917 | 0.925 | −0.008 |
| Both added schedules, pool rounds before normalization | 13 | 0.913 | 0.939 | −0.026 |

The original v3 lead reverses under both new schedules even on the same 13 scenarios.
v3 performs better at high mass under both new schedules. RMA v2 performs better
under both at the combined light, slippery and weak-motor condition. The ranking
therefore depends on both the scenario and evaluation seed.

At `all_extremes_heavy`, the reading-minus-ignoring reference gaps are −0.531 and
−0.391 goals per episode. The raw v3/RMA v2 results are 0.766/0.844 at +10,000 and
0.797/0.656 at +20,000. Both results remain in the record. The 7,168 added episodes
did not inform training or model selection. The selected submission is frozen.

See [the full result](replication_summary.json) for
the per-scenario reference scores, drop rates and SHA-256 hashes.
