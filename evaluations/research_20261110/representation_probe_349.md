# P2 and P3 frozen-policy representation probes

## Protocol

All trajectories use CPU MuJoCo and the official HW2 asset/cache and frozen-policy loader. The P3 ridge fits use only the packaged training distribution. Ground-truth values come from the reset event buffers. In P2 the object class comes from the mixed-pool reset event. These labels never enter the actor input. Each baseline model uses 192 environments × 640 updates (122,880 rows). Train/test sets use disjoint environment slots, and therefore disjoint episodes. The P2 split also balances object classes. The last incomplete episode of a slot is included as an observation prefix; each source records both completed and observed episode counts.

Ridge uses fixed regularization 0.01, training-set standardization, and equal episode weight. Its controls permute the training labels by episode or predict the training-set mean. The 20+ gate fits and tests on age ≥20, where age 0 is the first observation after reset. The time curves apply one all-age fit to five reset-age bins. Row/episode counts accompany each bin, because episodes can terminate early. P2 uses a three-way logistic probe, an episode-shuffled control, and a current-frame baseline. Class order is ball, cube, cylinder. P3 public cases use the same evaluation seed across scenarios and only evaluate the fit. No custom stress data are read.

Hidden outputs are captured at each distinct downstream linear layer's input, after the preceding ELU. This distinguishes stages even when RSL-RL reuses one ELU instance across depths. The source metadata records feature widths. Full input and per-step activations are reconstructed from the frozen policy at analysis time; the CSVs store fitted metrics rather than per-step trajectories.

## Frozen P3 conclusions

| Source, ≥20 steps | Mass R² | Friction R² | COM x | COM y | COM z | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Asymmetric PPO final hidden layer (128) | 0.039 | 0.010 | −0.023 | −0.003 | −0.024 | 0.018 |
| RMA student context (8) | 0.162 | 0.004 | 0.004 | −0.011 | 0.011 | 0.177 |

The actor representation has a weak linear association with mass and friction. Both values are below the pre-registered 0.5 trigger. The RMA context contains more mass and gain information under the same fit, but neither result supports reliable six-parameter estimation. On public light/heavy cases the actual mass means are 0.400 and 1.714, while the v3 final-layer predictions are 0.917 and 1.048. On slippery/sticky they are 0.507 and 1.614, and the probe predicts 0.989 and 1.011. For COM X, absolute means increase from 0.0046 m to 0.0096 m in the off-center case, but the predicted absolute mean changes only from 0.0007 m to 0.0008 m. These are directional checks, with strong shrinkage toward the training mean.

In 64 matched-reset pairs, changing only in-range mass (0.5 vs 1.5) or friction (0.6 vs 1.4) produced exactly the same action at reset. At step 10 the RMS difference in the applied command was 0.614 for mass and 0.496 for friction. At step 20 it was 1.024 and 0.897. Comparisons are restricted to each arm's first episode and end as soon as either arm resets. Command differences show response to changing observations under different dynamics, rather than a decoded estimate or a contact-force measurement.

- [P3 v3 ridge and public extrapolation](p3_v3_representation_probe_349.json)
- [RMA v2 ridge, context and public extrapolation](p3_rma_v2_representation_probe_349.json)
- [P3 v3 paired action interventions](p3_v3_behavior_probe_349.json)

## Frozen P2 conclusions

| Features | All-age accuracy | Steps [0,5) | Steps 50+ |
|---|---:|---:|---:|
| Current observation frame (35 sensor values + 4 goal values) | 69.5% | 37.7% | 72.4% |
| Full input (109) | 71.5% | 39.2% | 74.3% |
| Hidden layer 1 (512) | 79.8% | 54.9% | 82.2% |
| Hidden layer 2 (256) | 77.2% | 48.0% | 80.0% |
| Hidden layer 3 (128) | 66.4% | 40.4% | 68.4% |

The last hidden-layer shuffled control is 33.5% across all ages. The full confusion matrices and balanced accuracy are reported in the result. This establishes that legal observations carry cues about the object as manipulation progresses. It does not establish that the policy uses a discrete identity estimate.

- [P2 v3 mixed-pool logistic probe](p2_v3_representation_probe_349.json)

## Reproduce and extend

From the HW2 workbench, use:

```powershell
tools/hw2.ps1 module scripts.representation_probe p3_v3 --public --out evaluations/research_20261110/p3_v3_probe_replay.json
tools/hw2.ps1 module scripts.representation_probe p3_rma_v2 --public --out evaluations/research_20261110/p3_rma_v2_probe_replay.json
tools/hw2.ps1 module scripts.representation_probe p2_v3 --out evaluations/research_20261110/p2_v3_probe_replay.json
tools/hw2.ps1 module scripts.representation_probe p3_v3 --paired --envs 64 --steps 100 --seed 23019 --out evaluations/research_20261110/p3_v3_paired_replay.json
```

An explicit `--checkpoint` and its corresponding `--config` allow the same analysis on the new variants when training finishes. Compare identical sampling and split settings. Neither probe script is a training import.

The related paper *Solving Rubik's Cube with a Robot Hand* uses a one-hidden-layer classifier on recurrent hidden-plus-cell state for size, time step, gravity and mass (Table 7 and Figure 19). It also tracks a size predictor's entropy over time (Figure 20). Those classifications differ from the continuous ridge scores above. [Original paper, §9.3](https://arxiv.org/pdf/1910.07113#page=27)
