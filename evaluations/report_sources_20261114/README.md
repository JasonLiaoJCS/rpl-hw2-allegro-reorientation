# Source files for report numbers (added 2026-11-14)

These are unmodified copies of the official evaluation outputs behind several numbers in `report.md` that previously had no source file in the repository. File names are the original ones. All goal and drop figures come from `metrics.summary.goals_per_episode` and `metrics.summary.drop_rate` (64 episodes per file); nothing here was re-run.

## p1_yaw_cylinder_stage1/ (Section 2.3, yaw cylinder, variants A, B, C)

Five training seeds per variant, each scored on evaluation seeds 0, 100, 200, 300 and 400 with the checkpoint at iteration 299. The seed-0 file has no suffix (`s1_cyl_A.json` is training seed 1, `s1_cyl_A_s2.json` is training seed 2, and so on); the other evaluation seeds end in `_seed100` to `_seed400`. B's fourth training seed is `s1_cyl_B_s4r`: the first attempt at that seed stopped at iteration 12 and was not used, so it was trained again under a new name.

- Table rows A, B and C: per-seed goals, mean ± SD and mean drop use the seed-0 files; the last column averages all five evaluation seeds per run, then the five runs.
- 0.65 goals: the mean, over the 15 runs, of each run's SD across its five evaluation seeds. 1.3–3.0: the SD across training seeds on seed 0 (C 1.27, B 1.79, A 2.95).
- Drop ranges on seed 0: C 37.5–67.2%, A 21.9–57.8%. Mean drops: C 48.8%, A 37.8%, B 35.9%.
- Discount check: C's highest five-seed mean is 7.80 (training seed 4); A's training seed 4 averages 10.44. Paired with the D runs in `../research_20261110/p1_stage1_gamma/`, D − C averages +4.48 (95% t-interval +1.36 to +7.60), and C's five-seed drop means span 43.4–70.0%.

## p1_round2_cylinder/ (Section 2.4, SO(3) cylinder, Round 2)

The C, vel, smooth and horizon rows, each on evaluation seeds 0, 100, 200, 300 and 400 with the model at iteration 399. The control was trained in the run directory `cyl_t1_C2`; its seed-0 file is named `cyl_t1_C.json`, but its `checkpoint` field points to the same `cyl_t1_C2/model_399.pt` as the other four. The `big` and `all` rows are already in `../research_20261110/cylinder_comparison/` (byte-identical to the originals).

| Variant | Seeds 0 / 100 / 200 / 300 / 400 | Mean | Lowest | Mean drop |
|---|---|---:|---:|---:|
| C | 3.47 / 2.66 / 3.20 / 2.53 / 3.14 | 3.00 | 2.53 | 63.4% |
| vel | 3.11 / 2.97 / 2.97 / 2.94 / 2.625 | 2.92 | 2.625 | 63.4% |
| smooth | 3.58 / 3.06 / 3.66 / 2.94 / 2.95 | 3.24 | 2.94 | 57.8% |
| horizon | 4.09 / 4.11 / 3.84 / 3.97 / 3.17 | 3.84 | 3.17 | 42.8% |

With `big`, the per-seed difference big − C is −0.03, +0.42, +0.41, +1.38 and +0.63, so big is ahead on all four extra seeds and by 0.56 on the mean.

## p2_lower_entropy/ (Section 3.8, lower-entropy follow-up)

Recipe C with entropy 0.001, two training seeds, model at iteration 3000, evaluation seeds 0–400. The top-level score of each file is the worst object (the minimum of the three entries in `parts`). The C runs it is compared with are `../research_20261110/p2g_v4_balanced_s1_*` and `p2g_v4_balanced_s2_*`.

- Seed 1 (`p2g_v4_balanced_ent001_s1_r439_*`): mean 11.147, lowest 10.609, −1.238 against C. Cylinder: 11.44 goals and 40.0% drops over the five seeds (C: 13.67 and 23.8%).
- Seed 2 (`p2g_v4_balanced_ent001_s2_*`): mean 11.084, lowest 10.641, −2.191 against C. Cylinder drops 50.9% (C: 29.1%).
- Both runs are below C on every one of the five evaluation seeds.
- The two job folders hold the training records of seed 1: `p2g_v4_balanced_ent001_s1/output.log` ends with the non-finite `obj_linvel` error at iteration 579, and `p2g_v4_balanced_ent001_s1_r439/` is the resume from the iteration-500 checkpoint (described in `p2_ent001_resume_checkpoint_439.json`), whose log ends at 147,554,304 total steps.

`../research_20261110/entropy_followup_235.md` is about an earlier P1 entropy comparison on the cube and cylinder, not this P2 run.

## p3_long_aux_candidates/ (Section 4.9, candidates `long` and `aux`)

`public/` holds the public-scenario evaluations at seed 0 for both training seeds of each candidate (model at iteration 2998). The graded score is the top-level `goals_per_episode`; the eight public scenarios are the entries in `challenges`. v3's reference values (two-seed mean 21.48) are in `../research_20261110/p3_v3_public_gate_316.json`.

| Candidate | Graded, seed 1 / seed 2 | Two-seed mean of 8 public scenarios | Lowest ratio to v3 |
|---|---|---:|---:|
| long | 21.38 / 20.16 | 25.53 | 114.8% (weak_motor) |
| aux | 17.70 / 19.05 | 23.59 | 106.7% (weak_motor) |

`p3_long_gate_b_381/` and `p3_aux_gate_b_404/` are the extreme-scenario runs of training seed 1, in the same layout as `../p3_stress_v1/`. The reference policies and v3 were not re-run; their per-scenario files are byte-identical copies from `../p3_stress_v1/`. Normalised scores are `proxy_normalized_point` in each `suite_summary.json`. Leaving out the two scenarios whose reference gap is not positive (`heavy_slippery_weak`, `heavy_corner_weak`) gives 14 scenarios:

- long: mean 0.912 against v3's 0.900; drops larger than 0.15 on `com_corner_5` (1.00 → 0.76) and `all_extremes_heavy` (0.43 → 0.00).
- aux: mean 0.863; drops larger than 0.15 on `mass_high` (0.99 → 0.60) and `all_extremes_heavy` (0.43 → 0.14).
