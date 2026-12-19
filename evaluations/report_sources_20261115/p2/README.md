# Sources for report Sections 3 (P2) and 7 (SO(3) extension)

Files copied unchanged from the local research records, plus data exported for the report figures.
Figures are made by `scripts/report_figures/p2_report_figures.py` (reads only repository files).

| File | What it is | Used for |
|---|---|---|
| `literature_notes_20261110.md` | The literature notes written on the first day of the project (Chinese), copied unchanged | Section 3.1, papers read before the P2 work |
| `p2g_v4_asym_s{1,2}_seed{0..400}.json` | Official CPU evaluations of arm A (object-aware critic), training seeds 1 and 2, model at iteration 3000 / 2999 | Section 3.8 A vs C table, Figure 11e |
| `p2_v4_a_vs_c_s12_20261113.json` | Per-seed and per-object comparison of A and C with round-seed bootstrap intervals | Section 3.8 per-object table |
| `p2g_yaw_2048_samebudget_s2_seed*.json` | Packaged recipe, 2048 envs, training seed 2 | Section 3.5 table, Figure 11e |
| `p2g_so3_v3recipe_s2_seed*.json` | `multi/so3_absolute`, packaged recipe, training seed 2 | Section 7, Figure 33b |
| `actionrate_cylinder_failure_370/` | Pre-drop clip, trace and contact sheet of the action-rate-only policy (iteration 700) on the cylinder, seed 0 | Section 3.4 GIF |
| `p2_training_curves.csv`, `p2_training_curves_manifest.json` | TensorBoard training scalars of six 147.5M-sample runs (training seed 1), with event-file SHA-256. Training metrics, not scores | Figures 11b, 11c |
| `p2_v5_rollouts.json`, `rollouts/*.mp4` | Per-object typical and failure clips of the submitted v5, official CPU evaluation seed 0; every episode record equals the official result | Section 3.6 GIFs |
| `gif_manifest.json` | SHA-256 of each GIF in `figures/p2/` and of its source clip | Section 3 GIFs |
| `p2_all_arms_147M.json`, `p2_drop_timing.json`, `p2_so3_per_object.json` | Numbers behind Figures 11e, 10b and 33b, with source hashes | Sections 3.6, 3.8, 7 |

The training-curve export was made with a script kept outside the repository because it reads the untracked `runs/` folder; its event-file hashes are in the manifest.
