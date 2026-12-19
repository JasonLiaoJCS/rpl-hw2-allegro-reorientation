# Training-curve data behind Figure 4

Unchanged copies of the scalars exported from the TensorBoard logs of the five submitted training runs (`Metrics/goal/goals_reached` per update against cumulative environment steps). `curve_manifest.json` and `curve_manifest_p2_v5.json` record which log each CSV came from and the sample totals; the machine name in the log file names is replaced by `HOST`.

- `p1_ball_v3.csv`, `p1_cube_v2.csv`, `p1_cylinder_v3.csv`: the P1 panels.
- `p2_v5.csv`: the P2 panel; the last 100 iterations average 18.39 and the 100 before 18.33 (Section 2.5).
- `p3_asym_v3.csv`: the P3 panel; the smoothed curve peaks near 91M samples and ends slightly lower when training stopped at 1,000 iterations (Section 2.5). The exact size of that dip depends on the smoothing window (about 0.86–0.96 goals).