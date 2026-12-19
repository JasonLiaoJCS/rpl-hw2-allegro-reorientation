# Source files for report Sections 1 and 2 (added 2026-11-15)

Unmodified copies of files that sit outside the repository, plus one table generated from official evaluation files. Nothing here was re-run.

## Official CPU evaluations, yaw cube Stage 1 (Section 2.1, 2.3, Figure 1b)

Copied byte-for-byte from `records/research_plan/results/` (original file names). Each file is one official `hw2 eval yaw_absolute/cube` run, evaluation seed 0, 64 episodes.

- `s1_cube_A_PARTIAL_iter100.json`: variant A (packaged reward), training seed 1, checkpoint `s1_cube_A/model_100.pt` (iteration 100). The run was later continued to iteration 299, which is `s1_cube_A.json`.
- `s1_cube_A.json`, `s1_cube_{A,B,C}_s2.json` … `_s5.json`: variants A, B and C, training seeds 1–5, iteration 299. The seed-1 files of B and C are already in `../../research_20261110/` (`s1_cube_B.json`, `s1_cube_C.json`, byte-identical). Their SHA-256 values match `../../report_sources/p1_stage1_cube.json`.

## Episode outcome table (Figure 1b)

`episode_outcomes.md` is written by `scripts/report_figures/p1_figures.py` from the episode records of the files listed in that script. An episode is "held, no goal" if it lasted all 400 control steps with no goal and no drop.

## Training curves (Section 2.8)

`p1_ball_v3.csv`, `p1_cube_v2.csv`, `p1_cylinder_v3.csv`: un-smoothed TensorBoard scalars of the submitted P1 runs, exported earlier to `records/report_rewrite/data/`. `segment_elapsed_seconds` gives the wall-clock time of each training segment (last row of each segment): ball 6,724 s, cube 6,643 s, cylinder GPU parent 4,854 s, cylinder CPU fine-tune 3,719 s. `env_steps_per_sec` is the trainer's own throughput reading.

## Machine benchmark (Sections 1 and 2.8)

`env_benchmark_20261109.md` is `records/env_20261109/效能量測.md` (Chinese), the throughput, disk and MuJoCo Warp measurements made when the environment was set up, including the GPU-physics proxy evaluation of ball v1 (7.99 ± 0.17 against 9.88 in the official CPU evaluator).
