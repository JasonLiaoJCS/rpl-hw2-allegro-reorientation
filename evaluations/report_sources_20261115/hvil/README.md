# Source files for Section 6.7 (human-video demonstrations), added 2026-11-15

The computer-vision work ran in a local workspace next to the repository (`HW2/human_video_il/`), which also holds the raw phone footage (165 files, about 10 GB) and is not committed. The files below are copies (unchanged except for the path note below) of the small records from that workspace that the numbers in Section 6.7 come from, plus one derived file. Nothing was re-run to make them, except `derived_counts.json`, which only reads existing outputs.

## Unchanged copies

| File | Original location | What it gives |
|---|---|---|
| `work/takes.json` | `human_video_il/work/takes.json` | the 55 three-phone clips: phone model, start time, duration and frame count of every file |
| `work/sync.json` | `work/sync.json` | audio offsets per clip and phone, method used, loop (closure) error, tap-window check |
| `work/sync_window_check_{01,23}_C0a_1[_nominal].json` | `work/` | frame shift that best triangulates the moving checkerboard, every 10 s, with per-frame timestamps and with frame number × 59.94 (`_nominal`) |
| `work/calib_report.md` | `work/calib_report.md` | the calibration write-up (in Chinese): intrinsics, bundle adjustment, validation, open problems at that stage |
| `work/intr_compare.json`, `work/rig_start.json`, `work/rig_end.json`, `work/camera_motion_start_end.json` | `work/` | intrinsic-model comparison, start and end rig solutions, camera motion between them |
| `work/epi_scan_start.json` | `work/epi_scan_start.json` | per clip, main/right-front epipolar error of the ball centre with the start checkerboard calibration |
| `work/ball3d_report.json` | `work/ball3d/report.json` | per clip: trusted flag, frames with the ball in 2 or 3 views, ball reprojection error per camera after per-clip pose re-estimation, pose change from the checkerboard rig, depth ratio |
| `work/hands2d_detection_report.md` | `work/hands2d/detection_report.md` | MediaPipe detection rate per camera and clip type |
| `work/hands2d_fingertip_vs_dots.md` | `work/hands2d/fingertip_vs_dots.md` | share of frames with a red nail dot near MediaPipe's fingertip, per camera and finger |
| `work/hand3d_report.json` | `work/hand3d/report.json` | per clip hand-fit statistics (landmark and dot residuals, nail triangulation, model nail against triangulated nail) |
| `manifests/takes_manifest.json`, `takes_v2_…`, `takes_v3_…`, `takes_v3b_…` | `takes*/manifest.json` | retargeting settings and per-clip statistics for v1, v2, v3 and v3 with the validity re-check |
| `manifests/h1_h2_399_prepared_manifest.json` | `h1_h2_399_prepared/manifest.json` | physics check of v1 start states (0 of 5,737) |
| `manifests/h1_h2_404_prepared_manifest.json` | `h1_h2_404_prepared/manifest.json` | physics check of v2 (4,524 of 5,586), per clip and failure reason; H1 start table and H2 pairs |
| `manifests/h1v3b_prepared_manifest.json` | `h1v3b_prepared/manifest.json` | physics check of v3 (3,480 of 5,497), per clip |
| `manifests/h1v3b_le3mm_manifest.json` | `h1v3b_le3mm/manifest.json` | the 3 mm overlap filter (3,281 kept) and the H1-v3 start table |
| `manifests/h2b_v3b_prepared_421_manifest.json` | `h2b_v3b_prepared_421/manifest.json` | H2b pairs whose two ends both pass the check (14,459) |
| `hvil_hold_test.py`, `hvil_v3_hold_test_20261113.log` | `HW2/records/research_plan/` | the 3 s zero-action hold test and its output for the official cache and the v3 states |
| `dataset_notes_真人影片資料集說明.md` | `human_video_il/真人影片資料集說明_給同學.md` | the recording-day notes shared with the classmates: phones, positions, ball, dots, board, clip list (setup only, no processing) |

## Local paths removed from five copies

Five of the copies above named files by their absolute location on the recording computer. In these five, and only there, the workspace prefix was replaced with `<HW2>` (for example `<HW2>\human_video_il\raw\cam1\01_C0a_開始前_棋盤格\IMG_8788.MOV`), so the clip code, camera and file name stay traceable without the private location of the raw footage. Nothing else in them changed. A record that stores a file's SHA-256 (for example `h2b_v3b_prepared_421_manifest.json` for `takes_v3b_manifest.json`) refers to the original.

| Copy | SHA-256 of the original (first 16) | SHA-256 of this copy (first 16) |
|---|---|---|
| `work/takes.json` | `9b61ca8390d1efea` | `13e252aa1328c6f6` |
| `manifests/takes_v2_manifest.json` | `bc025c3f41d51e67` | `bf9f86d58b1aeb6e` |
| `manifests/takes_v3_manifest.json` | `64aaf401e4547b94` | `78f79e82fc891eb2` |
| `manifests/takes_v3b_manifest.json` | `0a5c26027fda39b9` | `4a61f168fb49664a` |
| `hvil_v3_hold_test_20261113.log` | `6d8a2407f9ddd4f0` | `f8566b1b874e0528` |

## Derived file

`derived_counts.json` was written by `extract_hvil_counts.py` (kept here for provenance; it needs the local workspace). It holds:

- `recording`: clips, frames and minutes per phone, motion-clip durations, per clip code (from `takes.json`);
- `rows_per_take`, `rows_total`: rows and valid rows per clip for v1, v2 and v3b (read from the exported `.npz` takes);
- `fk_overlap`: for every valid v2 and v3b frame and every official grasp-cache row, the gap between each Allegro fingertip capsule (radius 12 mm) and the 40 mm simulated ball, computed with the forward kinematics in `scripts/hvil_cv/allegro_fk.py`; this is geometry only, not a physics measurement;
- `left_front_tracker`: for the 25 left-front clips whose first-tracker output was kept, the share of frames where the first tracker's circle lies within half a radius of the final tracker's circle, and the final detection rate over all 43 motion clips.

The same script also wrote `figures/hvil/fig_hvil_prep.jpg` from two raw frames (cropped; no face is shown). The charts `fig_hvil_sync_check.png`, `fig_hvil_camera_check.png`, `fig_hvil_tracking.png`, `fig_hvil_funnel.png`, `fig_hvil_per_take.png`, `fig_hvil_overlap.png` and `fig_hvil_replay_v2_v3.png` are rebuilt from this folder alone with `python scripts/report_figures/hvil_section_charts.py`.
