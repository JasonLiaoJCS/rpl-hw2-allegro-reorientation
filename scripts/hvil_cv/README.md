# Reconstructing human demonstrations

Run these scripts from the HW2 repository root. The CV workspace is the sibling
`../human_video_il/`, with original clips in `raw/cam1/`, `raw/cam2/` and
`raw/cam3/` and generated files in `work/`. The original recordings and
session-specific calibration inputs are kept separately. A fresh clone can
rebuild the IL result figures from the committed numeric data described below.

## Environment

The reconstruction was run in a separate Python 3.12.10 environment with
NumPy 2.5.4, SciPy 1.18.1, opencv-contrib-python 5.0.0.93, MediaPipe 1.2.3,
Matplotlib 3.11.2 and Pillow 13.0.0. Use FFmpeg and ffprobe 8.1 on `PATH`.
For MediaPipe Tasks, put the `hand_landmarker.task` model in
`../human_video_il/models/` or set `HW2_HAND_LANDMARKER` to its path. The
model used here has SHA-256
`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
Use the separate UniLab v1.5.2 environment for official CPU replay and for
training. See the [course setup](../../README.md#1-setup).

## Execution order

1. Pair clips across the three cameras with `make_takes.py RAW --out WORK/takes.json`.
   Run `sync_audio.py WORK/takes.json --out WORK/sync.json`, then
   `timebase.py WORK` to cache each clip's presentation timestamps.
   The calibrated case uses the recorded tap and each video's timestamps.
2. Detect checkerboard corners with `detect_board.py VIDEO --out CORNERS.npz`.
   Run `calib_rig.py` on the start and end board takes to obtain
   `WORK/rig_start.json` and `WORK/rig_end.json`, then run `write_calib.py WORK`.
   Use the measured board scale and camera timing for the recording session.
3. Run `ball_track_all.py` for the 2-D tracks and `ball_rig.py` for the 3-D ball
   centre and per-take camera poses. Inspect the triangulation report for
   untrusted clips. Build the tape map with `ball_orient.py seed TAKE` and
   `ball_orient.py grow TAKE` using the calibration takes, then run
   `ball_orient_all.py` for the trusted motion takes.
4. Run `hands2d.py run` for MediaPipe landmarks and red markers. Use
   `hand3d.py template` and `hand3d.py offsets TAKE ...` with the recorded
   calibration clips to establish bone lengths and nail offsets. Then run
   `hand3d.py run` to fit and fuse the hand in each motion take.
5. Run `retarget_v2.py` or `retarget_v3.py` to export the Allegro NPZ files.
   For the original v3 export, `recheck_valid_v3.py SOURCE DESTINATION`
   applies the post-refinement validity check in a new directory. Current
   v3 exports apply this check during retargeting.
6. In the UniLab environment, use
   `python -m hw2_dexhand.student.state_demonstrations --config configs/selected/p1_ball_v3.yaml --takes-dir TAKES --output PREPARED`.
   For H1-v3 run `python scripts/hvil_overlap_filter.py --config configs/selected/p1_ball_v3.yaml --prepared PREPARED --output FILTERED`
   on the replay-verified v3 states to apply the registered 3 mm filter. For H2b use the corrected v3
   takes and pass `--motion-relative` to prepare pairs whose endpoints both
   pass replay. See [the report](../../report.md#67-demonstrations-from-a-real-human-hand)
   for the filters, controls and outcome.

The reconstruction uses manually identified calibration clips, starting poses
and still intervals from this recording session. Inspect each stage before
using outputs from a new recording. `demo_video.py` renders a reconstruction
overlay and `report_figures.py` assembles session-specific report media.

## Rebuild the IL results figures

```bash
python scripts/hvil_il_results_charts.py --output-dir outputs/hvil_figures
```

This uses the committed aggregate scores and logged loss/bonus curves. They
contain numeric results and file digests. The full official episode JSONs and
raw training logs are kept in the local research records outside this repo.
