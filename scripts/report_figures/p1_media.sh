#!/usr/bin/env bash
# Builds figures/p1/fig_p1_failure_frames.png from failure clips
# that are already in the repository (official CPU rollouts recorded by student/failure_video.py).
# Run from the repository root; needs ffmpeg.
set -euo pipefail
E=evaluations/research_20261110
O=figures/p1
T=$(mktemp -d)
mkdir -p "$O"
# Frames 0, 20, 40 and 59 of each 60-frame clip (the last 3 s before the episode ended).
for n in cube_v1_failure_seed0 cylinder_v1_failure_seed0 p1_cube_v2_late_failure; do
  ffmpeg -v error -y -i "$E/$n/failure.mp4" \
    -vf "select='eq(n\,0)+eq(n\,20)+eq(n\,40)+eq(n\,59)',scale=320:-1,tile=4x1:padding=4:color=white" \
    -frames:v 1 "$T/row_$n.png"
done
ffmpeg -v error -y -i "$T/row_cube_v1_failure_seed0.png" -i "$T/row_cylinder_v1_failure_seed0.png" \
  -i "$T/row_p1_cube_v2_late_failure.png" -filter_complex "[0][1][2]vstack=inputs=3" "$O/fig_p1_failure_frames.png"
rm -rf "$T"
