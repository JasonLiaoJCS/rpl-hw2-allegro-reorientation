# Convert two tracked failure MP4s to report GIFs (same format as the existing failure GIFs: 480 px wide, 12 fps).
# Usage (PowerShell, from github_repo): see make_failure_gifs.ps1
param([string]$Repo)
$pairs = @(
  @("evaluations/research_20261110/p3_v3_yaw_s1_failure_310.mp4", "figures/p3/p3_v3_failure_seed0.gif"),
  @("evaluations/research_20261110/p1_cube_v2_late_failure/failure.mp4", "figures/failures/p1_cube_v2_no_progress.gif")
)
foreach ($p in $pairs) {
  $src = Join-Path $Repo $p[0]; $dst = Join-Path $Repo $p[1]
  New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
  ffmpeg -v error -y -i $src -vf "fps=12,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" -loop 0 $dst
  Get-Item $dst | Select-Object FullName, Length
}
