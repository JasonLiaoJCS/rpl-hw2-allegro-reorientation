"""Figures for the human-video section of the report (Section 6.7).

Reads the local footage and CV outputs under HW2/human_video_il (not in the repo) and writes
compressed figures to github_repo/figures/hvil/. Faces in the right-front view are blurred.

Usage: python -I report_figures.py [--only NAME ...]
"""
import argparse, json, pathlib, subprocess, sys, tempfile
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
HV = REPO.parent / "human_video_il"
W = HV / "work"
OUT = REPO / "figures" / "hvil"
FFMPEG = "ffmpeg"
CAMS = ("cam1", "cam2", "cam3")
LABEL = {"cam1": "main", "cam2": "right-front", "cam3": "left-front"}
C_V1, C_V2, C_CACHE = "#C2410C", "#0072B2", "#2E8B57"   # validated: dataviz validate_palette.js, light mode
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def imwrite(path, img, q=85):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, q] if ext == ".jpg" else [])
    assert ok
    buf.tofile(str(path))


def imread(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def takes():
    return {t["take_id"] if "take_id" in t else f'{t["folder"][:2]}_{t["code"]}_{t["index"]}': t
            for t in json.load(open(W / "takes.json", encoding="utf8"))["takes"]}


def sync():
    return {t["take_id"]: t for t in json.load(open(W / "sync.json", encoding="utf8"))["takes"]}


def video_frame(file, t_s):
    cap = cv2.VideoCapture(str(file))
    if not cap.isOpened():  # unicode path fallback through ffmpeg
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "f.png"
            subprocess.run([FFMPEG, "-v", "error", "-ss", f"{t_s:.3f}", "-i", str(file),
                            "-frames:v", "1", str(p)], check=True)
            return imread(p)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000)
    ok, img = cap.read()
    return img if ok else None


MASK_FACE = False  # the demonstrator (a classmate in this course) agreed to appear unmasked (user, 2026-11-13)


def blur_face(img, cam):
    """The right-front phone sees the demonstrator's lower face in the upper-left corner."""
    if cam != "cam2" or not MASK_FACE:
        return img
    h, w = img.shape[:2]
    y1, x1 = int(0.38 * h), int(0.40 * w)
    img[:y1, :x1] = (205, 205, 205)
    return img


def label(img, text, scale=1.4):
    cv2.putText(img, text, (18, 52), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.putText(img, text, (18, 52), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def cam_times(tk, sy, t1):
    """Seconds into each camera's file for the moment t1 seconds into cam1's file."""
    return {c: t1 + (sy["cams"][c]["delta_s"] if c != "cam1" else 0.0) for c in CAMS}


# ---------------------------------------------------------------- 1. setup: three synchronised views
def fig_setup():
    T, S = takes(), sync()
    tid, t1 = "08_A2_1", 8.0
    ts = cam_times(T[tid], S[tid], t1)
    tiles = []
    for c in CAMS:
        img = blur_face(video_frame(T[tid]["cams"][c]["file"], ts[c]), c)
        tiles.append(label(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA), f"{c}: {LABEL[c]}"))
    imwrite(OUT / "fig_hvil_setup.jpg", np.hstack(tiles), 82)


# ---------------------------------------------------------------- 2. audio sync
def audio(file, t0, dur, sr=48000):
    r = subprocess.run([FFMPEG, "-v", "error", "-ss", f"{max(t0, 0):.4f}", "-t", f"{dur:.4f}",
                        "-i", str(file), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       check=True, capture_output=True)
    return np.frombuffer(r.stdout, np.float32)


def fig_sync():
    T, S = takes(), sync()
    tid = "07_A1_1"
    sy, tk = S[tid], T[tid]
    tc = sy["click_cam1_s"]
    sr = 48000
    ds = {c: (sy["cams"][c]["delta_s"] if c != "cam1" else 0.0) for c in CAMS}
    # loudest sharp sound in cam1 near its tap; we follow this one event through all three phones
    a1 = audio(tk["cams"]["cam1"]["file"], tc - 1.0, 2.0, sr)
    tc = tc - 1.0 + int(np.argmax(np.abs(a1))) / sr
    lo, hi = min(ds.values()) - 0.4, max(ds.values()) + 0.4
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.0), gridspec_kw={"height_ratios": [1.25, 1]})
    for i, (c, col) in enumerate(zip(CAMS, (INK, C_V2, C_V1))):
        d = ds[c]
        # (a) each phone's own file clock, same window: the tap sits at a different place in each file
        a = audio(tk["cams"][c]["file"], tc + lo, hi - lo, sr)
        x = np.arange(len(a)) / sr + lo
        env = np.abs(a) / (np.abs(a).max() + 1e-9)
        axes[0].plot(x, 0.42 * env - i, color=col, lw=0.7)
        axes[0].annotate("same sound", (d, 0.44 - i), xytext=(d + 0.1, 0.62 - i), fontsize=8, color=col,
                         arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        # (b) shifted by the measured offset
        b = audio(tk["cams"][c]["file"], tc + d - 0.05, 0.10, sr)
        xb = (np.arange(len(b)) / sr - 0.05) * 1000
        axes[1].plot(xb, b / (np.abs(b).max() + 1e-9), color=col, lw=0.9, label=f"{c}, {LABEL[c]}: shift {d:+.3f} s")
    axes[0].set_yticks([0, -1, -2], [f"{c}\n{LABEL[c]}" for c in CAMS], fontsize=8.5)
    axes[0].set_title("(a) Audio at the same file time in each phone: the same sound lands at a different place", loc="left", fontsize=10, color=INK)
    axes[0].set_xlabel("seconds from the sound in cam1, on each phone's own clock")
    axes[0].set_ylim(-2.3, 0.75)
    axes[1].set_title(f"(b) After shifting each phone by its measured offset (loop error {abs(sy['closure_ms']):.2f} ms; one frame = 16.7 ms)",
                      loc="left", fontsize=10, color=INK)
    axes[1].set_xlabel("milliseconds from the sound")
    axes[1].set_yticks([])
    axes[1].legend(loc="lower right", fontsize=8, frameon=False)
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hvil_sync.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. checkerboard calibration
def fig_calib():
    T, S = takes(), sync()
    tid = "01_C0a_1"
    best = None
    for t1 in (12, 16, 20.5, 26, 32, 40, 50, 60, 70, 80, 90, 8):
        ts = cam_times(T[tid], S[tid], t1)
        res = []
        for c in CAMS:
            img = video_frame(T[tid]["cams"][c]["file"], ts[c])
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCornersSB(g, (9, 6), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            res.append((c, img, ok, corners))
        n = sum(r[2] for r in res)
        if best is None or n > best[0]:
            best = (n, t1, res)
        if n == 3:
            break
    tiles = []
    for c, img, ok, corners in best[2]:
        img = blur_face(img, c)
        if ok:
            cv2.drawChessboardCorners(img, (9, 6), corners, ok)
        tiles.append(label(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA),
                           f"{c}: {'54 corners found' if ok else 'not found'}"))
    print("calib frame t1 =", best[1], "views found", best[0])
    imwrite(OUT / "fig_hvil_calib.jpg", np.hstack(tiles), 82)


# ---------------------------------------------------------------- 4. tape map + orientation overlay
def fig_tape():
    tm = imread(W / "tape_map_c4_c1.png").astype(np.float32)
    blue = tm[..., 0] / (tm[..., 0] + tm[..., 1] + 1e-6)          # blue vs green channel = P(tape)
    yellow, tape = np.array([0.93, 0.90, 0.25]), np.array([0.10, 0.30, 0.85])
    rgb = yellow[None, None] * (1 - blue[..., None]) + tape[None, None] * blue[..., None]
    ov = cv2.cvtColor(imread(W / "orient_overlay" / "08_A2_1_0520.jpg"), cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(10, 4.2))
    ax = fig.add_axes([0.075, 0.14, 0.56, 0.74])
    ax.imshow(rgb, extent=[-180, 180, -90, 90], aspect="auto")
    ax.set_xlabel("longitude on the ball (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-90, 0, 90])
    ax.set_title("(a) Learned tape map of the whole ball (blue = tape)", loc="left", fontsize=10, color=INK)
    bx = fig.add_axes([0.66, 0.02, 0.33, 0.92])
    bx.imshow(ov); bx.axis("off")
    bx.set_title("(b) Camera vs. map at the tracked pose", loc="left", fontsize=10, color=INK)
    fig.savefig(OUT / "fig_hvil_tape.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 5. hand fit and full reconstruction stills
def fig_stills():
    imwrite(OUT / "fig_hvil_hand.jpg", cv2.resize(imread(W / "hand3d_debug" / "08_A2_1_0150.jpg"), (1440, 353),
                                                   interpolation=cv2.INTER_AREA), 82)
    imwrite(OUT / "fig_hvil_recon.jpg", cv2.resize(imread(HV / "demo" / "08_A2_1_frame.jpg"), (900, 900),
                                                    interpolation=cv2.INTER_AREA), 82)


# ---------------------------------------------------------------- 6. ball trajectory and rotation
def fig_traj():
    tid = "08_A2_1"
    b3 = np.load(W / "ball3d" / f"{tid}.npz")
    ori = np.load(W / "ball_orient" / f"{tid}.npz")
    t = ori["t"] - ori["t"][0]
    q = ori["quat_c1_wxyz"]
    ok = np.all(np.isfinite(q), 1)
    R = Rot.from_quat(q[ok][:, [1, 2, 3, 0]])
    step = (R[1:] * R[:-1].inv()).magnitude()
    cum = np.degrees(np.concatenate([[0], np.cumsum(step)]))
    X = b3["X_cam1"]
    kk = [int(np.argmin(np.abs(b3["frame_cam1"] - f))) for f in ori["frame_cam1"]]
    P = X[kk] - np.nanmedian(X[kk], 0)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
    ax[0].plot(t[ok], cum, color=C_V2, lw=2)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("accumulated rotation (deg)")
    ax[0].set_title(f"(a) Accumulated ball rotation, clip {tid}", loc="left", fontsize=10, color=INK)
    ax[0].text(t[ok][-1], cum[-1], f" {cum[-1]:.0f}°", va="center", color=INK, fontsize=9)
    disp = np.linalg.norm(P, axis=1) * 1000
    ax[1].plot(t, disp, color=C_V2, lw=1.4)
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("ball centre offset (mm)")
    ax[1].set_title("(b) Ball centre distance from its median", loc="left", fontsize=10, color=INK)
    for a in ax:
        a.grid(color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hvil_traj.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 7. ball height v1 / v2 / official cache
def fig_height():
    def h(d):
        out = []
        for f in sorted((HV / d).glob("*.npz")):
            z = np.load(f)
            out.append(z["ball_pos"][z["valid"].astype(bool), 0])
        return np.concatenate(out) * 1000
    v1, v2 = h("takes"), h("takes_v2")
    cache = np.load(REPO / "src" / "hw2_dexhand" / "assets" / "caches" / "allegro_ball_grasp_10k.npy")[:, 18] * 1000
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    bins = np.arange(20, 165, 2.5)
    for v, col, name in ((v1, C_V1, f"human, retarget v1 (median {np.median(v1):.0f} mm)"),
                         (v2, C_V2, f"human, retarget v2 (median {np.median(v2):.0f} mm)"),
                         (cache, C_CACHE, f"official Allegro grasp cache (median {np.median(cache):.0f} mm)")):
        w = np.ones_like(v) / len(v) * 100
        ax.hist(v, bins=bins, weights=w, histtype="stepfilled", alpha=0.28, color=col, edgecolor=col, lw=1.6, label=name)
    ax.axvline(125, color=INK, lw=1.2, ls="--")
    ax.text(124, ax.get_ylim()[1] * 0.95, "drop height 125 mm ", ha="right", va="top", fontsize=9, color=INK)
    ax.set_xlabel("ball centre height above the palm (mm)")
    ax.set_ylabel("share of frames (%)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hvil_height.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 8. replay pass rate per motion type
MOTIONS = [("A1", "turn CCW, normal", 393, 470), ("A2", "turn CW, normal", 393, 465), ("A3", "turn CCW, slow", 308, 319),
           ("A4", "turn CW, slow", 463, 483), ("A5", "half turns back and forth", 266, 304),
           ("B1", "horizontal targets", 513, 561), ("B2", "any-direction targets", 578, 752),
           ("D1", "roll forward", 168, 186), ("D2", "roll back", 191, 230), ("D3", "roll to thumb", 167, 233),
           ("D4", "roll to little finger", 139, 184), ("E1", "fingertip-edge rescue", 320, 380),
           ("E2", "side-edge rescue", 232, 398), ("E3", "rescue while turning", 211, 362),
           ("E4", "recover from a poke", 149, 218), ("F1", "real drops", 33, 41)]


def fig_replay():
    rows = MOTIONS[::-1]
    rate = [p / n * 100 for _, _, p, n in rows]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    y = np.arange(len(rows))
    ax.barh(y, rate, color=C_V2, height=0.62)
    for yi, r, (_, _, p, n) in zip(y, rate, rows):
        ax.text(r + 1, yi, f"{r:.0f}%  ({p}/{n})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{c}  {d}" for c, d, _, _ in rows], fontsize=8.5)
    ax.axvline(10, color=C_V1, lw=1.2, ls="--")
    ax.text(11, len(rows) - 0.4, "gate: 10%", color=C_V1, fontsize=8.5)
    ax.axvline(81.0, color=MUTED, lw=1, ls=":")
    ax.text(81.5, -0.9, "all: 81.0%", color=MUTED, fontsize=8.5)
    ax.set_xlim(0, 118); ax.set_ylim(-1.2, len(rows) - 0.2)
    ax.set_xlabel("start states that survive 3 control steps in official physics (%)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hvil_replay.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 9. GIFs
def gif(src, dst, start, dur, fps, width):
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", str(src),
                    "-vf", vf, "-loop", "0", str(dst)], check=True)


def fig_gifs():
    OUT.mkdir(parents=True, exist_ok=True)
    gif(HV / "demo" / "08_A2_1_reconstruction.mp4", OUT / "hvil_reconstruction_08_A2_1.gif", 0, 5, 10, 420)
    gif(HV / "demo" / "08_A2_1_allegro_playback.mp4", OUT / "hvil_allegro_playback_08_A2_1.gif", 0, 10, 15, 480)


# ---------------------------------------------------------------- 10. problem: the yellow chair in the left-front view
def fig_chair():
    old = imread(W / "ball_debug_07_A1_1.jpg")
    h3 = old.shape[0] // 3
    before = cv2.cvtColor(old[h3:2 * h3, 2 * old.shape[1] // 3:], cv2.COLOR_BGR2RGB)   # middle row: circle on the chair
    new = imread(W / "hand3d_debug" / "07_A1_1_0200.jpg")
    after = cv2.cvtColor(new[:, 2 * new.shape[1] // 3:], cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [before.shape[1] / before.shape[0],
                                                                                 after.shape[1] / after.shape[0]]})
    ax[0].imshow(before); ax[1].imshow(after)
    ax[0].set_title("(a) First tracker: green circle on the yellow chair", loc="left", fontsize=10, color=INK)
    ax[1].set_title("(b) Final tracker: blue circle on the ball", loc="left", fontsize=10, color=INK)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_hvil_chair.jpg", dpi=110, pil_kwargs={"quality": 82})
    plt.close(fig)


# ---------------------------------------------------------------- 11. web videos and the physics-replay GIF
def fig_videos():
    vd = OUT / "videos"
    vd.mkdir(parents=True, exist_ok=True)
    for n in ("08_A2_1_reconstruction", "13_B2_2_reconstruction", "09_A3_1_reconstruction",
              "08_A2_1_allegro_playback", "13_B2_2_allegro_playback", "08_A2_1_allegro_physics", "13_B2_2_allegro_physics"):
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(HV / "demo" / f"{n}.mp4"), "-c:v", "libx264",
                        "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
                        "-vf", "scale='min(960,iw)':-2", str(vd / f"hvil_{n}.mp4")], check=True)
    gif(HV / "demo" / "08_A2_1_allegro_physics.mp4", OUT / "hvil_allegro_physics_08_A2_1.gif", 0, 3, 10, 420)


# ---------------------------------------------------------------- 12. camera rig from the hand measurements (human_video_il/量測紀錄.md)
def fig_rig():
    cams = {"cam1 main\n(iPhone 14 Pro Max)": (27, 0, 26, 51, 0), "cam2 right-front\n(iPhone 14)": (24.5, -23, 0, 0, 30),
            "cam3 left-front\n(iPhone 17)": (10, 39, 12.5, 29, 60)}
    cols = [INK, C_V2, C_V1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    a = ax[0]
    a.add_patch(plt.Circle((0, 0), 3.5, color="#d6e84a", ec=MUTED, zorder=3))
    a.text(0, -6.5, "ball (7 cm)", ha="center", fontsize=8, color=MUTED)
    a.annotate("", (-17, 0), (-4.5, 0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
    a.text(-18, 2.5, "wrist side", fontsize=7.5, color=MUTED)
    for (name, (x, y, z, tilt, yaw)), c in zip(cams.items(), cols):
        sgn = -1 if y > 0 else 1                    # side phones turn toward the ball
        d = np.array([-np.cos(np.radians(yaw)), sgn * np.sin(np.radians(yaw))])
        a.scatter([x], [y], s=70, color=c, marker="s", zorder=4)
        a.annotate("", (x + 9 * d[0], y + 9 * d[1]), (x, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8))
        a.plot([x, 0], [y, 0], ls=":", color=c, lw=0.9)
        a.text(x + (2 if x > 5 else -2), y + (3 if y >= 0 else -6), f"{name}\n({x:g}, {y:g}, {z:g}) cm", fontsize=7.5, color=c,
               ha="left" if x > 5 else "right")
    a.set_xlim(-20, 45); a.set_ylim(-34, 50); a.set_aspect("equal")
    a.set_xlabel("x: toward the main camera (cm)"); a.set_ylabel("y: demonstrator's left (cm)")
    a.grid(color=GRID, lw=0.6); a.set_title("(a) Top view, arrows: measured viewing direction", loc="left", fontsize=10, color=INK)
    b = ax[1]
    b.add_patch(plt.Circle((0, 0), 3.5, color="#d6e84a", ec=MUTED, zorder=3))
    for (name, (x, y, z, tilt, yaw)), c in zip(cams.items(), cols):
        r = float(np.hypot(x, y))
        d = np.array([-np.cos(np.radians(tilt)), -np.sin(np.radians(tilt))])
        b.scatter([r], [z], s=70, color=c, marker="s", zorder=4)
        b.annotate("", (r + 9 * d[0], z + 9 * d[1]), (r, z), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.8))
        b.plot([r, 0], [z, 0], ls=":", color=c, lw=0.9)
        b.text(r + 1.5, z + 2.0, f"{name.split(chr(10))[0]}\n{r:.1f} cm away, {z:g} cm up, tilt {tilt}°", fontsize=7.5, color=c)
    b.set_xlim(-8, 62); b.set_ylim(-10, 36); b.set_aspect("equal")
    b.set_xlabel("horizontal distance from the ball (cm)"); b.set_ylabel("height above the ball centre (cm)")
    b.grid(color=GRID, lw=0.6); b.set_title("(b) Side view, arrows: measured tilt", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_hvil_rig.png", dpi=150)
    plt.close(fig)


FIGS = {"rig": fig_rig, "chair": fig_chair, "videos": fig_videos, "setup": fig_setup, "sync": fig_sync, "calib": fig_calib, "tape": fig_tape, "stills": fig_stills,
        "traj": fig_traj, "height": fig_height, "replay": fig_replay, "gifs": fig_gifs}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in a.only:
        FIGS[k]()
        print("done", k)
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:40s} {f.stat().st_size / 1024:8.0f} KB")
