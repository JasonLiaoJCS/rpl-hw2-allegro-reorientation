"""Add a label strip (cell, run, iteration, checkpoint) above each required demo GIF.

The source GIFs are unchanged; each labeled copy keeps every frame and its timing.
Usage: python scripts/label_demo_gifs.py
"""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageSequence

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures" / "demo"
CLIPS = [
    ("p1_ball", "evaluations/research_20261110/demo322_ball.gif",
     "so3_absolute/ball", "run p1g_ball_all_long_s2, iter 1499", "models/p1_ball_v3.pt"),
    ("p1_cube", "evaluations/research_20261110/demo322_cube.gif",
     "so3_absolute/cube", "run p1g_cube_all_long, iter 1499", "models/p1_cube_v2.pt"),
    ("p1_cylinder", "evaluations/research_20261110/demo322_cylinder.gif",
     "so3_absolute/cylinder", "run p1c_cyl_v2_cpuft, iter 2698", "models/p1_cylinder_v3.pt"),
    ("p2_mixed_pool", "evaluations/research_20261110/p2_v5_485_demo.gif",
     "multi/yaw_absolute (mixed pool)", "run p2g_v4_balanced_gamma995_s1, iter 3000", "models/p2_v5.pt"),
    ("p3_adapt_ball", "evaluations/research_20261110/p3_asym_v3_demo_316.gif",
     "adapt/yaw_absolute/ball", "run p3g_v3_asym305_s1, iter 999", "models/p3_asym_v3.pt"),
]


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label(src, dst, lines):
    image = Image.open(src)
    width, height = image.size
    size = max(12, width // 36)
    face = font(size)
    strip = (size + 6) * len(lines) + 6
    frames, durations = [], []
    for frame in ImageSequence.Iterator(image):
        canvas = Image.new("RGB", (width, height + strip), (20, 20, 20))
        canvas.paste(frame.convert("RGB"), (0, strip))
        draw = ImageDraw.Draw(canvas)
        for i, text in enumerate(lines):
            draw.text((8, 4 + i * (size + 6)), text, fill=(255, 255, 255), font=face)
        frames.append(canvas.quantize(colors=255, method=Image.Quantize.MEDIANCUT))
        durations.append(frame.info.get("duration", image.info.get("duration", 80)))
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=durations,
                   loop=image.info.get("loop", 0), optimize=True, disposal=1)
    return len(frames)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for name, src, cell, run, checkpoint in CLIPS:
        src_path, dst_path = REPO / src, OUT / f"{name}.gif"
        count = label(src_path, dst_path, [cell, f"{run}  |  {checkpoint}"])
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        records.append({"labeled": str(dst_path.relative_to(REPO)).replace("\\", "/"), "source": src,
                        "source_sha256": sha(src_path), "labeled_sha256": sha(dst_path), "frames": count,
                        "cell": cell, "run": run, "checkpoint": checkpoint})
    (OUT / "labels.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("labeled", "frames")} for r in records]))


if __name__ == "__main__":
    main()
