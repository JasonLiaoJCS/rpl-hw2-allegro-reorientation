"""Retarget v3: v2 plus a contact-preserving fingertip mapping and a no-penetration term.

What v2 got wrong. v2 scales the human fingertip-to-ball-centre vector by 8/7. A human tip
landmark that touches the 35 mm tennis ball sits about 38 mm from its centre (the landmark is
inside the fingertip), so its target lands 38 * 8/7 = 43 mm from the sim ball centre. An Allegro
fingertip is a capsule of radius 12 mm whose centre is the FK tip point, so a touching fingertip
has to be 40 + 12 = 52 mm from the centre of the 40 mm sim ball. Every v2 target therefore asks
the capsule to sit about 9 mm inside the ball: in the v2 states that pass the replay check the
median deepest overlap is 10.5 mm and 99.4% overlap by more than 3 mm (official grasp cache:
0.46 mm and 0.5%).

v3 keeps the v2 driver (ball offset delta(t), same smoothing and bounds) and changes three things:
  1. target_f = ball_sim + unit(tip_h - ball_h) * (CONTACT_DIST + 8/7 * max(|tip_h - ball_h| - HUMAN_TOUCH, 0))
     A touching human fingertip maps to a touching Allegro fingertip; a lifted fingertip keeps
     its (scaled) clearance; the direction from the ball centre is unchanged.
  2. the joint solve has a one-sided term W_PEN * max(0, CONTACT_DIST - dist(capsule axis segment,
     ball centre)), so the direction and prior terms cannot pull a fingertip into the ball.
  3. the joint low-pass of the export (5 frames) moves fingertips that were on the surface into
     the ball or off it (measured on two clips: deepest overlap 0.5 mm before the low-pass,
     2.0 mm median and 14 mm worst after it). So after the low-pass every valid frame is solved
     once more with the full objective and a pull of weight W_REFINE toward its low-passed joints.
CONTACT_DIST = 52 mm - 0.5 mm: the official cache's median contact depth is 0.46 mm.

The weights were chosen on three clips from geometry only (fingertip error, overlap depth, and
how often robot and human fingertips agree on touching the ball), before any replay or training
with v3 data: W_DIR 0.02 -> 0.008 and W_PRIOR 0.005 -> 0.003 because the v2 values pulled touching
fingertips off the surface, W_PEN = 10 for a raw contact depth near 0.5 mm, W_REFINE = 0.05.

Usage: python retarget_v3.py [TAKE ...]  -> human_video_il/takes_v3/<take>.npz + manifest.json
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import retarget as rtg  # noqa: E402
import retarget_v2 as v2  # noqa: E402
from ball_rig import W  # noqa: E402

OUT = W.parent / "takes_v3"
CONTACT_DIST = v2.R_BALL + v2.R_TIP - 0.0005
HUMAN_TOUCH = 0.038
W_PEN = 10.0
W_DIR = 0.008
W_PRIOR = 0.003
W_REFINE = 0.05


def retargeter():
    return rtg.Retargeter(contact_dist=CONTACT_DIST, human_touch=HUMAN_TOUCH, w_pen=W_PEN, w_dir=W_DIR,
                          w_prior=W_PRIOR, w_refine=W_REFINE)


if __name__ == "__main__":
    v2.main(rt=retargeter(), out=OUT, version="retarget_v3", method=__doc__.strip().splitlines()[0],
            extra=dict(contact_dist_m=CONTACT_DIST, human_touch_m=HUMAN_TOUCH, w_pen=W_PEN, w_dir=W_DIR,
                       w_prior=W_PRIOR, w_refine=W_REFINE))
