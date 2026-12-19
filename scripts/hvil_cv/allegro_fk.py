"""Forward kinematics of the Allegro right hand, parsed from the course MJCF (no mujoco needed).

Everything is expressed in the local frame of the MJCF body `palm`:
+X out of the palm face, +Y toward the index finger, +Z along the fingers.

Joint order (16): ffj0-3, mfj0-3, rfj0-3, thj0-3 (index, middle, ring, thumb).
"""
import pathlib
import xml.etree.ElementTree as ET

import numpy as np

MJCF = (pathlib.Path(__file__).resolve().parents[2]
        / "src/hw2_dexhand/assets/robots/allegro_hand/allegro_right.xml")
FINGERS = ("ff", "mf", "rf", "th")
JOINT_NAMES = [f"{f}j{k}" for f in FINGERS for k in range(4)]
LOWER = np.array([-0.470, -0.196, -0.174, -0.227] * 3 + [0.263, -0.105, -0.189, -0.162])
UPPER = np.array([0.470, 1.610, 1.709, 1.618] * 3 + [1.396, 1.163, 1.644, 1.719])
# fingertip point in the *_tip body frame: centre of the fingertip collision capsule (contact pad)
TIP_OFFSET = {"ff": (0, 0, 0.019), "mf": (0, 0, 0.019), "rf": (0, 0, 0.019), "th": (0, 0, 0.035)}


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, a):
    """Rotation matrices for unit `axis` and angles `a` (any shape) -> (..., 3, 3)."""
    a = np.asarray(a, float)
    x, y, z = axis
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    R = np.empty(a.shape + (3, 3))
    R[..., 0, 0] = c + x * x * C
    R[..., 0, 1] = x * y * C - z * s
    R[..., 0, 2] = x * z * C + y * s
    R[..., 1, 0] = y * x * C + z * s
    R[..., 1, 1] = c + y * y * C
    R[..., 1, 2] = y * z * C - x * s
    R[..., 2, 0] = z * x * C - y * s
    R[..., 2, 1] = z * y * C + x * s
    R[..., 2, 2] = c + z * z * C
    return R


def _defaults(root):
    """class name -> (parent class name, joint attribute dict)."""
    out = {}

    def walk(el, parent):
        for d in el.findall("default"):
            name = d.get("class")
            j = d.find("joint")
            out[name] = (parent, dict(j.attrib) if j is not None else {})
            walk(d, name)
    walk(root.find("default"), None)
    return out


def _joint_attr(defaults, cls, key):
    while cls is not None:
        parent, attrs = defaults[cls]
        if key in attrs:
            return attrs[key]
        cls = parent
    return None


class AllegroFK:
    """Per-finger chains: 4 x (fixed body transform, joint axis) then a fixed tip point."""

    def __init__(self, mjcf=MJCF):
        root = ET.parse(mjcf).getroot()
        defaults = _defaults(root)
        palm = root.find(".//body[@name='palm']")
        self.chains = {}
        for f in FINGERS:
            body = palm.find(f"body[@name='{f}_base']")
            links = []
            while body is not None and not body.get("name").endswith("_tip"):
                pos = np.array([float(v) for v in body.get("pos", "0 0 0").split()])
                R = quat_to_mat([float(v) for v in body.get("quat", "1 0 0 0").split()])
                j = body.find("joint")
                cls = j.get("class") or "allegro_right"
                ax = np.array([float(v) for v in (j.get("axis") or _joint_attr(defaults, cls, "axis")).split()])
                rng = [float(v) for v in (j.get("range") or _joint_attr(defaults, cls, "range")).split()]
                links.append(dict(name=j.get("name"), pos=pos, R=R, axis=ax / np.linalg.norm(ax), range=rng))
                body = next((b for b in body.findall("body")), None)
            tip_pos = np.array([float(v) for v in body.get("pos", "0 0 0").split()]) + np.array(TIP_OFFSET[f])
            self.chains[f] = dict(links=links, tip=tip_pos)
        names = [l["name"] for f in FINGERS for l in self.chains[f]["links"]]
        assert names == JOINT_NAMES, names
        rng = np.array([l["range"] for f in FINGERS for l in self.chains[f]["links"]])
        assert np.allclose(rng[:, 0], LOWER) and np.allclose(rng[:, 1], UPPER), rng

    def finger(self, f, q4, with_frames=False):
        """FK of one finger for q4 of shape (..., 4).

        Returns tip (...,3), and when with_frames: joint origins (...,4,3), joint axes in palm
        frame (...,4,3), distal rotation (...,3,3), keypoints (...,5,3) = base, j1, j2, j3 origins, tip."""
        q4 = np.asarray(q4, float)
        sh = q4.shape[:-1]
        R = np.broadcast_to(np.eye(3), sh + (3, 3)).copy()
        p = np.zeros(sh + (3,))
        origins, axes = [], []
        ch = self.chains[f]
        for k, l in enumerate(ch["links"]):
            p = p + R @ l["pos"]
            R = R @ l["R"]
            origins.append(p)
            axes.append(R @ l["axis"])
            R = R @ axis_angle(l["axis"], q4[..., k])
        tip = p + R @ ch["tip"]
        if not with_frames:
            return tip
        O = np.stack(origins, -2)
        return tip, O, np.stack(axes, -2), R, np.concatenate([O, tip[..., None, :]], -2)

    def tips(self, q16):
        q16 = np.asarray(q16, float)
        return np.stack([self.finger(f, q16[..., 4 * i:4 * i + 4]) for i, f in enumerate(FINGERS)], -2)

    def finger_jac(self, f, q4):
        """Tip position (3,), position Jacobian (3,4), distal z-axis (3,), its Jacobian (3,4)."""
        tip, O, A, R, _ = self.finger(f, q4, with_frames=True)
        Jp = np.cross(A, tip - O).T
        d = R[:, 2]
        Jd = np.cross(A, d).T
        return tip, Jp, d, Jd


if __name__ == "__main__":
    fk = AllegroFK()
    q0 = np.zeros(16)
    q0[12] = 0.263
    np.set_printoptions(precision=4, suppress=True)
    print("tips at q=0 (thumb j0 at lower limit):\n", fk.tips(q0))
    for i, n in enumerate(JOINT_NAMES):
        q = q0.copy()
        q[i] += 0.3
        print(n, "tip delta for +0.3 rad:", fk.tips(q)[i // 4] - fk.tips(q0)[i // 4])
