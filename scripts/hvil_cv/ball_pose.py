"""Ball orientation from the blue-tape pattern seen by several calibrated cameras.

Model: the ball surface is sampled by N Fibonacci directions d_i (ball frame). A map stores,
for each d_i, counts of "blue tape" and "yellow felt" observations, giving p_i = P(blue).
For a frame, every sampled pixel inside the ball's image disc (skin excluded) is back-projected
onto the sphere: n = unit surface normal in the world frame. With ball orientation R
(world <- ball), the pixel looks at ball-frame direction R^T n. The log-likelihood
L(R) = sum_pix [b log p(R^T n) + (1-b) log(1 - p(R^T n))] is maximised around the previous
frame's estimate. The map is seeded from a frame with known orientation (C4 reference pose)
and grown from frames tracked with high confidence.

Everything here is geometry + colour; it never reads the simulator.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import minimize

BLUE = ((95, 90, 50), (130, 255, 255))
YELLOW = ((22, 70, 90), (48, 255, 255))


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


class TapeMap:
    def __init__(self, n=6000):
        self.d = fibonacci_sphere(n)
        self.tree = cKDTree(self.d)
        self.blue = np.zeros(n)
        self.yellow = np.zeros(n)

    def p(self, idx):
        return (self.blue[idx] + 0.5) / (self.blue[idx] + self.yellow[idx] + 1.0)

    def coverage(self, min_obs=3):
        return float(np.mean(self.blue + self.yellow >= min_obs))

    def add(self, dirs_ball, is_blue, w=1.0):
        _, idx = self.tree.query(dirs_ball)
        np.add.at(self.blue, idx, w * is_blue)
        np.add.at(self.yellow, idx, w * (1 - is_blue))
        self._tex = None

    TEX_H, TEX_W = 256, 512

    def texture(self):
        """log p and log(1-p) on an equirectangular grid, for fast vectorised lookups."""
        if getattr(self, "_tex", None) is None:
            th = (np.arange(self.TEX_H) + 0.5) / self.TEX_H * np.pi
            ph = (np.arange(self.TEX_W) + 0.5) / self.TEX_W * 2 * np.pi - np.pi
            T, P = np.meshgrid(th, ph, indexing="ij")
            dirs = np.c_[(np.sin(T) * np.cos(P)).ravel(), (np.sin(T) * np.sin(P)).ravel(), np.cos(T).ravel()]
            _, idx = self.tree.query(dirs)
            p = np.clip(self.p(idx), 1e-3, 1 - 1e-3).reshape(self.TEX_H, self.TEX_W)
            self._tex = (np.log(p), np.log(1 - p))
        return self._tex

    def lookup(self, dirs):
        lp, lq = self.texture()
        th = np.arccos(np.clip(dirs[..., 2], -1, 1))
        ph = np.arctan2(dirs[..., 1], dirs[..., 0])
        i = np.minimum((th / np.pi * self.TEX_H).astype(int), self.TEX_H - 1)
        j = np.minimum(((ph + np.pi) / (2 * np.pi) * self.TEX_W).astype(int), self.TEX_W - 1)
        return lp[i, j], lq[i, j]

    def save(self, path):
        np.savez(path, d=self.d, blue=self.blue, yellow=self.yellow)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        m = cls(len(z["d"]))
        m.blue, m.yellow = z["blue"], z["yellow"]
        return m


@dataclass
class Cam:
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray  # world -> camera rotation
    t: np.ndarray  # world -> camera translation (x_cam = R x_world + t)

    @property
    def centre(self):
        return -self.R.T @ self.t


def pixel_labels(bgr, cx, cy, r, step=3, shrink=0.9):
    """Sample pixels inside the ball disc; return pixel coords and labels (1 blue, 0 yellow)."""
    h, w = bgr.shape[:2]
    x0, x1 = int(max(cx - r, 0)), int(min(cx + r, w - 1))
    y0, y1 = int(max(cy - r, 0)), int(min(cy + r, h - 1))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2)), np.zeros(0)
    hsv = cv2.cvtColor(bgr[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_BGR2HSV)
    b = cv2.inRange(hsv, *BLUE) > 0
    y = cv2.inRange(hsv, *YELLOW) > 0
    ys, xs = np.mgrid[0:hsv.shape[0]:step, 0:hsv.shape[1]:step]
    xs, ys = xs.ravel(), ys.ravel()
    gx, gy = xs + x0, ys + y0
    inside = (gx - cx) ** 2 + (gy - cy) ** 2 < (shrink * r) ** 2
    lab_b, lab_y = b[ys, xs], y[ys, xs]
    keep = inside & (lab_b | lab_y)
    return np.c_[gx[keep], gy[keep]].astype(float), lab_b[keep].astype(float)


def backproject_to_sphere(cam, pix, centre, radius):
    """Unit surface normals (world) where pixel rays first hit the sphere; rays that miss are dropped."""
    if len(pix) == 0:
        return np.zeros((0, 3)), np.zeros(0, bool)
    und = cv2.undistortPoints(pix.reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)
    rays_c = np.c_[und, np.ones(len(und))]
    rays_w = rays_c @ cam.R  # R^T * ray
    rays_w /= np.linalg.norm(rays_w, axis=1, keepdims=True)
    o = cam.centre
    oc = o - centre
    b = rays_w @ oc
    c = oc @ oc - radius ** 2
    disc = b * b - c
    hit = disc > 0
    s = -b[hit] - np.sqrt(disc[hit])
    p = o + s[:, None] * rays_w[hit]
    n = (p - centre) / radius
    # drop grazing points (unreliable near the silhouette)
    view = -rays_w[hit]
    good = np.einsum("ij,ij->i", n, view) > 0.35
    out = np.zeros(len(pix), bool)
    idx = np.where(hit)[0][good]
    out[idx] = True
    return n[good], out


class FrameObs:
    """All back-projected samples of one synchronized frame (world normals + labels)."""

    def __init__(self, normals, labels, cam_ids):
        self.n = normals
        self.b = labels
        self.cam = cam_ids

    @classmethod
    def build(cls, cams, images, circles, centre, radius, step=3):
        ns, bs, cs = [], [], []
        for k, (cam, img, circ) in enumerate(zip(cams, images, circles)):
            if img is None or circ is None or not np.all(np.isfinite(circ)):
                continue
            pix, lab = pixel_labels(img, *circ, step=step)
            n, ok = backproject_to_sphere(cam, pix, centre, radius)
            ns.append(n)
            bs.append(lab[ok])
            cs.append(np.full(len(n), k))
        if not ns:
            return cls(np.zeros((0, 3)), np.zeros(0), np.zeros(0, int))
        return cls(np.concatenate(ns), np.concatenate(bs), np.concatenate(cs))


def loglik(R, obs, tmap):
    if len(obs.n) == 0:
        return 0.0
    _, idx = tmap.tree.query(obs.n @ R)  # rows: R^T n
    p = np.clip(tmap.p(idx), 1e-3, 1 - 1e-3)
    return float(np.sum(obs.b * np.log(p) + (1 - obs.b) * np.log(1 - p)) / len(obs.n))


_GRID_CACHE = {}


def _ball_grid(radius, n):
    key = (radius, n)
    if key not in _GRID_CACHE:
        g = fibonacci_sphere(n) * np.cbrt(np.random.default_rng(1).random(n))[:, None] * radius
        _GRID_CACHE[key] = np.vstack([np.zeros(3), g])
    return _GRID_CACHE[key]


def refine(R0, obs, tmap, max_step=0.30, max_pts=1500, levels=((0.30, 160), (0.08, 60), (0.02, 40))):
    """Coarse-to-fine search over small rotations about R0 (world <- ball).

    Each level evaluates rotation vectors sampled in a ball of the given radius around the
    current best and keeps the best. Returns R, mean log-likelihood.
    """
    if len(obs.n) > max_pts:
        sel = np.random.default_rng(0).choice(len(obs.n), max_pts, replace=False)
        obs = FrameObs(obs.n[sel], obs.b[sel], obs.cam[sel])
    R_best = R0
    ll_best = None
    for rad, n in levels:
        rad = min(rad, max_step)
        Rs = R_best @ Rot.from_rotvec(_ball_grid(rad, n)).as_matrix()      # (M,3,3), first = current best
        dirs = np.einsum("pi,mij->mpj", obs.n, Rs)                          # R^T n for each candidate
        lp, lq = tmap.lookup(dirs)
        ll = (obs.b * lp + (1 - obs.b) * lq).mean(axis=1)
        k = int(np.argmax(ll))
        R_best, ll_best = Rs[k], float(ll[k])
    return R_best, ll_best


def self_test(seed=0):
    """Synthetic check: random tape pattern, three cameras, known rotation sequence."""
    rng = np.random.default_rng(seed)
    truth = TapeMap(6000)
    # tape = 6 random strips (great-circle segments), width ~0.25 rad
    centres = Rot.random(6, random_state=seed).apply([0, 0, 1])
    for c in centres:
        axis = np.cross(c, rng.normal(size=3)); axis /= np.linalg.norm(axis)
        dist_gc = np.abs(truth.d @ axis)
        near = (dist_gc < 0.12) & (truth.d @ c > 0.6)
        truth.blue[near] = 50
    truth.yellow[truth.blue == 0] = 50
    K = np.array([[1670, 0, 960], [0, 1670, 540], [0, 0, 1.0]])
    radius, centre = 0.035, np.zeros(3)
    cams = []
    for pos in ([0.27, 0, 0.26], [0.245, -0.23, 0.0], [0.10, 0.39, 0.125]):
        pos = np.array(pos)
        z = centre - pos; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.vstack([x, y, z]); t = -R @ pos
        cams.append(Cam(K, np.zeros(5), R, t))
    # synthetic observations directly on the sphere (skip image rendering)
    Rtrue = Rot.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    errs = []
    R_est = Rtrue @ Rot.from_rotvec([0.08, -0.05, 0.06]).as_matrix()
    import time
    t0 = time.time()
    for k in range(40):
        Rtrue = Rtrue @ Rot.from_rotvec([0.02, 0, 0.09]).as_matrix()
        ns, bs = [], []
        for cam in cams:
            v = cam.centre - centre; v /= np.linalg.norm(v)
            pts = truth.d[(truth.d @ v) > 0.4]          # visible normals in world = these, ball frame = R^T
            n_world = pts
            _, idx = truth.tree.query(n_world @ Rtrue)
            ns.append(n_world); bs.append((truth.p(idx) > 0.5).astype(float))
        nn = np.concatenate(ns)
        obs = FrameObs(nn, np.concatenate(bs), np.zeros(len(nn), int))
        R_est, ll = refine(R_est, obs, truth)
        errs.append(np.degrees(Rot.from_matrix(R_est.T @ Rtrue).magnitude()))
    print(f"{(time.time() - t0) / 40 * 1000:.0f} ms per frame")
    return float(np.mean(errs[5:])), float(np.max(errs[5:]))


if __name__ == "__main__":
    m, mx = self_test()
    print(f"synthetic tracking error: mean {m:.2f} deg, max {mx:.2f} deg")
