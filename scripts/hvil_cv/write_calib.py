"""Combine rig_start.json and rig_end.json into calib_cam{1,2,3}.json and print the
start->end camera movement and a comparison with the hand-measured geometry.

calib_camX.json: K, dist, R, t (x_camX = R x_cam1 + t, metres; start session), image_size,
plus K_end, dist_end, R_end, t_end (end session), centre in cam1 frame, world frame (flat board).
Usage: python write_calib.py WORK_DIR
"""
import json, pathlib, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

CAMS = ("cam1", "cam2", "cam3")
HAND_CM = {"cam1": (27, 0, 26), "cam2": (24.5, -23, 0), "cam3": (10, 39, 12.5)}
HAND_PITCH = {"cam1": 51, "cam2": 0, "cam3": 29}


def main():
    W = pathlib.Path(sys.argv[1])
    rs = json.loads((W / "rig_start.json").read_text(encoding="utf-8"))
    re_ = json.loads((W / "rig_end.json").read_text(encoding="utf-8"))
    move = {}
    for c in CAMS:
        es, ee = rs["extrinsics"][c], re_["extrinsics"][c]
        Rs, Re = np.array(es["R"]), np.array(ee["R"])
        Cs, Ce = np.array(es["center_in_cam1_m"]), np.array(ee["center_in_cam1_m"])
        dR = float(np.degrees(np.linalg.norm(Rot.from_matrix(Re @ Rs.T).as_rotvec())))
        move[c] = {"center_shift_mm": float(np.linalg.norm(Ce - Cs) * 1000), "rotation_deg": dR,
                   "center_shift_vec_mm_cam1": ((Ce - Cs) * 1000).tolist()}
        ks, ke = rs["intrinsics"][c], re_["intrinsics"][c]
        Ks, Ke = np.array(ks["K"]), np.array(ke["K"])
        out = {"camera": c, "image_size": [1920, 1080],
               "convention": "x_cam = R @ x_cam1 + t (metres); cam1 is the reference frame; OpenCV pinhole, dist = [k1,k2,p1,p2,k3] "
                             "with p1=p2=k3=0, fx=fy, principal point fixed at the image centre; intrinsics pooled from start+end C0a "
                             "(so K == K_end); frame times must use per-frame PTS (timebase.py)",
               "warning": "valid for the C0a takes; the cam1-cam2 ball epipolar check shows per-take extrinsic changes of up to "
                          "~45 px (about 1.5 deg) in several motion takes (work/epi_scan_start.json) - refine per take before use",
               "K": ks["K"], "dist": ks["dist"], "R": es["R"], "t": es["t"], "center_in_cam1_m": es["center_in_cam1_m"],
               "intrinsics_rms_px": ks["rms_px"], "source": f"start C0a ({rs['take']})",
               "K_end": ke["K"], "dist_end": ke["dist"], "R_end": ee["R"], "t_end": ee["t"], "center_in_cam1_m_end": ee["center_in_cam1_m"],
               "intrinsics_rms_px_end": ke["rms_px"], "source_end": f"end C0a ({re_['take']})",
               "start_to_end": move[c],
               "intrinsics_change": {"dfx": float(Ke[0, 0] - Ks[0, 0]), "dfy": float(Ke[1, 1] - Ks[1, 1]),
                                     "dcx": float(Ke[0, 2] - Ks[0, 2]), "dcy": float(Ke[1, 2] - Ks[1, 2])}}
        for tag, r in (("start", rs), ("end", re_)):
            w = r.get("world_from_flat_board")
            if w:
                out[f"world_{tag}"] = {"T_cam1_from_world": w["T_cam1_from_world"], **w["cams"][c],
                                       "note": "world: origin board corner 0 of the board lying on the user's lap (black cloth), not a table; "
                                               "z = board normal toward the cameras (only roughly vertical), x along board rows"}
        (W / f"calib_{c}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"{c}: start->end centre shift {move[c]['center_shift_mm']:.1f} mm, rotation {dR:.2f} deg; "
              f"fx {Ks[0,0]:.1f}->{Ke[0,0]:.1f} fy {Ks[1,1]:.1f}->{Ke[1,1]:.1f} cx {Ks[0,2]:.1f}->{Ke[0,2]:.1f} cy {Ks[1,2]:.1f}->{Ke[1,2]:.1f}")
    # hand-measured comparison: pairwise distances
    print("pairwise camera distances (cm): calibrated start / end / hand-measured")
    for a, b in (("cam1", "cam2"), ("cam1", "cam3"), ("cam2", "cam3")):
        ds = np.linalg.norm(np.subtract(rs["extrinsics"][a]["center_in_cam1_m"], rs["extrinsics"][b]["center_in_cam1_m"])) * 100
        de = np.linalg.norm(np.subtract(re_["extrinsics"][a]["center_in_cam1_m"], re_["extrinsics"][b]["center_in_cam1_m"])) * 100
        dh = np.linalg.norm(np.subtract(HAND_CM[a], HAND_CM[b]))
        print(f"  {a}-{b}: {ds:.1f} / {de:.1f} / {dh:.1f}")
    # relative viewing angles between optical axes
    print("angle between optical axes (deg): calibrated start / hand-measured approx")
    hand_yaw = {"cam1": 180.0, "cam2": 150.0, "cam3": 240.0}  # top-view angle to cam1's axis: cam2 30, cam3 60 deg

    def axis_hand(c):
        p = np.radians(HAND_PITCH[c]); yaw = np.radians(hand_yaw[c])
        return np.array([np.cos(p) * np.cos(yaw), np.cos(p) * np.sin(yaw), -np.sin(p)])
    for a, b in (("cam1", "cam2"), ("cam1", "cam3"), ("cam2", "cam3")):
        za = np.array(rs["extrinsics"][a]["R_cam_to_cam1"]) @ [0, 0, 1]
        zb = np.array(rs["extrinsics"][b]["R_cam_to_cam1"]) @ [0, 0, 1]
        ang = np.degrees(np.arccos(np.clip(za @ zb, -1, 1)))
        angh = np.degrees(np.arccos(np.clip(axis_hand(a) @ axis_hand(b), -1, 1)))
        print(f"  {a}-{b}: {ang:.1f} / {angh:.1f}")
    for tag, r in (("start", rs), ("end", re_)):
        w = r.get("world_from_flat_board")
        if w:
            print(f"world frame ({tag}, flat board frames {w['segment_frames_cam1']}):")
            for c in CAMS:
                v = w["cams"][c]
                print(f"  {c}: centre {np.round(v['center_world_cm'], 1).tolist()} cm, pitch down {v['pitch_down_deg']:.1f} deg (hand {HAND_PITCH[c]})")
    (W / "camera_motion_start_end.json").write_text(json.dumps(move, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
