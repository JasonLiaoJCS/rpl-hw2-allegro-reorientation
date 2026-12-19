"""Review check: how long do reset states hold the ball with frozen hand targets?

Same reset as hw2_dexhand.student.state_demonstrations.replay_filter (joint targets = joint
angles, zero velocity), but run for 3 s instead of 0.15 s, on the official grasp cache and on
the human-video verified states. Read-only: prints JSON, writes one npz next to this script.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from hw2_dexhand.student.video_demonstrations import contract
from hw2_dexhand.tasks.allegro_inhand.terms.events import load_grasp_cache

CHECK_S = (0.05, 0.15, 0.5, 1.0, 2.0, 3.0)


def run(rows, model_file, setup, z_threshold, seconds=3.0):
    model = mujoco.MjModel.from_xml_path(str(model_file))
    model.opt.timestep = setup["sim_dt_s"]
    data = mujoco.MjData(model)
    key = model.key("home").id
    qpos_ids = np.array([model.joint(n).qposadr[0] for n in setup["joint_names"]])
    control_ids = np.array([model.actuator_trnid[:, 0].tolist().index(model.joint(n).id)
                            for n in setup["joint_names"]])
    ball_geom = model.geom("object").id
    ball_joint = model.body("object").jntadr[0]
    b0 = model.jnt_qposadr[ball_joint]
    v0 = model.jnt_dofadr[ball_joint]
    lo, hi = np.asarray(setup["joint_limits_rad"]).T
    nsub = setup["physics_steps_per_control"]
    ctrl_dt = setup["control_dt_s"]
    n_ctrl = int(round(seconds / ctrl_dt))
    checks = [int(round(s / ctrl_dt)) for s in CHECK_S]

    def hand_contacts():
        geoms = data.contact.geom[:data.ncon]
        contact, side = np.nonzero(geoms == ball_geom)
        keep = model.geom_bodyid[geoms[contact, 1 - side]] != 0
        return contact[keep]

    N = len(rows)
    out = dict(pen0_mm=np.zeros(N), ncon0=np.zeros(N, int), fall_step=np.full(N, n_ctrl + 1),
               disp_mm=np.full((N, len(CHECK_S)), np.nan), peak_speed_first=np.zeros(N),
               qerr_max=np.zeros(N), ncon_end=np.zeros(N, int), q_move_05=np.full(N, np.nan),
               rot_deg_05=np.full(N, np.nan), speed_05=np.full(N, np.nan))
    for i, row in enumerate(rows):
        q = row[:16].clip(lo, hi)
        mujoco.mj_resetDataKeyframe(model, data, key)
        data.qvel.fill(0)
        data.qpos[qpos_ids] = q
        data.qpos[b0:b0 + 7] = row[16:]
        data.ctrl[control_ids] = q
        mujoco.mj_forward(model, data)
        hc = hand_contacts()
        out["ncon0"][i] = len(hc)
        out["pen0_mm"][i] = -1000 * data.contact.dist[hc].min() if len(hc) else 0.0
        quat0 = data.qpos[b0 + 3:b0 + 7].copy()
        for k in range(1, n_ctrl + 1):
            for _ in range(nsub):
                mujoco.mj_step(model, data)
                if k <= 3:
                    out["peak_speed_first"][i] = max(out["peak_speed_first"][i],
                                                     np.linalg.norm(data.qvel[v0:v0 + 3]))
            pos = data.qpos[b0:b0 + 3]
            if not np.isfinite(data.qpos).all() or pos[2] < z_threshold:
                out["fall_step"][i] = k
                break
            out["qerr_max"][i] = max(out["qerr_max"][i], np.max(np.abs(data.qpos[qpos_ids] - q)))
            if k in checks:
                out["disp_mm"][i, checks.index(k)] = 1000 * np.linalg.norm(pos - row[16:19])
            if k == checks[2]:
                out["q_move_05"][i] = np.max(np.abs(data.qpos[qpos_ids] - q))
                dq = np.zeros(3)
                mujoco.mju_subQuat(dq, data.qpos[b0 + 3:b0 + 7], quat0)
                out["rot_deg_05"][i] = np.degrees(np.linalg.norm(dq))
                out["speed_05"][i] = np.linalg.norm(data.qvel[v0:v0 + 3])
        out["ncon_end"][i] = len(hand_contacts())
    return out, checks, n_ctrl


def summary(name, o, checks, n_ctrl):
    pc = lambda x, p=(5, 25, 50, 75, 95): [round(float(v), 2) for v in np.nanpercentile(x, p)]
    alive = {f"{s}s": round(float((o["fall_step"] > c).mean()), 4) for s, c in zip(CHECK_S, checks)}
    held = (o["fall_step"] > n_ctrl) & (o["ncon_end"] > 0)
    ok05 = o["fall_step"] > checks[2]
    rep = dict(
        n=len(o["pen0_mm"]),
        initial_penetration_mm_p5_25_50_75_95=pc(o["pen0_mm"]),
        frac_initial_penetration_gt_1mm=round(float((o["pen0_mm"] > 1).mean()), 4),
        frac_initial_penetration_gt_3mm=round(float((o["pen0_mm"] > 3).mean()), 4),
        initial_hand_contacts_median=float(np.median(o["ncon0"])),
        survival_ball_above_drop_height=alive,
        frac_held_3s_with_contact=round(float(held.mean()), 4),
        peak_ball_speed_first_0p15s_m_per_s_p5_25_50_75_95=pc(o["peak_speed_first"]),
        ball_displacement_mm_median_at=dict(zip((f"{s}s" for s in CHECK_S),
                                                [round(float(np.nanmedian(o["disp_mm"][:, j])), 2)
                                                 for j in range(len(CHECK_S))])),
        ball_displacement_mm_p95_at_0p5s=round(float(np.nanpercentile(o["disp_mm"][:, 2], 95)), 2),
        among_alive_0p5s=dict(
            frac=round(float(ok05.mean()), 4),
            max_joint_move_rad_p50_p95=pc(o["q_move_05"][ok05], (50, 95)),
            ball_rotation_deg_p50_p95=pc(o["rot_deg_05"][ok05], (50, 95)),
            ball_speed_m_per_s_p50_p95=pc(o["speed_05"][ok05], (50, 95)),
            frac_ball_speed_lt_1cm_per_s=round(float((o["speed_05"][ok05] < 0.01).mean()), 4)),
        max_joint_error_rad_p50_p95=pc(o["qerr_max"], (50, 95)),
    )
    print(name, json.dumps(rep, indent=1), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--verified", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--label", default="human_verified_v2")
    a = ap.parse_args()
    cfg, setup = contract("so3_absolute/ball", a.config)
    z = float(cfg.env.terminations.object_dropped.params.z_threshold)
    print(json.dumps(dict(z_threshold=z, control_dt_s=setup["control_dt_s"], sim_dt_s=setup["sim_dt_s"],
                          physics_steps_per_control=setup["physics_steps_per_control"],
                          model=str(cfg.env.scene.model_file))), flush=True)
    rng = np.random.default_rng(0)
    official = load_grasp_cache(cfg.env.events.reset_from_grasp_cache.params.cache_path)
    human = np.load(a.verified)
    save = {}
    for name, rows in (("official_cache", official), (a.label, human)):
        rows = np.asarray(rows, dtype=np.float64)
        idx = np.sort(rng.choice(len(rows), size=min(a.n, len(rows)), replace=False))
        o, checks, n_ctrl = run(rows[idx], cfg.env.scene.model_file, setup, z)
        summary(name, o, checks, n_ctrl)
        save.update({f"{name}__{k}": v for k, v in o.items()})
        save[f"{name}__idx"] = idx
    np.savez_compressed(a.out, **save)


if __name__ == "__main__":
    main()
