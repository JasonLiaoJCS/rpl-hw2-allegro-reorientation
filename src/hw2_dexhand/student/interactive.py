"""Manually steer goal orientation in a MuJoCo window; record video and key events.

Left/right: world yaw. Up/down: pitch (SO3 only). Q/E: roll (SO3 only).
P: pause/resume (Space may be consumed by the viewer UI). Backspace: reset grasp.
Escape or closing the window: finish and save.
The headless option is an explicitly labelled AUTOMATED TEST, never a human demo.
Only this demonstration changes goal commands; official grading is unchanged.
"""

from __future__ import annotations

import argparse
import json
import queue
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from unisim.backend.mujoco.playback import resolve_render_play_model_files

from hw2_dexhand.eval.config import compose_evaluation, create_env
from hw2_dexhand.eval.policy import load_policy, resolve_checkpoint
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import sha256
from hw2_dexhand.tasks.allegro_inhand.quaternion import quat_mul, quat_normalize

KEYS = {262: (2, 1), 263: (2, -1), 265: (1, 1), 264: (1, -1),
        326: (2, 1), 324: (2, -1), 328: (1, 1), 322: (1, -1),
        81: (0, 1), 69: (0, -1)}


def apply_snapshot(model, data, row):
    """UniSim's documented [time,qpos,qvel,mocap_pos,mocap_quat] snapshot layout."""
    expected = 1 + model.nq + model.nv + model.nmocap * 7
    if len(row) != expected:
        raise ValueError(f"Unsupported snapshot layout: {len(row)} values, expected {expected}")
    data.time = float(row[0])
    data.qpos[:] = row[1:1 + model.nq]
    data.qvel[:] = row[1 + model.nq:1 + model.nq + model.nv]
    offset = 1 + model.nq + model.nv
    if model.nmocap:
        data.mocap_pos[:] = row[offset:offset + 3 * model.nmocap].reshape(-1, 3)
        data.mocap_quat[:] = row[offset + 3 * model.nmocap:].reshape(-1, 4)
    mujoco.mj_forward(model, data)


def _draw_axes(scene, origin, quaternion, width, length, alpha):
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quaternion, dtype=np.float64))
    rotation = rotation.reshape(3, 3)
    for axis, color in enumerate(([1, 0.2, 0.2, alpha], [0.2, 1, 0.2, alpha], [0.2, 0.5, 1, alpha])):
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(color))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, width, origin, origin + length * rotation[:, axis])
        scene.ngeom += 1


def draw_target(scene, position, quaternion, current=None):
    """Compare goal axes (thick, solid) to object axes (thin, translucent).

    Both start above the object. Use the task's numerical error for success:
    yaw tasks do not require the complete 3D axis frames to coincide.
    """
    origin = np.asarray(position, dtype=np.float64) + np.array([0, 0, 0.08])
    _draw_axes(scene, origin, quaternion, 0.006, 0.10, 1.0)
    if current is not None:
        _draw_axes(scene, origin, current, 0.0035, 0.08, 0.5)


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", default="so3_absolute/ball")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seconds", "--max-seconds", type=float, default=60.0)
    parser.add_argument("--angle-deg", "--step-degrees", type=float, default=45.0)
    parser.add_argument("--event-log", help="Optional JSON-lines key event log, in addition to video metadata")
    parser.add_argument("--headless-steps", type=int, default=0, help="Automated test only, no human actions")
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.headless_steps < 0 or args.angle_deg <= 0:
        parser.error("seconds/angle must be positive; headless-steps cannot be negative")
    output = Path(args.output or f"outputs/interactive/{time.strftime('%Y%m%d_%H%M%S')}.mp4")
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    automatic = bool(args.headless_steps)
    cfg, _ = compose_evaluation(parse_cell(args.cell), args.config,
                                extra_overrides=["env.max_episode_seconds=3600"])
    env = create_env(cfg, num_envs=1, root_dir=Path.cwd())
    renderer = writer = viewer = None
    events = []
    controls = queue.SimpleQueue()
    frames = 0
    def record_event(event):
        events.append(event)
        if args.event_log:
            path = Path(args.event_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(event) + "\n")
    try:
        env.seed(1)
        env.init_state()
        loaded = load_policy(cfg, env, args.checkpoint, device="cpu")
        wrapped, policy = loaded.wrapped_env, loaded.policy
        goal = env.command_manager.get_term("goal")
        goal.cfg.resample_on_success = False  # manual demonstration only
        target = goal.command.detach().clone()
        with tempfile.TemporaryDirectory(prefix="hw2-goal-viewer-") as temporary:
            files = resolve_render_play_model_files(env, num_envs=1, tmp_dir=temporary)
            filename = files[0] if isinstance(files, list) else files
            model = (mujoco.MjModel.from_binary_path(str(filename)) if str(filename).endswith(".mjb")
                     else mujoco.MjModel.from_xml_path(str(filename)))
            data = mujoco.MjData(model)
            renderer = mujoco.Renderer(model, height=480, width=640)
            camera = mujoco.MjvCamera()
            camera.distance, camera.elevation, camera.azimuth = 0.65, -35, 90
            camera.lookat[:] = [-0.01, -0.01, 0.14]
            if not automatic:
                from mujoco import viewer as native_viewer
                viewer = native_viewer.launch_passive(model, data, key_callback=controls.put)
                viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.65, -35, 90
                viewer.cam.lookat[:] = camera.lookat
            writer = imageio.get_writer(str(output), fps=20, codec="libx264", quality=8)
            paused = False
            finish_requested = False
            limit = args.headless_steps or int(args.seconds / float(env.cfg.ctrl_dt))
            print("AUTOMATED TEST" if automatic else "Click the MuJoCo window, then use arrow keys. P pauses/resumes; Escape finishes.", flush=True)
            play_started = time.monotonic()
            while frames < limit and (viewer is None or viewer.is_running()):
                if not automatic and time.monotonic() - play_started >= args.seconds:
                    break
                started = time.monotonic()
                if automatic and frames in (0, max(1, limit // 2)):
                    controls.put(263)
                while not controls.empty():
                    key = controls.get()
                    if key == 256:
                        print(f"frame {frames}: Escape -> finishing", flush=True)
                        finish_requested = True
                        record_event({"frame": frames, "key_code": key, "event": "finish requested"})
                    elif key in (32, 80):
                        paused = not paused
                        record_event({"frame": frames, "key_code": key, "paused": paused})
                        print(f"frame {frames}: {'paused' if paused else 'resumed'}", flush=True)
                    elif key == 259:
                        wrapped.reset()
                        record_event({"frame": frames, "key_code": key, "event": "manual reset"})
                        print(f"frame {frames}: manual reset", flush=True)
                    elif key in KEYS:
                        axis, direction = KEYS[key]
                        if str(goal.cfg.mode) == "yaw" and axis != 2:
                            continue
                        half = np.deg2rad(args.angle_deg) * direction / 2
                        delta = torch.zeros(1, 4, dtype=target.dtype, device=target.device)
                        delta[0, 0], delta[0, axis + 1] = float(np.cos(half)), float(np.sin(half))
                        target = quat_normalize(quat_mul(delta, target))
                        record_event({"frame": frames, "video_time": frames / 20, "key_code": key,
                                       "target_wxyz": target[0].cpu().tolist(),
                                       "source": "automated smoke" if automatic else "keyboard callback"})
                        print(f"frame {frames}: key {key} -> goal rotated {args.angle_deg * direction:+.0f} deg "
                              f"about {'xyz'[axis]}", flush=True)
                    else:
                        # Feedback for keys the tool does not use, so a missing arrow key is noticed at once.
                        print(f"frame {frames}: key {key} received, not a goal key", flush=True)
                if finish_requested:
                    break
                if paused:
                    time.sleep(0.02)
                    if viewer is not None:
                        viewer.sync()
                    continue
                goal.command.copy_(target)
                goal._refresh_error()
                # Refresh the changed goal observation, without pushing history twice.
                fresh = env._map_observations(env.observation_manager.compute(update_history=False))
                env.state.obs.update(fresh)
                with torch.inference_mode():
                    actions = policy(wrapped.get_observations())
                    _, _, dones, _ = wrapped.step(actions)
                position = goal.current_pos()[0].detach().cpu().numpy()
                quaternion = target[0].detach().cpu().numpy()
                current_quat = goal.current_quat()
                current = None if current_quat is None else current_quat[0].detach().cpu().numpy()
                error = float(goal.error[0])
                # The passive viewer reads model/data on its own thread.
                with viewer.lock() if viewer is not None else nullcontext():
                    apply_snapshot(model, data, env.get_physics_state_snapshot()[0])
                    renderer.update_scene(data, camera=camera)
                    draw_target(renderer.scene, position, quaternion, current)
                    image = Image.fromarray(renderer.render())
                    if viewer is not None:
                        viewer.user_scn.ngeom = 0
                        draw_target(viewer.user_scn, position, quaternion, current)
                if viewer is not None and frames % 5 == 0:
                    # Outside viewer.lock(): set_texts takes the same (non-reentrant) simulate mutex,
                    # so calling it inside the lock deadlocks the window.
                    try:
                        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                          "goal error\nreached if <=",
                                          f"{error:.2f} rad ({np.degrees(error):.0f} deg)\n"
                                          f"{goal.success_tolerance_rad:.2f} rad"))
                    except (AttributeError, TypeError):
                        pass
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, 640, 42), fill=(10, 15, 25))
                draw.text((8, 5), "AUTOMATED SMOKE - NOT HUMAN DEMO" if automatic else "MANUAL GOAL: arrows yaw/pitch, Q/E roll", fill="white")
                draw.text((8, 24), f"{args.cell} | error {error:.3f} rad | frame {frames}", fill="white")
                writer.append_data(np.asarray(image))
                if viewer is not None:
                    viewer.sync()
                if bool(dones.any()):
                    record_event({"frame": frames, "event": "environment reset; manual target retained"})
                frames += 1
                if not automatic:
                    time.sleep(max(0, float(env.cfg.ctrl_dt) - (time.monotonic() - started)))
    finally:
        if viewer is not None:
            viewer.close()
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        env.close()
        output.with_suffix(".json").write_text(json.dumps({
            "cell": args.cell, "checkpoint": str(resolve_checkpoint(args.checkpoint)),
            "checkpoint_sha256": sha256(resolve_checkpoint(args.checkpoint)), "config_sha256": sha256(args.config),
            "automatic_smoke": automatic, "frames": frames, "events": events,
            "note": "Demonstration only; manual goals are not official graded evaluation",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output} and {output.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
