"""Render per-object official CPU rollouts of the submitted P2 model (models/p2_v5.pt).

For each object of multi/yaw_absolute: run the unchanged official evaluation (seed 0, 64 episodes,
16 envs, CPU), check every episode record equals the official seed-0 result, and render
  * a "typical" clip: round 0, env 0 (fixed rule, chosen before looking), first 200 control steps
    or until the episode ends;
  * a "failure" clip: the first episode at seed 0 that ends in a drop after >= 40 steps
    (same rule as the earlier failure reviews), its last 60 pre-drop steps.
Snapshots are taken before each step; terminal steps auto-reset, so clips stop before the reset.
Run inside the RPL-HW2 WSL env from the repo root:
  python scripts/report_figures/render_p2_rollouts.py <out_dir>
Outputs used in the report: evaluations/report_sources_20261115/p2/rollouts/*.mp4 and p2_v5_rollouts.json;
the GIFs in figures/p2/ are 10 fps, 400 px wide conversions of those mp4 files (gif_manifest.json).
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from unisim.backend.mujoco.playback import resolve_render_play_model_files  # noqa: E402

import hw2_dexhand  # noqa: E402
assert str(REPO / 'src') in hw2_dexhand.__file__, hw2_dexhand.__file__
from hw2_dexhand.eval.config import compose_evaluation, create_env  # noqa: E402
from hw2_dexhand.eval.policy import load_policy  # noqa: E402
from hw2_dexhand.eval.rollout import run_evaluation_episodes  # noqa: E402
from hw2_dexhand.eval.tasks import parse_cell  # noqa: E402
from hw2_dexhand.student.interactive import apply_snapshot, draw_target  # noqa: E402

CKPT, CFG = 'models/p2_v5.pt', 'configs/selected/p2_v5.yaml'
REF = REPO / 'evaluations/research_20261110/p2g_v4_balanced_gamma995_s1_seed0.json'
OUT = Path(sys.argv[1])
TYPICAL_STEPS, FAIL_HISTORY, FAIL_MIN = 200, 60, 40


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arr(v):
    return np.array(v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v, copy=True)


class Recorder:
    """Pass-through VecEnv wrapper that keeps pre-step snapshots of every env for every round."""

    def __init__(self, env, wrapped):
        self.env, self.wrapped = env, wrapped
        self.rounds = []
        self.active = None

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    @property
    def episode_length_buf(self):
        return self.wrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.wrapped.episode_length_buf = value
        self.rounds.append([])
        self.active = np.ones(self.env.num_envs, dtype=bool)

    def step(self, actions):
        goal = self.env.command_manager.get_term('goal')
        frame = {'state': arr(self.env.get_physics_state_snapshot()), 'position': arr(goal.current_pos()),
                 'target': arr(goal.command), 'error': arr(goal.error), 'active': self.active.copy()}
        result = self.wrapped.step(actions)
        done = arr(result[2]).astype(bool).reshape(-1)
        frame['success'] = arr(goal.success).astype(bool).reshape(-1)
        frame['done'] = done
        if self.active.any():
            self.rounds[-1].append(frame)
        self.active &= ~done
        return result


def render(env, clip, env_index, path, header):
    with tempfile.TemporaryDirectory(prefix='hw2-p2-') as temp:
        files = resolve_render_play_model_files(env, num_envs=env.num_envs, tmp_dir=temp)
        filename = files[env_index] if isinstance(files, list) else files
        model = (mujoco.MjModel.from_binary_path(str(filename)) if str(filename).endswith('.mjb')
                 else mujoco.MjModel.from_xml_path(str(filename)))
        data = mujoco.MjData(model)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = .65, -35, 90
        cam.lookat[:] = [-.01, -.01, .14]
        with mujoco.Renderer(model, height=480, width=640) as renderer, \
                imageio.get_writer(str(path), fps=20, codec='libx264', quality=8) as writer:
            for f in clip:
                apply_snapshot(model, data, f['state'])
                renderer.update_scene(data, camera=cam)
                draw_target(renderer.scene, f['position'], f['target'])
                img = Image.fromarray(renderer.render())
                d = ImageDraw.Draw(img)
                d.rectangle((0, 0, 640, 42), fill=(10, 15, 25))
                d.text((8, 5), header, fill='white')
                d.text((8, 24), 'step %d   goals so far %d   error %.2f rad' % (f['step'], f['goals'], f['error']),
                       fill='white')
                writer.append_data(np.asarray(img))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = {p['cell']: p for p in json.loads(REF.read_text())['parts']}
    summary = {'checkpoint': CKPT, 'checkpoint_sha256': sha(CKPT), 'config': CFG, 'config_sha256': sha(CFG),
               'reference': str(REF.relative_to(REPO)), 'reference_sha256': sha(REF), 'seed': 0,
               'episodes': 64, 'num_envs': 16, 'device': 'cpu', 'objects': {},
               'selection': {'typical': 'round 0, env 0, first %d control steps or until the episode ends' % TYPICAL_STEPS,
                             'failure': 'first dropped episode (round-major, env order) lasting >= %d steps; '
                                        'last %d pre-drop steps' % (FAIL_MIN, FAIL_HISTORY)},
               'note': 'Official CPU rollout replayed unchanged; snapshots before each step; clips end before the auto-reset. '
                       'Goal axes (thick) drawn above the object. Not a human demo.'}
    for obj in ['ball', 'cube', 'cylinder']:
        cell = 'multi/yaw_absolute/' + obj
        cfg, _drift = compose_evaluation(parse_cell(cell), CFG)
        env = create_env(cfg, num_envs=16, root_dir=Path.cwd())
        try:
            loaded = load_policy(cfg, env, CKPT, device='cpu')
            rec = Recorder(env, loaded.wrapped_env)
            metrics = run_evaluation_episodes(env, rec, loaded.policy, rounds=4, seed=0).to_dict()
            equal = metrics['episodes'] == reference[cell]['metrics']['episodes']
            assert equal, cell + ': episode records differ from the official seed-0 result'
            info = {'goals_per_episode': metrics['summary']['goals_per_episode'],
                    'drop_rate': metrics['summary']['drop_rate'], 'episode_records_equal_official': equal}

            def clip_for(round_index, env_index):
                frames, goals = [], 0
                for step, f in enumerate(rec.rounds[round_index]):
                    if not f['active'][env_index]:
                        break
                    frames.append({'step': step, 'state': f['state'][env_index], 'position': f['position'][env_index],
                                   'target': f['target'][env_index], 'error': float(f['error'][env_index]),
                                   'goals': goals, 'z': float(f['position'][env_index][2])})
                    if f['done'][env_index]:
                        break
                    goals += int(f['success'][env_index])
                return frames

            ep = {(e['round_index'], e['env_index']): e for e in metrics['episodes']}
            typical = clip_for(0, 0)[:TYPICAL_STEPS]
            e0 = ep[(0, 0)]
            render(env, typical, 0, OUT / ('p2_v5_%s_typical.mp4' % obj),
                   'P2 v5 (submitted) | %s | official CPU eval seed 0, round 0, env 0' % cell)
            info['typical'] = {'round': 0, 'env': 0, 'frames': len(typical), 'episode_goals': e0['goals_reached'],
                               'episode_length': e0['length'], 'episode_dropped': e0['dropped'],
                               'goals_before_last_clip_frame': typical[-1]['goals']}
            fail = next((e for e in metrics['episodes'] if e['dropped'] and e['length'] >= FAIL_MIN), None)
            if fail:
                clip = clip_for(fail['round_index'], fail['env_index'])[-FAIL_HISTORY:]
                render(env, clip, fail['env_index'], OUT / ('p2_v5_%s_failure.mp4' % obj),
                       'P2 v5 | %s | seed 0 round %d env %d | last steps before the drop'
                       % (cell, fail['round_index'], fail['env_index']))
                changes = [clip[i]['step'] for i in range(1, len(clip))
                           if np.abs(clip[i]['target'] - clip[i - 1]['target']).max() > 1e-3]
                info['failure'] = {'round': fail['round_index'], 'env': fail['env_index'],
                                   'episode_goals': fail['goals_reached'], 'episode_length': fail['length'],
                                   'frames': len(clip), 'clip_steps': [clip[0]['step'], clip[-1]['step']],
                                   'error_first_last': [clip[0]['error'], clip[-1]['error']],
                                   'object_z_first_last': [clip[0]['z'], clip[-1]['z']],
                                   'goal_change_steps_in_clip': changes}
            summary['objects'][obj] = info
            print(obj, json.dumps(info), flush=True)
        finally:
            env.close()
    (OUT / 'p2_v5_rollouts.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
