"""Observe an unchanged official CPU rollout and render its first dropped episode.

Snapshots are taken BEFORE a step because terminal steps auto-reset the scene.
The movie ends before that reset; the failure flag comes from the returned done
and time_outs flags. No goals, physics, actions, or success criteria are changed.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
from unisim.backend.mujoco.playback import resolve_render_play_model_files

from hw2_dexhand.eval.config import compose_evaluation, create_env
from hw2_dexhand.eval.challenges import load_challenges
from hw2_dexhand.eval.policy import load_policy, resolve_checkpoint
from hw2_dexhand.eval.rollout import run_evaluation_episodes
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.distill import sha256
from hw2_dexhand.student.interactive import apply_snapshot, draw_target


def array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


class ObserveSteps:
    def __init__(self, env, wrapped, history_steps, min_episode_steps=0):
        self.env, self.wrapped = env, wrapped
        self.ring = deque(maxlen=history_steps)
        self.round_index, self.step_index = -1, 0
        self.selected = None
        self.clip = []
        self.min_episode_steps = min_episode_steps

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    @property
    def episode_length_buf(self):
        return self.wrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.wrapped.episode_length_buf = value
        self.round_index += 1
        self.step_index = 0
        self.active = np.ones(self.env.num_envs, dtype=bool)
        self.ring.clear()

    def step(self, actions):
        if self.selected is None:
            goal = self.env.command_manager.get_term('goal')
            self.ring.append({'step': self.step_index,
                              'state': array(self.env.get_physics_state_snapshot()),
                              'position': array(goal.current_pos()),
                              'target': array(goal.command), 'error': array(goal.error),
                              'action': array(actions)})
        result = self.wrapped.step(actions)
        done = array(result[2]).astype(bool).reshape(-1)
        infos = result[3]
        timeouts = infos.get('time_outs') if isinstance(infos, dict) else None
        timeout = array(timeouts).astype(bool).reshape(-1) if isinstance(timeouts, torch.Tensor) else np.zeros_like(done)
        failures = self.active & done & ~timeout
        if self.selected is None and failures.any() and self.step_index + 1 >= self.min_episode_steps:
            index = int(np.flatnonzero(failures)[0])
            self.selected = {'round_index': self.round_index, 'env_index': index,
                             'terminal_step_zero_based': self.step_index}
            self.clip = [{key: value if key == 'step' else value[index].copy()
                          for key, value in frame.items()} for frame in self.ring]
        self.active &= ~done
        self.step_index += 1
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cell', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=64)
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--history-steps', type=int, default=60)
    parser.add_argument('--min-episode-steps', type=int, default=0,
                        help='Ignore earlier failures when selecting video; still count them in metrics')
    parser.add_argument('--reference', help='Prior official result: compare all episode records exactly')
    parser.add_argument('--challenge-file', help='Evaluation-only challenge suite; never a training overlay')
    parser.add_argument('--scenario', help='One named challenge from --challenge-file')
    args = parser.parse_args()
    if args.num_envs < 1 or args.episodes < 1 or args.episodes % args.num_envs or not 1 <= args.history_steps <= 400 or args.min_episode_steps < 0:
        parser.error('Use positive episodes divisible by num-envs and history-steps in 1..400')
    if bool(args.challenge_file) != bool(args.scenario):
        parser.error('--challenge-file and --scenario must be supplied together')
    from hw2_dexhand.student.stress_eval import evaluation_scope
    with evaluation_scope() if args.challenge_file else nullcontext():
        record(args)


def record(args):
    spec = parse_cell(args.cell)
    if len(spec.per_object()) != 1:
        raise ValueError('Choose one concrete cell; record multi objects separately')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    cfg, drift = compose_evaluation(spec, args.config)
    label = args.cell
    if args.challenge_file:
        if spec.track != 'adapt':
            raise ValueError('Corner stress recording is restricted to adaptation evaluation')
        matches = [x for x in load_challenges(args.challenge_file) if x.name == args.scenario]
        if len(matches) != 1:
            raise ValueError('Expected exactly one named evaluation challenge')
        cfg = matches[0].apply(cfg)
        label += ' @' + matches[0].name
    env = create_env(cfg, num_envs=args.num_envs, root_dir=Path.cwd())
    try:
        loaded = load_policy(cfg, env, args.checkpoint, device='cpu')
        observer = ObserveSteps(env, loaded.wrapped_env, args.history_steps, args.min_episode_steps)
        metrics = run_evaluation_episodes(env, observer, loaded.policy,
                                          rounds=args.episodes // args.num_envs, seed=args.seed)
        data = metrics.to_dict()
        proof = None
        if args.reference:
            reference = json.loads(Path(args.reference).read_text(encoding='utf-8'))
            reference = reference.get('result', reference)
            if reference['cell'] != label:
                raise ValueError('Reference cell differs')
            proof = {'source': args.reference, 'sha256': sha256(args.reference),
                     'episode_records_equal': reference['metrics']['episodes'] == data['episodes']}
            if not proof['episode_records_equal']:
                raise ValueError('Observer episode records differ from the supplied reference')
        result = {'cell': label, 'seed': args.seed, 'metrics': data,
                  'checkpoint': str(resolve_checkpoint(args.checkpoint)),
                  'checkpoint_sha256': sha256(resolve_checkpoint(args.checkpoint)),
                  'config_sha256': sha256(args.config), 'ignored_overlay_fields': drift,
                  'first_failure': observer.selected, 'reference_check': proof,
                  'frames': len(observer.clip),
                  'video_selection_min_episode_steps': args.min_episode_steps,
                  'note': 'Diagnostic observer using official CPU rollout. Pre-terminal snapshots only; no post-drop reset shown. Not a human demo.'}
        (output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        if not observer.clip:
            print('No failure matched the video selector; all episodes still count in metrics. No video generated.')
            return
        index = observer.selected['env_index']
        with tempfile.TemporaryDirectory(prefix='hw2-failure-') as temp:
            files = resolve_render_play_model_files(env, num_envs=args.num_envs, tmp_dir=temp)
            filename = files[index] if isinstance(files, list) else files
            model = (mujoco.MjModel.from_binary_path(str(filename)) if str(filename).endswith('.mjb')
                     else mujoco.MjModel.from_xml_path(str(filename)))
            data_mj = mujoco.MjData(model)
            camera = mujoco.MjvCamera()
            camera.distance, camera.elevation, camera.azimuth = .65, -35, 90
            camera.lookat[:] = [-.01, -.01, .14]
            with mujoco.Renderer(model, height=480, width=640) as renderer:
                with imageio.get_writer(str(output / 'failure.mp4'), fps=20, codec='libx264', quality=8) as writer:
                    for frame in observer.clip:
                        apply_snapshot(model, data_mj, frame['state'])
                        renderer.update_scene(data_mj, camera=camera)
                        draw_target(renderer.scene, frame['position'], frame['target'])
                        image = Image.fromarray(renderer.render())
                        draw = ImageDraw.Draw(image)
                        draw.rectangle((0, 0, 640, 42), fill=(10, 15, 25))
                        draw.text((8, 5), 'OFFICIAL CPU ROLLOUT: PRE-DROP DIAGNOSTIC / NOT HUMAN DEMO', fill='white')
                        draw.text((8, 24), f"env {index} step {frame['step']} error {float(frame['error']):.3f} rad", fill='white')
                        writer.append_data(np.asarray(image))
        np.savez_compressed(output / 'trace.npz', **{
            key: np.stack([frame[key] for frame in observer.clip]) for key in observer.clip[0]})
        print(json.dumps({'first_failure': observer.selected, 'frames': len(observer.clip),
                          'reference_check': proof, 'output': str(output)}), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
