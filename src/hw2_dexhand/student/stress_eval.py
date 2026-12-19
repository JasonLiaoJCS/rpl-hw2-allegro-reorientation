"""Evaluation-only P3 corner screening. These are NOT the TA's hidden tests.

Uses the packaged CPU evaluator and evaluator-owned challenge interface. Never
provides training data or a training command. Reference policies are proxies.
"""
import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
import yaml
from unilab.envs.mdp.events import resolve_env_ids

from hw2_dexhand.eval.challenges import load_challenges
from hw2_dexhand.eval.evaluate import evaluate_cell
from hw2_dexhand.eval.scoring import Rubric
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.tasks.allegro_inhand.terms.randomization import randomize_object_physics

_EVALUATING = ContextVar('p3_corner_evaluation_only', default=False)


@contextmanager
def evaluation_scope():
    token = _EVALUATING.set(True)
    try:
        yield
    finally:
        _EVALUATING.reset(token)


class pinned_com_object_physics(randomize_object_physics):
    """Official randomizer plus an eval-only per-axis COM pin in reset transaction."""
    def __init__(self, cfg, env):
        if not _EVALUATING.get():
            raise RuntimeError('Pinned held-out COM is evaluation-only; training entry refused')
        super().__init__(cfg, env)
        corner = np.asarray(cfg.params['com_corner'], dtype=float)
        if corner.shape != (3,) or not np.isfinite(corner).all() or not np.allclose(np.abs(corner), .02):
            raise ValueError('COM corner must have three coordinates, each +/-0.02m')
        self._corner = torch.tensor(corner, dtype=torch.float32, device=self._device)

    def __call__(self, env, env_ids, **params):
        if not _EVALUATING.get():
            raise RuntimeError('Held-out COM evaluation scope has ended')
        super().__call__(env, env_ids, **params)
        ids = resolve_env_ids(env, env_ids).to(self._device)
        if not ids.numel():
            return
        offsets = self._corner.expand(len(ids), 3)
        ipos = self._rows(self._default_ipos, len(ids)) + offsets[:, None, :]
        self._entity.write_body_ipos_to_sim(ipos, body_ids=self._ipos_ids, env_ids=ids, term_name=self.name)
        self.com_offset[ids] = offsets  # reads proxy must see the actual pinned values.


def scenarios():
    corners = list(itertools.product((-.02, .02), repeat=3))
    indices = np.random.default_rng(20261110).choice(8, 4, replace=False)
    rows = [('mass_low', {'mass': .3}), ('mass_high', {'mass': 2.}),
            ('friction_low', {'friction': .4}), ('friction_high', {'friction': 1.8}),
            ('gain_low', {'gain': .5}), ('gain_high', {'gain': 1.6})]
    rows += [(f'com_corner_{int(i)}', {'corner': list(corners[int(i)])}) for i in indices]
    rows += [
        ('heavy_slippery_weak', {'mass': 2., 'friction': .4, 'gain': .5}),
        ('light_sticky_strong', {'mass': .3, 'friction': 1.8, 'gain': 1.6}),
        ('heavy_corner_weak', {'mass': 2., 'corner': list(corners[0]), 'gain': .5}),
        ('light_slippery_weak', {'mass': .3, 'friction': .4, 'gain': .5}),
        ('heavy_sticky_strong', {'mass': 2., 'friction': 1.8, 'gain': 1.6}),
        ('all_extremes_heavy', {'mass': 2., 'friction': .4, 'corner': list(corners[5]), 'gain': .5}),
    ]
    result = []
    for i, (name, pins) in enumerate(rows):
        physical = {'mass_scale_range': [.3, 2.], 'friction_scale_range': [.4, 1.8],
                    'com_offset_range': [-.02, .02]}
        if 'mass' in pins:
            physical['mass_scale_range'] = [pins['mass']] * 2
        if 'friction' in pins:
            physical['friction_scale_range'] = [pins['friction']] * 2
        event = {'params': physical}
        if 'corner' in pins:
            event['func'] = 'hw2_dexhand.student.stress_eval.pinned_com_object_physics'
            physical['com_corner'] = pins['corner']
        gain = [pins['gain']] * 2 if 'gain' in pins else [.5, 1.6]
        result.append({'name': name, 'description': 'Local evaluation-only endpoint/combination; not TA hidden data.',
                       'episodes': 64, 'seed': 1000 + 100 * i, 'pins': pins,
                       'config': {'env': {'events': {'randomize_object_physics': event,
                           'randomize_hand_gains': {'params': {'kp_scale_range': gain}}}}}})
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def register(suite, name, checkpoint, config, privileged=False):
    import fcntl
    with (suite / '.registry.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _register_locked(suite, name, checkpoint, config, privileged)


def _register_locked(suite, name, checkpoint, config, privileged=False):
    checkpoint = Path(checkpoint).resolve()
    config = Path(config).resolve()
    registry = suite / 'policies.json'
    entries = json.loads(registry.read_text()) if registry.exists() else {}
    pinned = suite / 'configs' / f'{name}.yaml'
    pinned.parent.mkdir(exist_ok=True)
    if not pinned.exists():
        shutil.copyfile(config, pinned)
    if sha(config) != sha(pinned):
        raise ValueError('Policy configuration changed since registration')
    value = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
             'config': str(pinned.resolve()), 'config_sha256': sha(pinned),
             'allow_privileged': privileged}
    if name in entries and entries[name] != value:
        raise ValueError('Refuse to overwrite a policy identity')
    entries[name] = value
    write(registry, entries)


def prepare(suite):
    suite.mkdir(parents=True, exist_ok=False)
    entries = scenarios()
    # Extra seed/pins metadata is ignored by the packaged challenge loader.
    (suite / 'scenarios.yaml').write_text(yaml.safe_dump({'challenges': entries}, sort_keys=False))
    (suite / 'empty_baseline.yaml').write_text('{}\n')
    for name, checkpoint, config, privileged in [
        ('ignores', 'runs/research/p3_base_official/model_399.pt', suite / 'empty_baseline.yaml', False),
        ('reads', 'runs/research/p3g_teacher_research/model_999.pt', 'configs/p3_teacher.yaml', True),
        ('rma_v2', 'models/p3_rma_v2.pt', 'configs/selected/p3_rma_v2.yaml', False),
        ('rma_v1', 'models/p3_rma_v1.pt', 'configs/selected/p3_rma_v1.yaml', False),
        ('history', 'runs/research/p3_history_control/model_1005.pt', 'configs/p3_history_control.yaml', False),
    ]:
        register(suite, name, checkpoint, config, privileged)
    write(suite / 'protocol.json', {'evaluation_only': True, 'not_ta_reference_policies': True,
        'ignores_limit': 'Existing standard adapt PPO: training-range randomization, no sampled physics input. Not a verified replica of the TA fixed-physics reference.',
        'reads_limit': 'Our GPU teacher, not TA privileged reference; extrapolation may fail.',
        'episodes': 64, 'num_envs': 16, 'scenarios_sha256': sha(suite / 'scenarios.yaml'),
        'scenario_count': len(entries), 'screening_only': True,
        'limits': 'Four round-seed clusters per scenario: exploratory intervals; strongest claims require additional predeclared seeds. Never train on these scenarios.'})
    print('Prepared', len(entries), 'evaluation-only scenarios')


def normalization(matrix, repeats=10000):
    """Joint resampling of whole round-seed blocks, including reference uncertainty."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != 3 or len(matrix) < 2 or not np.isfinite(matrix).all():
        raise ValueError('Expected >=2 complete round-seed clusters x [student, ignores, reads]')
    means = matrix.mean(axis=0)
    gap = means[2] - means[1]
    draws = matrix[np.random.default_rng(20261110).integers(len(matrix), size=(repeats, len(matrix)))].mean(axis=1)
    gaps = draws[:, 2] - draws[:, 1]
    valid = gaps > 0
    bad_fraction = float((~valid).mean())
    values = np.clip((draws[valid, 0] - draws[valid, 1]) / gaps[valid], 0., 1.)
    return {'proxy_normalized_point': float(np.clip((means[0] - means[1]) / gap, 0., 1.)) if gap > 0 else None,
            'reference_gap': float(gap), 'nonpositive_reference_gap_bootstrap_fraction': bad_fraction,
            'proxy_normalized_exploratory_95ci': np.quantile(values, [.025, .975]).tolist() if gap > 0 and bad_fraction == 0 else [0., 1.],
            # bool(): with an inverted reference `gap > 0` is numpy.False_, which json cannot write.
            'normalization_identifiable_in_bootstrap': bool(gap > 0 and bad_fraction == 0),
            'absolute_goals': float(means[0]), 'absolute_goals_cluster_95ci': np.quantile(draws[:, 0], [.025, .975]).tolist(),
            'round_seed_clusters': len(matrix),
            'note': 'If any resample has inverted/zero reference ordering, normalized uncertainty is reported as uninformative [0,1]; invalid draws are not silently discarded.'}


def summary(suite, name):
    directory = suite / name
    paths = list(directory.glob('*.json'))
    results = {p.stem: json.loads(p.read_text()) for p in paths if p.stem != 'summary'}
    if not {'ignores', 'reads'} <= results.keys():
        return
    output = {'scenario': name, 'not_ta_hidden_score': True, 'policies': {}}
    for policy, raw in results.items():
        if policy in ('ignores', 'reads'):
            continue
        arrays = []
        for role in (policy, 'ignores', 'reads'):
            data = results[role]['result']
            if data['error']:
                raise ValueError(data['error'])
            episodes = data['metrics']['episodes']
            groups = sorted({e['round_index'] for e in episodes})
            if len(episodes) != 64 or groups != [0, 1, 2, 3]:
                raise ValueError('Expected64 episodes /4 complete16-env clusters')
            for group in groups:
                if sorted(e['env_index'] for e in episodes if e['round_index'] == group) != list(range(16)):
                    raise ValueError('Duplicate/missing environment in cluster')
            if not np.isclose(np.mean([e['goals_reached'] for e in episodes]), data['metrics']['summary']['goals_per_episode']):
                raise ValueError('Episode means contradict official summary')
            arrays.append([np.mean([e['goals_reached'] for e in episodes if e['round_index'] == k]) for k in groups])
        output['policies'][policy] = normalization(np.array(arrays).T)
        output['policies'][policy]['drop_rate'] = raw['result']['metrics']['summary']['drop_rate']
    write(directory / 'summary.json', output)


def run(suite, name, roles=None):
    protocol = json.loads((suite / 'protocol.json').read_text())
    if not protocol['evaluation_only'] or sha(suite / 'scenarios.yaml') != protocol['scenarios_sha256']:
        raise ValueError('Evaluation suite changed')
    source = yaml.safe_load((suite / 'scenarios.yaml').read_text())['challenges']
    spec_data = next(x for x in source if x['name'] == name)
    challenge = next(x for x in load_challenges(suite / 'scenarios.yaml') if x.name == name)
    policies = json.loads((suite / 'policies.json').read_text())
    for role in roles or policies:
        identity = policies[role]
        if identity['allow_privileged']:
            from hw2_dexhand.eval.config import compose_student
            from hw2_dexhand.student.layout import validate_teacher_layout
            validate_teacher_layout(compose_student(parse_cell('adapt/yaw_absolute/ball'), identity['config']))
        if sha(identity['checkpoint']) != identity['checkpoint_sha256'] or sha(identity['config']) != identity['config_sha256']:
            raise ValueError('Checkpoint/config bytes changed')
        destination = suite / name / f'{role}.json'
        if destination.exists():
            old = json.loads(destination.read_text())
            if (old['identity'] != identity or old['seed'] != spec_data['seed'] or old['result']['error']
                    or old['scenario_sha256'] != protocol['scenarios_sha256']):
                raise ValueError('Existing result is incompatible or failed')
            continue
        with evaluation_scope():
            result = evaluate_cell(parse_cell('adapt/yaw_absolute/ball'), identity['checkpoint'],
                config=identity['config'], episodes=64, num_envs=16, seed=spec_data['seed'],
                device='cpu', rubric=Rubric.load(None), root_dir=Path.cwd(), challenge=challenge,
                allow_privileged=identity['allow_privileged'])
        write(destination, {'role': role, 'identity': identity, 'seed': spec_data['seed'],
                            'scenario_sha256': protocol['scenarios_sha256'], 'result': result.to_dict()})
        if result.error:
            raise RuntimeError(result.error)
        summary(suite, name)
    print('Completed', name, flush=True)


def suite_summary(suite):
    rows = []
    for item in load_challenges(suite / 'scenarios.yaml'):
        summary(suite, item.name)
        path = suite / item.name / 'summary.json'
        rows.append(json.loads(path.read_text()) if path.exists() else {'scenario': item.name, 'policies': {}})
    policy_names = set(json.loads((suite / 'policies.json').read_text())) - {'ignores', 'reads'}
    complete = all(policy_names <= set(row['policies']) for row in rows)
    weakest = {}
    for policy in sorted(policy_names):
        values = [(row['scenario'], row['policies'][policy]) for row in rows if policy in row['policies']]
        if values:
            valid = [(name, value) for name, value in values if value['proxy_normalized_point'] is not None]
            weakest[policy] = {
                'mean_absolute_goals_across_available_scenarios': float(np.mean([v['absolute_goals'] for _, v in values])),
                'minimum_absolute_goals': min(v['absolute_goals'] for _, v in values),
                'lowest_absolute_goals': min(values, key=lambda item: item[1]['absolute_goals'])[0],
                'lowest_valid_proxy_normalized': min(valid, key=lambda item: item[1]['proxy_normalized_point'])[0] if valid else None,
                'scenarios_available': len(values)}
    write(suite / 'suite_summary.json', {'state': 'complete' if complete else 'PARTIAL',
        'not_ta_hidden_score': True, 'scenarios': rows, 'weakest': weakest,
        'limits': 'Proxy policy references; four seed clusters per scenario. No estimate of TA hidden points.'})
    print(json.dumps({'state': 'complete' if complete else 'PARTIAL', 'weakest': weakest}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'add-policy', 'summarize'])
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--scenario')
    parser.add_argument('--roles', nargs='+')
    parser.add_argument('--role')
    parser.add_argument('--checkpoint')
    parser.add_argument('--config')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.suite)
    elif args.action == 'run':
        if not args.scenario:
            parser.error('--scenario required')
        run(args.suite, args.scenario, args.roles)
    elif args.action == 'add-policy':
        if not args.role or not args.checkpoint or not args.config:
            parser.error('add-policy requires role/checkpoint/config')
        register(args.suite, args.role, args.checkpoint, args.config)
        for scenario in load_challenges(args.suite / 'scenarios.yaml'):
            run(args.suite, scenario.name, [args.role])
        suite_summary(args.suite)
    else:
        suite_summary(args.suite)


if __name__ == '__main__':
    # Hydra imports the canonical module for the event class. Share its exact
    # ContextVar instead of creating a second evaluation scope under __main__.
    from hw2_dexhand.student.stress_eval import main as canonical_main
    canonical_main()
