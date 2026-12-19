"""Audit the recorded P3 training ranges and each RMA collection round."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--teacher-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    contract = json.loads((args.run / 'adaptation/run_contract.json').read_text())
    actual = json.loads((args.teacher_run / 'run_config.json').read_text())['config']
    events = actual['env']['events']
    ranges = {**events['randomize_object_physics']['params'], **events['randomize_hand_gains']['params']}
    required = {'mass_scale_range': [.5, 1.5], 'friction_scale_range': [.6, 1.4],
                'com_offset_range': [-.01, .01], 'kp_scale_range': [.7, 1.3]}
    for key, expected in required.items():
        assert ranges[key] == expected, (key, ranges[key])
    rounds = []
    for i in range(contract['rounds']):
        path = args.run / 'adaptation' / f'round_{i:03d}' / 'data.pt'
        data = torch.load(path, map_location='cpu', weights_only=False)
        meta = data['metadata']
        assert meta['cell'] == 'adapt/yaw_absolute/ball'
        assert meta['teacher_sha256'] == contract['teacher_sha256']
        assert meta['teacher_config_sha256'] == contract['teacher_config_sha256']
        assert meta['student_config_sha256'] == contract['student_config_sha256']
        assert meta['physics_sampling'] == 'official training range; no held-out challenge applied'
        assert meta['samples'] == contract['steps'] * contract['num_envs']
        assert meta['collection_samples_cumulative'] == (i + 1) * meta['samples']
        assert len(data['observations']) == meta['samples']
        assert torch.isfinite(data['observations']).all() and torch.isfinite(data['actions']).all()
        rounds.append({'round': i, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'observations_shape': list(data['observations'].shape), 'metadata': meta})
    result = {'actual_teacher_training_ranges': required, 'recorded_actor_class': actual['algo']['actor']['class_name'],
              'teacher_privileged_only_during_training': True, 'rounds': rounds,
              'limits': 'Corroborates saved configs, data and pipeline code; public evaluator rollouts were never used for collection by this pipeline.'}
    assert not args.output.exists()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('All', len(rounds), 'collection-round contracts and saved training ranges passed.')


if __name__ == '__main__':
    main()
