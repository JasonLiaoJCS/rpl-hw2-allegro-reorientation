"""Summarize saved pre-terminal traces without rerunning simulation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--z-threshold', type=float, required=True,
                        help='Official task drop threshold in metres; verify the task YAML')
    parser.add_argument('--reference', type=Path, action='append', default=[])
    args = parser.parse_args()
    result_path = args.directory / 'result.json'
    trace_path = args.directory / 'trace.npz'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    selected = result['first_failure']
    if selected is None:
        raise ValueError('No selected failure trace')
    with np.load(trace_path, allow_pickle=False) as trace:
        position, error, action = trace['position'], trace['error'], trace['action']
        if not all(np.isfinite(x).all() for x in (position, error, action)):
            raise ValueError('Nonfinite trace values')
        summary = {
            'first_failure': selected,
            'frame_count': len(position),
            'step_range_zero_based': [int(trace['step'][0]), int(trace['step'][-1])],
            'object_z_metres': {'first': float(position[0, 2]), 'last': float(position[-1, 2]),
                                'min': float(position[:, 2].min()), 'max': float(position[:, 2].max())},
            'specified_z_threshold_metres': args.z_threshold,
            'last_preterminal_height_margin_metres': float(position[-1, 2] - args.z_threshold),
            'error_rad': {'first': float(error[0]), 'last': float(error[-1]),
                          'min': float(error.min()), 'max': float(error.max())},
            'raw_action_max_abs': float(np.abs(action).max()),
            'raw_action_fraction_abs_above_one': float((np.abs(action) > 1).mean()),
            'note': 'Pre-step states only. No terminal state/contact forces; cannot infer impact or causal failure mechanism. Reference episodes share indices, not necessarily identical policy-dependent trajectories.',
            'reference_episodes': [],
            'sources_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [result_path, trace_path, *args.reference]},
        }
    for path in args.reference:
        other = json.loads(path.read_text(encoding='utf-8'))
        if other['cell'] != result['cell']:
            raise ValueError(f'Wrong cell: {path}')
        rows = [e for e in other['metrics']['episodes']
                if e['round_index'] == selected['round_index'] and e['env_index'] == selected['env_index']]
        if len(rows) != 1:
            raise ValueError(f'Expected exactly one matching episode: {path}')
        summary['reference_episodes'].append({'source': str(path), 'episode': rows[0]})
    output = args.directory / 'trace_summary.json'
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
