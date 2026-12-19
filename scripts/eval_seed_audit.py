"""Audit official single-cell evaluations, deduplicate rounds, bootstrap seed batches.

Example: --evaluation 0 result0.json --evaluation 100 result100.json --output audit.json
The scorer JSON omits the base seed: verify supplied seeds against the original job arguments.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', nargs=2, action='append', required=True,
                        metavar=('BASE_SEED', 'RESULT'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows, unique, cell = [], {}, None
    duplicates = 0
    for seed_text, name in args.evaluation:
        seed, path = int(seed_text), Path(name)
        if seed < 0 or seed in [row['base_seed'] for row in rows]:
            raise ValueError('Use distinct nonnegative base seeds')
        raw = path.read_bytes()
        result = json.loads(raw)
        if result.get('error'):
            raise ValueError(f'Failed evaluation: {path}')
        if cell is None:
            cell = result['cell']
        if result['cell'] != cell:
            raise ValueError('Cannot combine different cells')
        metrics = result['metrics']
        summary, episodes = metrics['summary'], metrics['episodes']
        expected = {(r, e) for r in range(4) for e in range(16)}
        if len(episodes) != 64 or {(e['round_index'], e['env_index']) for e in episodes} != expected:
            raise ValueError('Expected exactly four complete 16-env rounds')
        if summary['max_steps'] != 400 or summary['success_tolerance_rad'] != .4:
            raise ValueError('Unexpected official protocol')
        values = np.array([e['goals_reached'] for e in episodes], dtype=float)
        if not np.isfinite(values).all() or not np.isclose(values.mean(), summary['goals_per_episode']):
            raise ValueError('Invalid episode goals/summary')
        for ep in episodes:
            identity = (seed + ep['round_index'], ep['env_index'])
            record = {k: v for k, v in ep.items() if k != 'round_index'}
            if identity in unique:
                if record != unique[identity]:
                    raise ValueError(f'Repeated seed/env differs: {identity}')
                duplicates += 1
            else:
                unique[identity] = record
        rows.append({'base_seed': seed, 'source': name, 'sha256': hashlib.sha256(raw).hexdigest(),
                     'mean_goals': float(values.mean()),
                     'drop_rate': float(np.mean([e['dropped'] for e in episodes]))})
    groups = {}
    for (round_seed, _env_index), record in unique.items():
        groups.setdefault(round_seed, []).append(record)
    if any(len(group) != 16 for group in groups.values()):
        raise ValueError('Incomplete round-seed cluster')
    means = np.array([np.mean([e['goals_reached'] for e in group]) for group in groups.values()])
    rng = np.random.default_rng(20261110)
    draws = means[rng.integers(len(means), size=(10000, len(means)))].mean(axis=1)
    out = {'cell': cell, 'evaluations': rows, 'raw_records': 64 * len(rows),
           'unique_episodes': len(unique), 'exact_duplicate_records': duplicates,
           'round_seed_clusters': len(groups), 'round_seeds': sorted(groups),
           'mean_goals_unique': float(means.mean()),
           'drop_rate_unique': float(np.mean([e['dropped'] for e in unique.values()])),
           'round_seed_cluster_bootstrap_95ci': np.quantile(draws, [.025, .975]).tolist(),
           'method': 'Deduplicate (base_seed+round_index, env_index), then resample whole 16-env round-seed clusters.',
           'bootstrap_seed': 20261110, 'bootstrap_repeats': 10000,
           'limits': ['One trained checkpoint; no training-seed uncertainty.',
                      'Exploratory cluster bootstrap; no universal robustness or algorithm superiority guarantee.',
                      'Base seeds supplied explicitly; corroborate with original job arguments.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
