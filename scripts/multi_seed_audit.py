"""Audit P2 per object before bootstrapping the worst pooled object mean."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

OBJECTS = ('ball', 'cube', 'cylinder')


def summarize(evaluations, *, cell='multi/yaw_absolute'):
    unique = {obj: {} for obj in OBJECTS}
    seeds, duplicates = [], {obj: 0 for obj in OBJECTS}
    for seed, data in evaluations:
        if seed < 0 or seed in [r['base_seed'] for r in seeds]:
            raise ValueError('Distinct nonnegative base seeds required')
        if data.get('error') or data['cell'] != cell:
            raise ValueError(f'Expected successful official {cell} result')
        parts = {p['cell'].rsplit('/', 1)[-1]: p for p in data['parts']}
        if set(parts) != set(OBJECTS) or len(data['parts']) != 3:
            raise ValueError('Expected exactly three objects')
        row = {'base_seed': seed, 'objects': {}}
        for obj in OBJECTS:
            part = parts[obj]
            if part.get('error') or part['cell'] != f'{cell}/{obj}':
                raise ValueError('Invalid object result')
            summary, episodes = part['metrics']['summary'], part['metrics']['episodes']
            if len(episodes) != 64 or {(e['round_index'], e['env_index']) for e in episodes} != {(r, i) for r in range(4) for i in range(16)}:
                raise ValueError('Expected four complete 16-env rounds per object')
            if summary['max_steps'] != 400 or summary['success_tolerance_rad'] != .4:
                raise ValueError('Unexpected evaluation protocol')
            goals = np.array([e['goals_reached'] for e in episodes], dtype=float)
            if not np.isfinite(goals).all() or not np.isclose(goals.mean(), summary['goals_per_episode']):
                raise ValueError('Invalid goals or summary')
            row['objects'][obj] = float(goals.mean())
            for episode in episodes:
                key = (seed + episode['round_index'], episode['env_index'])
                record = {k: v for k, v in episode.items() if k != 'round_index'}
                if key in unique[obj]:
                    if record != unique[obj][key]:
                        raise ValueError(f'Nonidentical repeated seed/env for {obj}: {key}')
                    duplicates[obj] += 1
                else:
                    unique[obj][key] = record
        row['worst'] = min(row['objects'].values())
        if not np.isclose(row['worst'], data['score']['value']):
            raise ValueError('Parent score must be the worst object, not an average')
        seeds.append(row)
    clusters = sorted({key[0] for key in unique['ball']})
    means, objects = [], {}
    for obj in OBJECTS:
        if {key[0] for key in unique[obj]} != set(clusters):
            raise ValueError('Object seed clusters differ')
        values = []
        for cluster in clusters:
            rows = [v for (s, _), v in unique[obj].items() if s == cluster]
            if len(rows) != 16:
                raise ValueError('Incomplete seed cluster')
            values.append(np.mean([e['goals_reached'] for e in rows]))
        means.append(values)
        objects[obj] = {'unique_episodes': len(unique[obj]), 'exact_duplicates': duplicates[obj],
                        'mean_goals': float(np.mean(values)),
                        'drop_rate': float(np.mean([e['dropped'] for e in unique[obj].values()]))}
    matrix = np.array(means).T
    rng = np.random.default_rng(20261110)
    draws = matrix[rng.integers(len(clusters), size=(10000, len(clusters)))].mean(axis=1)
    for i, obj in enumerate(OBJECTS):
        objects[obj]['cluster_bootstrap_95ci'] = np.quantile(draws[:, i], [.025, .975]).tolist()
    return {'cell': cell, 'seeds': seeds, 'objects': objects,
            'round_seed_clusters': len(clusters), 'round_seeds': clusters,
            'worst_pooled_mean': float(matrix.mean(axis=0).min()),
            'worst_pooled_mean_cluster_95ci': np.quantile(draws.min(axis=1), [.025, .975]).tolist(),
            'all_base_seed_worst_above_internal_2_4': all(r['worst'] >= 2.4 for r in seeds),
            'method': 'Deduplicate per object; jointly resample whole round-seed batches across three objects. Take the minimum object mean inside each bootstrap draw.',
            'limits': ['Exploratory interval conditional on a fixed checkpoint and chosen seeds; no training-seed variance.',
                       'Comparing this interval selects models; it is not an independent superiority test.',
                       'Verify base seeds and equal checkpoint/config bytes against original job arguments.'],
            'bootstrap_repeats': 10000, 'bootstrap_seed': 20261110}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', nargs=2, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    evaluations, sources = [], []
    for seed, name in args.evaluation:
        raw = Path(name).read_bytes()
        evaluations.append((int(seed), json.loads(raw)))
        sources.append({'base_seed': int(seed), 'path': name, 'sha256': hashlib.sha256(raw).hexdigest()})
    report = summarize(evaluations)
    report['sources'] = sources
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
