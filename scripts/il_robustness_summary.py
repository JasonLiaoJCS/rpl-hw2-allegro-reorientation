"""Summarize frozen IL checkpoints over predeclared evaluation seeds 0..4.

This does not run training or evaluation. Intervals are conditional on one
trained checkpoint; training-seed replication is a separate requirement.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--include-dagger-clipped', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    results = repo.parent / 'records/research_plan/results'
    first = repo / 'evaluations/research_20261110'
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    rng = np.random.default_rng(20261110)
    rows = {}
    raw = []
    models = [('bc', 'il_bc_65536.json'), ('clip', 'il_bc_clipped_65536.json'),
              ('dagger', 'il_dagger_65536.json')]
    if args.include_dagger_clipped:
        models.append(('dagger_clip', 'il_dagger_clipped_65536.json'))
    for key, initial in models:
        if key == 'dagger_clip':
            paths = [first / initial] + [first / f'il_dagger_clipped_65536_seed{s}.json' for s in range(1, 5)]
        else:
            archive = first / 'robustness_seed0_4'
            paths = [archive / initial] + [archive / f'il_s1_{key}_robust{s}.json' for s in range(1, 5)]
            if not all(p.exists() for p in paths):
                paths = [first / initial] + [results / f'il_s1_{key}_robust{s}.json' for s in range(1, 5)]
        seeds = []
        arrays = []
        unique = {}
        duplicate_count = 0
        for seed, path in enumerate(paths):
            content = path.read_bytes()
            data = json.loads(content)
            if data.get('error') or data['cell'] != 'so3_absolute/ball':
                raise ValueError(f'Invalid evaluation: {path}')
            metrics = data['metrics']
            summary = metrics['summary']
            episodes = metrics['episodes']
            if len(episodes) != 64 or summary['max_steps'] != 400 or summary['success_tolerance_rad'] != 0.4:
                raise ValueError(f'Unexpected protocol: {path}')
            goals = np.array([ep['goals_reached'] for ep in episodes], dtype=float)
            if not np.isfinite(goals).all() or not np.isclose(goals.mean(), summary['goals_per_episode']):
                raise ValueError(f'Invalid episode values: {path}')
            arrays.append(goals)
            for ep in episodes:
                # Official rollout re-seeds every round with base_seed + round_index.
                # Adjacent base seeds share complete 16-env batches.
                identity = (seed + ep['round_index'], ep['env_index'])
                comparable = {k: v for k, v in ep.items() if k != 'round_index'}
                if identity in unique:
                    if comparable != unique[identity]:
                        raise ValueError(f'Repeated seed/env gave different records: {path}, {identity}')
                    duplicate_count += 1
                else:
                    unique[identity] = comparable
            seeds.append({'seed': seed, 'mean': float(goals.mean()),
                          'drop_rate': sum(bool(ep['dropped']) for ep in episodes) / 64,
                          'source': path.name, 'sha256': hashlib.sha256(content).hexdigest()})
            raw.append(path)
        groups = {}
        for (round_seed, env_index), ep in unique.items():
            groups.setdefault(round_seed, []).append(ep)
        if any(len(group) != 16 for group in groups.values()):
            raise ValueError('Expected complete 16-env round-seed clusters')
        cluster_means = np.array([np.mean([ep['goals_reached'] for ep in group])
                                 for group in groups.values()])
        # Remove exact repeats, then resample whole round-seed batches, keeping
        # within-batch dependence. Only eight unique clusters for base seeds 0..4.
        draws = cluster_means[rng.integers(len(groups), size=(10000, len(groups)))].mean(axis=1)
        ci = np.quantile(draws, [.025, .975]).tolist()
        mean = float(cluster_means.mean())
        rows[key] = {'training_seed': 1, 'episodes': 320, 'seeds': seeds,
                     'unique_episodes': len(unique), 'exact_duplicate_records': duplicate_count,
                     'round_seed_clusters': len(groups),
                     'raw_overlapping_mean': float(np.concatenate(arrays).mean()),
                     'mean': mean, 'drop_rate': float(np.mean([ep['dropped'] for ep in unique.values()])),
                     'round_seed_cluster_bootstrap_95ci': ci,
                     'all_seed_means_above_official_tier3': all(s['mean'] >= 5 for s in seeds),
                     'all_seed_means_and_ci_above_internal_6': min(s['mean'] for s in seeds) >= 6 and ci[0] >= 6,
                     'full_acceptance': 'PENDING independent training seed; not a guarantee on unseen seeds'}
    report = {'cell': 'so3_absolute/ball', 'official_tier3': 5, 'internal_margin': 6,
              'bootstrap_seed': 20261110, 'bootstrap_repeats': 10000,
              'method': 'Deduplicate exact (base seed + round index, env index) records; resample whole round-seed clusters.',
              'supersedes': 'Earlier overlapping 320-row episode bootstrap; old CI is not valid independent-rollout evidence.',
              'limits': ['No training-seed variance included.', 'Only eight round-seed clusters; bootstrap interval remains exploratory.',
                         'Seed 17 is a separate prior replication, not pooled here.',
                         'The models were frozen before seeds 1..4; seed 0 informed earlier exploration.',
                         'Not an algorithm superiority test or full homework score.'], 'models': rows}
    out.mkdir(parents=True)
    for path in raw:
        shutil.copy2(path, out / path.name)
    (out / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    lines = ['# 固定模仿學習模型：重複 seed 校正', '',
             '每個模型為同一個 training seed，官方 CPU 評估 base seed 0–4，各64筆。',
             '官方每一round用base seed+round_index，因此320筆只有128個不同回合（8組round seed），其餘192筆逐欄完全重複。',
             '以下先去除重複，再用整組16-env round seed作cluster bootstrap；不再把320筆當獨立樣本。', '',
             '| 方法 | 各 base seed 平均（0–4） | 去重平均 | 探索性95%區間 | 去重掉落率 |',
             '|---|---|---|---|---|']
    for key, row in rows.items():
        means = ' / '.join(f'{s["mean"]:.3f}' for s in row['seeds'])
        ci = row['round_seed_cluster_bootstrap_95ci']
        lines.append(f'| {key} | {means} | {row["mean"]:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | {row["drop_rate"]:.1%} |')
    lines += ['', '區間以固定模型、八組round seed做整組重抽樣，沒有包含training seed變異；八組仍偏少，不能取代互不重疊的額外評估。',
              '第二個 student training seed 尚待完成，因此不能宣稱完整穩健性驗收通過，也不能保證未見 seed 或老師隱藏評分滿分。',
              '數字來源、SHA-256 與方法限制見 summary.json；原始官方結果保存在同一資料夾。']
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
