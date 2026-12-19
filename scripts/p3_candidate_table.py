"""Refresh a source-hashed comparison; incomplete candidates never pass selection."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path('evaluations/research_20261110')
SUITE = Path('evaluations/p3_stress_v1')
SEEDS = (0, 100, 200, 300, 400)
VALIDATION_SEEDS = (1000, 1100, 1200, 1300, 1400)
RETIRED = {'dagger_s2t':'淘汰：換teacher後平均及public退步',
           'dagger_clipped_s1':'停止：206依完整崩退結束此方向',
           'dagger_clipped_s2':'停止：206取消剩餘驗證，資料PARTIAL'}
CANDIDATES = {
    'rma_v2': ('p3g_rma_candidate', None),
    'rma_v2_big': ('p3g_rma_v2_big', 'p3g_rma_v2_big'),
    'rma_gpu_s2': ('p3g_rma_s2', 'p3g_rma_s2'),
    'dagger_full': ('p3g_dagger_full', None),
    'dagger_delay15': ('p3g_dagger_delay15', None),
    'dagger_s2t': ('p3g_dagger_s2t', None),
    'dagger_full_seed2': ('p3g_dagger_full_seed2', None),
    'dagger_full_seed3': ('p3g_dagger_full_seed3', None),
    'dagger_clipped_s1': ('p3g_dagger_clipped_s1', None),
    'dagger_clipped_s2': ('p3g_dagger_clipped_s2', None),
}


def read(path, sources):
    raw = path.read_bytes()
    result = json.loads(raw)
    sources.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
    return result


def validate(result):
    if result.get('error') or not result.get('metrics'):
        raise ValueError('Failed or incomplete official evaluation')
    data = result['metrics']
    episodes, summary = data['episodes'], data['summary']
    if len(episodes) != 64 or {(e['round_index'], e['env_index']) for e in episodes} != {(r,e) for r in range(4) for e in range(16)}:
        raise ValueError('Expected four complete 16-env rounds')
    if summary['max_steps'] != 400 or summary['success_tolerance_rad'] != .4:
        raise ValueError('Official evaluation protocol differs')
    goals = np.array([e['goals_reached'] for e in episodes], dtype=float)
    if not np.isfinite(goals).all() or not np.isclose(goals.mean(), summary['goals_per_episode']):
        raise ValueError('Invalid goal values/summary')
    return episodes


def official_summary(results, expected_seeds=SEEDS):
    groups = []
    for seed, result in results:
        episodes = validate(result)
        groups.extend(float(np.mean([e['goals_reached'] for e in episodes if e['round_index'] == r])) for r in range(4))
    if not groups:
        return {'base_seeds_available': 0, 'state': 'PARTIAL'}
    values = np.array(groups)
    draws = values[np.random.default_rng(20261110).integers(len(values), size=(10000, len(values)))].mean(axis=1)
    return {'base_seeds_available': len(results), 'mean_goals': float(values.mean()),
            'drop_rate': float(np.mean([e['dropped'] for _,r in results for e in r['metrics']['episodes']])),
            'minimum_base_seed_mean': min(r['metrics']['summary']['goals_per_episode'] for _,r in results),
            'base_seed_means': {str(s): r['metrics']['summary']['goals_per_episode'] for s,r in results},
            'round_cluster_95ci': np.quantile(draws, [.025,.975]).tolist(),
            'state': 'complete' if [s for s,_ in results] == list(expected_seeds) else 'PARTIAL'}


def candidate(role, prefix, pipeline, *, include_stress=True):
    sources, results, public = [], [], None
    errors = []
    for seed in SEEDS:
        path = BASE/f'{prefix}_seed{seed}.json'
        if seed == 0 and pipeline and not path.exists():
            path = Path('runs/research')/pipeline/'student_official_public.json'
        if not path.exists():
            continue
        try:
            data = read(path, sources)
            if data['cell'] != 'adapt/yaw_absolute/ball':
                raise ValueError('Candidate table requires the exact P3 yaw cell')
            validate(data)
            results.append((seed, data))
            if seed == 0:
                children = data.get('challenges', [])
                for item in children:
                    validate(item)
                public = {item['cell'].split('@', 1)[-1]: item['metrics']['summary']['goals_per_episode'] for item in children}
        except (ValueError, KeyError) as exc:
            errors.append(f'{path}: {exc}')
    stress = []
    for folder in sorted(SUITE.iterdir()) if include_stress else []:
        path = folder/f'{role}.json'
        if folder.is_dir() and path.exists():
            item = read(path, sources)
            validate(item['result'])
            entry = {'scenario': folder.name, 'goals': item['result']['metrics']['summary']['goals_per_episode']}
            summary_path = folder/'summary.json'
            if summary_path.exists():
                diagnostic = read(summary_path, sources).get('policies', {}).get(role, {})
                entry.update(proxy_normalized_point=diagnostic.get('proxy_normalized_point'),
                             proxy_identifiable=diagnostic.get('normalization_identifiable_in_bootstrap', False))
            stress.append(entry)
    validation = []
    hold_prefix = 'p3_rma_v2' if role == 'rma_v2' else prefix
    for seed in VALIDATION_SEEDS:
        path = BASE/'holdout'/f'{hold_prefix}_seed{seed}.json'
        if path.exists():
            try:
                data = read(path, sources)
                if data['cell'] != 'adapt/yaw_absolute/ball':
                    raise ValueError('Wrong supplementary validation cell')
                validate(data)
                validation.append((seed,data))
            except (ValueError,KeyError) as exc:
                errors.append(f'{path}: {exc}')
    return {'official': official_summary(results), 'public': public,
            'public_complete': public is not None and len(public) == 8,
            'stress_count': len(stress), 'stress': stress,
            'stress_mean': float(np.mean([x['goals'] for x in stress])) if stress else None,
            'stress_min': min(x['goals'] for x in stress) if stress else None,
            'validation_1000_1400': official_summary(validation, VALIDATION_SEEDS),
            'sources': sources, 'errors': errors}


def metric_gate(row, baseline):
    return all(gate_checks(row, baseline).values())


def effective_checks(role, row, baseline):
    """Retain the raw gate and label one coordinator-approved, post-hoc exception."""
    checks = gate_checks(row, baseline)
    decision = None
    if (role == 'dagger_full_seed2' and row['stress_count'] == baseline['stress_count'] == 16
            and row['stress_mean'] == 10.4169921875 and baseline['stress_mean'] == 10.4287109375):
        decision = {'peer_message':200, 'check':'stress_mean', 'decision':'依 Claude 決定，視為持平',
                    'raw_difference':row['stress_mean']-baseline['stress_mean'],
                    'post_hoc':True, 'statistical_equivalence_established':False,
                    'scope':'Only this named candidate and these exact full16 means; all other checks remain required'}
        if 'stress_mean' in checks:
            checks = dict(checks, stress_mean=True)
    return checks, decision


def gate_checks(row, baseline):
    complete = all(x['official']['state'] == 'complete' and x['stress_count'] == 16 and x['public_complete'] for x in (row, baseline))
    checks = {'complete_development_matrix': bool(complete and not row['errors'] and not baseline['errors'])}
    if not checks['complete_development_matrix']:
        return checks
    a = {x['scenario']: x['goals'] for x in row['stress']}
    b = {x['scenario']: x['goals'] for x in baseline['stress']}
    checks['same_scenario_names'] = set(a) == set(b) and set(row['public']) == set(baseline['public'])
    if not checks['same_scenario_names']:
        return checks
    checks.update(
        development_mean=row['official']['mean_goals'] >= baseline['official']['mean_goals'],
        development_minimum=row['official']['minimum_base_seed_mean'] >= baseline['official']['minimum_base_seed_mean'],
        public_no_regression_over_1_5=all(row['public'][s] >= value-1.5 for s,value in baseline['public'].items() if value >= 5),
        mass_high_gain_at_least_1_5='mass_high' in a and a['mass_high'] >= b['mass_high']+1.5,
        stress_mean=row['stress_mean'] >= baseline['stress_mean'],
        light_friction_gain_no_regression_over_2=all(a[s] >= value-2 for s,value in b.items()
            if value >= 5 and (s == 'mass_low' or s.startswith(('friction_','gain_','light_')))))
    validation, reference = row['validation_1000_1400'], baseline['validation_1000_1400']
    checks['complete_supplementary_validation'] = validation['state'] == reference['state'] == 'complete'
    if checks['complete_supplementary_validation']:
        checks['validation_mean'] = validation['mean_goals'] >= reference['mean_goals']
        checks['validation_minimum'] = validation['minimum_base_seed_mean'] >= reference['minimum_base_seed_mean']
    return {key: bool(value) for key,value in checks.items()}


def paired_validation(row, baseline):
    a, b = row['validation_1000_1400'], baseline['validation_1000_1400']
    if a['state'] != 'complete' or b['state'] != 'complete':
        return {'state': 'PARTIAL'}
    differences = np.array([a['base_seed_means'][str(s)]-b['base_seed_means'][str(s)] for s in VALIDATION_SEEDS])
    draws = differences[np.random.default_rng(20261110).integers(5,size=(10000,5))].mean(axis=1)
    return {'state':'complete', 'mean_difference':float(differences.mean()),
            'base_seed_differences':dict(zip(map(str,VALIDATION_SEEDS),differences.tolist())),
            'exploratory_seed_block_95ci':np.quantile(draws,[.025,.975]).tolist(),
            'method':'Paired whole-base-seed means (five blocks), not paired trajectories or independent episodes',
            'used_for_candidate_eligibility':True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE/'p3_candidates_latest.json')
    args = parser.parse_args()
    rows = {role: candidate(role, *paths) for role,paths in CANDIDATES.items()}
    reference = rows['rma_v2']
    identifiable = {x['scenario'] for x in reference['stress'] if x.get('proxy_identifiable')}
    for row in rows.values():
        row['gate_checks'] = gate_checks(row, reference)
        row['passes_metric_gate_only'] = metric_gate(row, rows['rma_v2'])
        row['paired_supplementary_validation'] = paired_validation(row, reference)
        valid = {x['scenario']:x.get('proxy_normalized_point') for x in row['stress'] if x['scenario'] in identifiable and x.get('proxy_identifiable')}
        row['proxy_fixed_reference_scenarios'] = sorted(identifiable)
        row['proxy_identifiable_mean'] = float(np.mean(list(valid.values()))) if identifiable and set(valid)==identifiable and all(x is not None for x in valid.values()) else None
        row['ignored_low_baseline_scenarios_for_individual_veto'] = [x['scenario'] for x in reference['stress'] if x['goals'] < 5]
    for role,row in rows.items():
        row['effective_gate_checks'], row['coordinator_decision'] = effective_checks(role, row, reference)
        row['passes_metric_gate_only'] = all(row['effective_gate_checks'].values())
    for role,row in rows.items():
        row['selection_status'] = RETIRED.get(role, '現役' if role=='rma_v2' else '尚未升級')
        row['method_pair_gate_required'] = role in ('dagger_clipped_s1','dagger_clipped_s2')
    output = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'candidates': rows,
              'gate_version': '20261110_1800_explicit_seed2_stress_tie_exception',
              'limits': 'Exploratory intervals; no training-seed uncertainty. Seeds1000-1400 are now supplementary selection validation, not untouched holdout. Seeds500-900 remain reserved. Baseline<5 scenarios do not individually veto but remain in the full16 mean. Proxy means use the same baseline-identifiable scenario set and never gate selection. Failure-video review remains mandatory.'}
    args.output.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    lines = ['# P3 候選比較（未完成的欄位保留 PARTIAL）', '',
             '| 策略 | 開發五seed均 / 最低 | 公開情境 | stress均 / mass_high / 最差 | 代理正規化 | 補充驗證均 / 最低 | 數據門檻 |',
             '|---|---|---|---|---|---|---|']
    for role,row in rows.items():
        off = row['official']
        score = 'PARTIAL' if off['state'] != 'complete' else f"{off['mean_goals']:.4f} / {off['minimum_base_seed_mean']:.4f}"
        mass = next((x['goals'] for x in row['stress'] if x['scenario']=='mass_high'),None)
        stress = 'PARTIAL' if row['stress_count'] != 16 else f"{row['stress_mean']:.4f} / {mass:.4f} / {row['stress_min']:.4f}"
        validation = row['validation_1000_1400']
        held = 'PARTIAL' if validation['state'] != 'complete' else f"{validation['mean_goals']:.4f} / {validation['minimum_base_seed_mean']:.4f}"
        proxy = 'PARTIAL' if row['proxy_identifiable_mean'] is None else f"{row['proxy_identifiable_mean']:.4f} ({len(identifiable)}情境)"
        gate = '比較基準' if role == 'rma_v2' else ('通過，仍須看影片' if row['passes_metric_gate_only'] else '尚未通過或未完成')
        if row['method_pair_gate_required'] and row['passes_metric_gate_only']:
            gate = '單seed門檻通過；另須雙seed方法驗收'
        gate = RETIRED.get(role, gate)
        lines.append(f"| {role} | {score} ({off['base_seeds_available']}/5) | {len(row['public'] or {})}/8 | {stress} ({row['stress_count']}/16) | {proxy} | {held} | {gate} |")
    lines += ['', '公開八情境的逐項數字、來源SHA與缺項原因見同名JSON。',
              '依16:00規則：開發均與最低不低於v2；public各項不低超過1.5；mass_high至少高1.5、16情境均不低，輕物/摩擦/增益各項不低超過2；補充驗證均與最低不低於v2。影片另行審查。',
              '低值排除以基準策略<5預先固定，不能讓候選跌破5後自行退出否決檢查；16情境平均仍包含所有低值情境。',
              '代理平均只報相同可辨識情境，不當助教分數或選模門檻。1000–1400因用於候選決策，現稱補充驗證，不再宣稱未參與選模；500–900保留最終驗收。',
              '五seed是官方預設held-out抽樣，公開八情境包含in_range；兩者不能混稱為五組範圍內測試。']
    lines += ['dagger_full_seed2 的16情境均值差 −0.01171875：依 Claude 訊息200決定，視為持平。此為看過結果後的本候選例外，未證明統計等效；原始stress_mean門檻仍保留false，其他條件一項都不能省略。']
    lines += ['clipped_s1/s2不能依單seed表格升級：另須依事前protocol，兩組各自通過所有門檻，且雙組主要均值平均 > 18.25493720207093；聯合決策見p3_clipped_pair_review.md。']
    args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
