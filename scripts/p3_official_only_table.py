"""Contingency preview using only official evaluations; never changes submission.yaml."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.p3_candidate_table import BASE, CANDIDATES, candidate


def official_only_checks(row, baseline):
    checks = {'complete_official_matrix': all(
        r['official']['state'] == 'complete' and r['public_complete']
        and r['validation_1000_1400']['state'] == 'complete' and not r['errors']
        for r in (row, baseline))}
    if not checks['complete_official_matrix']:
        return checks
    checks['same_public_scenarios'] = set(row['public']) == set(baseline['public'])
    if not checks['same_public_scenarios']:
        return checks
    checks.update(
        development_mean=row['official']['mean_goals'] >= baseline['official']['mean_goals'],
        development_minimum=row['official']['minimum_base_seed_mean'] >= baseline['official']['minimum_base_seed_mean'],
        public_no_regression_over_1_5=all(row['public'][s] >= v-1.5 for s,v in baseline['public'].items()),
        validation_mean=row['validation_1000_1400']['mean_goals'] >= baseline['validation_1000_1400']['mean_goals'],
        validation_minimum=row['validation_1000_1400']['minimum_base_seed_mean'] >= baseline['validation_1000_1400']['minimum_base_seed_mean'])
    return {k: bool(v) for k,v in checks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE/'p3_official_only_preview.json')
    args = parser.parse_args()
    rows = {role: candidate(role, *paths, include_stress=False) for role,paths in CANDIDATES.items()}
    # Discard even the empty stress fields; the provenance list contains no stress files.
    rows = {role: {k:r[k] for k in ('official','public','public_complete','validation_1000_1400','sources','errors')}
            for role,r in rows.items()}
    for role, row in rows.items():
        row['checks'] = official_only_checks(row, rows['rma_v2'])
        row['passes_numeric_preview'] = all(row['checks'].values())
    output = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'protocol': 'official_only_contingency_v1',
              'preview_only': True, 'candidates': rows,
              'limits': 'No custom stress data is read. No automatic selection or manifest change. Video and rule review remain required. Seeds500-900 stay reserved.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'output': str(args.output), 'candidate_count': len(rows), 'preview_only': True}))


if __name__ == '__main__':
    main()
