"""Reproduce the new P2 table and replication evidence from a plain checkout."""
import hashlib
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.p2_samebudget_comparison import build
from scripts.audit_cylinder_v4_240 import audit as prior_audit

BASE=REPO/'evaluations/research_20261110'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def audit():
    old=prior_audit();assert old['unique_total_with_training_replications_recomputed']==45
    stored=json.loads((BASE/'p2_samebudget_comparison_250.json').read_text())
    rebuilt=build(REPO)
    assert all(stored[k]==v for k,v in rebuilt.items())
    assert sha(REPO/stored['frozen_baseline_artifact'])==stored['frozen_baseline_sha256']
    assert sha(REPO/'configs/research/p2_baseline_samebudget.yaml')==stored['baseline_config_sha256']
    contract=json.loads((BASE/'p2_samebudget_contract_250.json').read_text())
    assert sha(REPO/'models/p2_v3.pt')==contract['selected_checkpoint_sha256']
    assert contract['baseline_actual_interactions']==contract['selected_ancestry_interactions']==147505152
    report=(REPO/'report.md').read_text()
    section=report.split('## P2：同一策略操作三種物件的同樣本對照',1)[1].split('## 進階題',1)[0]
    for obj,label in (('ball','球'),('cube','方塊'),('cylinder','圓柱')):
        row=next(line for line in section.splitlines() if line.startswith('| '+label+' |'))
        cells=[v.strip() for v in row.split('|')[1:-1]]
        for i,role in ((1,'baseline1024'),(2,'submitted2048')):
            m=stored['policies'][role]['objects'][obj]
            assert abs(float(cells[i])-m['mean_goals'])<=.000001
            assert abs(float(cells[i+3].split('%')[0])-100*m['drop_rate'])<=.0001
        assert abs(float(cells[3].split()[0])-stored['differences']['objects'][obj]['goals_delta_submitted_minus_baseline'])<=.000001
    film=BASE/'p2_baseline1024_cube_failure250'
    replay=json.loads((film/'result.json').read_text())
    trace=json.loads((film/'trace_summary.json').read_text())
    reference=json.loads((BASE/'p2_baseline1024_cube_seed0_reference_250.json').read_text())
    raw=json.loads((BASE/'p2g_baseline_samebudget_seed0.json').read_text())
    assert reference==next(p for p in raw['parts'] if p['cell']==replay['cell'])
    assert replay['metrics']['episodes']==reference['metrics']['episodes']
    assert replay['reference_check']['episode_records_equal']
    assert replay['checkpoint_sha256']==stored['frozen_baseline_sha256']
    assert sha(film/'failure.mp4')==trace['video_sha256']
    assert trace['selected_episode'] in replay['metrics']['episodes']
    assert (film/'review_frames.png').is_file()
    other=json.loads((BASE/'shift_250_results.json').read_text())['jobs']
    completed_p1=0
    for key in ('ball_seed2','cylinder_parent2_cpu1','cylinder_parent2_cpu2'):
        row=other[key]
        if row['evaluation_state']=='PARTIAL':
            assert row['missing_bases'] and 'mean' not in row
            continue
        means=[];drops=0
        for source in row['sources']:
            path=REPO/source['path'];assert sha(path)==source['sha256']
            data=json.loads(path.read_text());assert not data['error']
            episodes=data['metrics']['episodes'];assert len(episodes)==64
            means.append(sum(e['goals_reached'] for e in episodes)/64);drops+=sum(e['dropped'] for e in episodes)
        assert len(means)==5 and sum(means)/5==row['mean'] and min(means)==row['minimum'] and drops==row['dropped']
        completed_p1+=1
    log=(BASE/'tests_250.txt').read_text();assert 'Ran 72 tests' in log and log.rstrip().endswith('OK')
    return {'p2_official_source_files_recomputed':10,'report_object_rows_verified':3,
            'p2_baseline_and_incumbent_hashes_verified':True,'exact_ancestry_interactions_each':147505152,
            'p1_new_complete_grids_recomputed':completed_p1,'cylinder_prior_and_replication_sources_recomputed':45,
            'p2_film_reference_episodes_verified':64,'recorded_tests_passed':72,'limits':'Data and artifact audit, not a new official grade. The prior restored manifest grade remains evidence for the unchanged five selected policies.'}


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
