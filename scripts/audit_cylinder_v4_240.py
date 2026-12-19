"""Recompute candidate and supplemental evidence from the delivered checkout."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

REPO=Path(__file__).resolve().parents[1]
BASE=REPO/'evaluations/research_20261110'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    provenance=json.loads((BASE/'p1_cylinder_v4_provenance.json').read_text())
    for path,digest in ((provenance['model'],provenance['model_sha256']),
                        (provenance['config'],provenance['config_sha256']),
                        (provenance['parent'],provenance['parent_sha256'])):
        assert sha(REPO/path)==digest,path
    seen=set()
    def grid(row):
        assert row.get('state','complete')=='complete'
        values=[];drops=0
        for source in row['sources']:
            path=REPO/source['path'];assert sha(path)==source['sha256'],source
            data=json.loads(path.read_text());assert not data['error']
            records=data['metrics']['episodes'];summary=data['metrics']['summary']
            assert len(records)==64
            assert {(r['round_index'],r['env_index']) for r in records}=={(r,e) for r in range(4) for e in range(16)}
            assert summary['max_steps']==400 and summary['success_tolerance_rad']==.4
            goals=[r['goals_reached'] for r in records];assert all(math.isfinite(v) for v in goals)
            value=mean(goals);assert value==summary['goals_per_episode']
            values.append(value);drops+=sum(r['dropped'] for r in records);seen.add(source['path'])
        assert len(values)==5 and mean(values)==row['mean'] and min(values)==row['minimum'] and drops==row['dropped']
    main=json.loads((BASE/'p1_cylinder_v4_comparison.json').read_text())
    supplemental=json.loads((BASE/'p1_cylinder_v4_supplemental_240.json').read_text())
    for table in (main,supplemental):
        for row in table['policies'].values():grid(row)
    primary_count=len(seen)
    replication=json.loads((BASE/'training_replications_240.json').read_text())
    for row in replication['cube'].values():grid(row)
    grid(replication['cylinder_gpu_parent'])
    branches=json.loads((BASE/'cylinder_continuation_replications_240.json').read_text())['continuation_runs']
    for row in branches.values():
        if row.get('mean') is None:
            assert row['missing_bases']
            continue
        grid({'sources':row['evaluations'],'mean':row['mean'],'minimum':row['minimum'],'dropped':row['dropped']})
    clean=json.loads((BASE/'p1_cylinder_v4_selected_seed0.json').read_text())
    raw=json.loads((BASE/'p1c_cyl_v3_cpuft2_ent005_seed0.json').read_text())
    assert not clean['error'] and clean['metrics']==raw['metrics']
    grade_path=BASE/'grade_cylinder_v4_240/B11501015.json';grade=json.loads(grade_path.read_text())
    assert grade['total_points']==grade['max_points']==15 and len(grade['cells'])==5
    assert all(not cell['error'] for cell in grade['cells'])
    cylinder=next(c for c in grade['cells'] if c['cell']=='so3_absolute/cylinder')
    assert cylinder['checkpoint']==provenance['model'] and cylinder['metrics']==clean['metrics']
    folder=BASE/'p1_cylinder_v4_failure240';video=json.loads((folder/'result.json').read_text())
    trace=json.loads((folder/'trace_summary.json').read_text())
    assert video['checkpoint_sha256']==provenance['model_sha256'] and video['config_sha256']==provenance['config_sha256']
    assert video['metrics']['episodes']==clean['metrics']['episodes'] and video['reference_check']['episode_records_equal']
    assert sha(folder/'failure.mp4')==trace['video_sha256']
    for row in json.loads((REPO/'evaluations/reproducibility/cache_manifest.json').read_text())['files']:
        assert sha(REPO/row['path'])==row['sha256']
    text=(BASE/'tests_240.txt').read_text();assert 'Ran 70 tests' in text and text.rstrip().endswith('OK')
    restored=json.loads((REPO/provenance['restored_grade']['path']).read_text())
    assert restored['total_points']==restored['max_points']==15
    old=json.loads((BASE/'grade_cube_v2_215/B11501015.json').read_text())
    for row in restored['cells']:
        previous=next(c for c in old['cells'] if c['cell']==row['cell'])
        assert row['metrics']==previous['metrics'] and row['checkpoint']==previous['checkpoint']
    assert sha(REPO/'submission.yaml')==provenance['final_manifest_sha256']
    assert provenance['selection_state']=='validated_not_selected' and not provenance['selected_for_submission']
    restored_log=(BASE/'tests_240_restored.txt').read_text()
    assert 'Ran 70 tests' in restored_log and restored_log.rstrip().endswith('OK')
    return {'unique_primary_and_supplemental_sources_recomputed':primary_count,
            'unique_total_with_training_replications_recomputed':len(seen),
            'candidate_full_grade':grade['total_points'],'clean_seed0_and_grade_full_metrics_equal':True,
            'frozen_v4_and_v3_parent_SHA_verified':True,'video_bytes_and_reference_equal':True,
            'canonical_caches_unchanged':3,'recorded_tests_passed':70,
            'supplemental_v3_mean':supplemental['policies']['v3']['mean'],
            'supplemental_v4_mean':supplemental['policies']['v4']['mean'],
            'selection_state':provenance['selection_state'],
            'restored_v3_full_grade':15,'restored_five_cell_metrics_equal_previous':True,
            'limits':'Recomputed raw evidence and verified frozen artifacts; not a new grade or a new no-GPU-simulator installation.'}


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
