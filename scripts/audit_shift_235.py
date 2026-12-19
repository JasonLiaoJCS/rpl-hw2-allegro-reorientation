"""Recompute shift-235 official grids and verify portable evidence, without runs/."""
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

REPO=Path(__file__).resolve().parents[1]
BASE=REPO/'evaluations/research_20261110'


def audit():
    result=json.loads((BASE/'shift_235_results.json').read_text())
    sources=0
    for role,policy in result['policies'].items():
        assert policy['state']=='complete',role
        means=[];drops=0
        for source in policy['sources']:
            raw=(REPO/source['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==source['sha256'],source
            data=json.loads(raw);assert not data['error']
            episodes=data['metrics']['episodes'];summary=data['metrics']['summary']
            assert len(episodes)==64
            assert {(e['round_index'],e['env_index']) for e in episodes}=={(r,e) for r in range(4) for e in range(16)}
            assert summary['max_steps']==400 and summary['success_tolerance_rad']==.4
            values=[e['goals_reached'] for e in episodes];assert all(math.isfinite(v) for v in values)
            goals=mean(values);assert goals==summary['goals_per_episode']
            means.append(goals);drops+=sum(e['dropped'] for e in episodes);sources+=1
        assert mean(means)==policy['mean'] and min(means)==policy['minimum']
        assert drops==policy['dropped'] and policy['episodes']==320
    candidate=result['policies']['cyl_v3_cpuft2'];incumbent=result['policies']['cyl_v3']
    assert candidate['promotion_eligible']==(candidate['mean']>incumbent['mean'] and candidate['minimum']>=incumbent['minimum'])
    assert not candidate['promotion_eligible']
    links=0
    for filename in ('entropy_followup_235.md','cylinder_cpuft2_video_review_235.md'):
        path=BASE/filename
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if link.startswith(('https:','http:','#')):continue
            assert (path.parent/link.split('#')[0]).exists(),(filename,link)
            links+=1
    folder=BASE/'p1_cylinder_cpuft2_failure235'
    video=json.loads((folder/'result.json').read_text());trace=json.loads((folder/'trace_summary.json').read_text())
    raw=json.loads((BASE/'p1c_cyl_v3_cpuft2_seed0.json').read_text())
    assert video['metrics']['episodes']==raw['metrics']['episodes']
    assert video['reference_check']['episode_records_equal']
    assert video['checkpoint_sha256']==result['cylinder_resume_audit']['arms']['p1c_cyl_v3_cpuft2']['final_checkpoint_sha256']
    assert hashlib.sha256((folder/'failure.mp4').read_bytes()).hexdigest()==trace['video_sha256']
    assert video['frames']==60 and trace['selected_episode']['goals_reached']==0
    return {'official_result_sources_recomputed':sources,'complete_policy_grids':len(result['policies']),
            'local_links_verified':links,'video_reference_episodes_equal':True,
            'video_checkpoint_and_bytes_verified':True,'candidate_not_promoted':True,
            'limits':'Raw records and saved metadata, not a rerun of training or grade; candidate checkpoint remains in local runs because it was not promoted.'}


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
