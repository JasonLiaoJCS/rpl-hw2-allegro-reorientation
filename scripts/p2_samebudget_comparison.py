"""Compare matched official P2 grids; reselect the worst pooled object inside each draw."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.multi_seed_audit import summarize,OBJECTS


def compare_matrices(reference, method, *, seed=20261111, draws=10000):
    a,b=np.asarray(reference,dtype=float),np.asarray(method,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[0]<2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected finite matched base-seed by object matrices')
    indices=np.random.default_rng(seed).integers(a.shape[0],size=(draws,a.shape[0]))
    ad,bd=a[indices].mean(axis=1),b[indices].mean(axis=1)
    return {'per_object_delta':(b.mean(axis=0)-a.mean(axis=0)).tolist(),
            'per_object_exploratory_base_seed_95ci':np.quantile(bd-ad,[.025,.975],axis=0).T.tolist(),
            'worst_pooled_delta':float(b.mean(axis=0).min()-a.mean(axis=0).min()),
            'worst_pooled_exploratory_base_seed_95ci':np.quantile(bd.min(axis=1)-ad.min(axis=1),[.025,.975]).tolist(),
            'mean_per_base_official_worst_delta':float((b.min(axis=1)-a.min(axis=1)).mean()),
            'method':'Joint paired resampling of five complete base-seed groups across both policies and all objects; take each policy minimum after pooling objects within every draw.'}


def build(repo=REPO):
    base=Path(repo)/'evaluations/research_20261110'
    contract=json.loads((base/'p2_samebudget_contract_250.json').read_text())
    assert contract['baseline_actual_budget_verified']
    policies={};matrices={}
    for role,prefix in (('baseline1024','p2g_baseline_samebudget'),('submitted2048','p2g_r1')):
        evaluations=[];sources=[]
        for seed in (0,100,200,300,400):
            path=base/f'{prefix}_seed{seed}.json';raw=path.read_bytes()
            evaluations.append((seed,json.loads(raw)))
            sources.append({'base_seed':seed,'path':str(path.relative_to(repo)),'sha256':hashlib.sha256(raw).hexdigest()})
        audit=summarize(evaluations)
        assert audit['round_seed_clusters']==20 and all(audit['objects'][o]['unique_episodes']==320 and audit['objects'][o]['exact_duplicates']==0 for o in OBJECTS)
        matrix=np.array([[r['objects'][o] for o in OBJECTS] for r in audit['seeds']])
        objects={o:{'mean_goals':audit['objects'][o]['mean_goals'],
                    'dropped':int(round(audit['objects'][o]['drop_rate']*320)),
                    'episodes':320,'drop_rate':audit['objects'][o]['drop_rate'],
                    'base_seed_means':matrix[:,i].tolist()} for i,o in enumerate(OBJECTS)}
        policies[role]={'objects':objects,'worst_pooled_mean':audit['worst_pooled_mean'],
              'pooled_worst_objects':[o for o in OBJECTS if objects[o]['mean_goals']==audit['worst_pooled_mean']],
              'base_official_worst_scores':[r['worst'] for r in audit['seeds']],
              'mean_per_base_official_worst':float(matrix.min(axis=1).mean()),
              'minimum_base_official_worst':float(matrix.min(axis=1).min()),'sources':sources,
              'actual_checkpoint_ancestry_interactions':147505152}
        matrices[role]=matrix
    differences=compare_matrices(matrices['baseline1024'],matrices['submitted2048'])
    for i,obj in enumerate(OBJECTS):
        differences.setdefault('objects',{})[obj]={'goals_delta_submitted_minus_baseline':differences['per_object_delta'][i],
              'exploratory_base_seed_95ci':differences['per_object_exploratory_base_seed_95ci'][i],
              'drop_delta_percentage_points':100*(policies['submitted2048']['objects'][obj]['drop_rate']-policies['baseline1024']['objects'][obj]['drop_rate'])}
    return {'policies':policies,'differences':differences,'contract_path':'evaluations/research_20261110/p2_samebudget_contract_250.json',
       'frozen_baseline_artifact':'models/p2_baseline1024_seed1.pt',
       'limits':'One training seed per configuration in this comparison; baseline seed2 is pending. Five shared base seeds are paired development evaluation, not five training seeds or 960 independent object-policy trials. Equal interaction ancestry does not mean equal SGD updates, wall time, or restart-discarded machine cost.'}


if __name__=='__main__':
    print(json.dumps(build(),indent=2))
