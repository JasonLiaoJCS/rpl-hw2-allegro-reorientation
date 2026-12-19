"""Report all official/public/stress vetoes, preserving source hashes and partial data."""
import json
import numpy as np
from scripts.p3_candidate_table import BASE


def main():
    table = json.loads((BASE/'p3_candidates_latest.json').read_text())
    rows = table['candidates']; ref = rows['rma_v2']
    output = {'reference':'rma_v2', 'branches':{},
              'limits':'DAgger seeds condition on the SAME teacher and initial RMA student; not three independent complete RL training pipelines. No hidden TA score or statistical equivalence is inferred.'}
    lines = ['# P3 DAgger 隨機種子審查', '',
             '| 分支 | 官方五seed均／最低 | 補充驗證均／最低 | 公開格退步超1.5 | 輕物／摩擦／增益退步超2 | 數據結果 |',
             '|---|---|---|---|---|---|']
    for role in ('dagger_full','dagger_full_seed2','dagger_full_seed3','dagger_s2t'):
        row = rows[role]
        public = [{'scenario':s,'baseline':v,'candidate':row['public'][s], 'difference':row['public'][s]-v}
                  for s,v in ref['public'].items() if row['public'] and s in row['public'] and row['public'][s]<v-1.5]
        stress = {e['scenario']:e['goals'] for e in row['stress']}
        protected = [{'scenario':e['scenario'],'baseline':e['goals'],'candidate':stress[e['scenario']],
                      'difference':stress[e['scenario']]-e['goals']}
                     for e in ref['stress'] if e['scenario'] in stress and e['goals']>=5
                     and (e['scenario']=='mass_low' or e['scenario'].startswith(('friction_','gain_','light_')))
                     and stress[e['scenario']] < e['goals']-2]
        record = {'official':row['official'],'supplementary':row['validation_1000_1400'],
                  'public_regressions':public, 'protected_stress_regressions':protected,
                  'raw_gate_checks':row['gate_checks'], 'effective_gate_checks':row['effective_gate_checks'],
                  'coordinator_decision':row['coordinator_decision'],
                  'passes_numeric_gate':row['passes_metric_gate_only'],'sources':row['sources']}
        output['branches'][role] = record
        fmt = lambda x: f"{x['mean_goals']:.6f} / {x['minimum_base_seed_mean']:.6f}" if x['state']=='complete' else 'PARTIAL'
        cases = lambda xs: '; '.join(f"{x['scenario']} {x['difference']:+.6f}" for x in xs) or '無已知超標'
        public_text = cases(public) if row['public_complete'] else 'PARTIAL'
        stress_text = cases(protected) if row['stress_count']==16 else 'PARTIAL'
        lines.append(f"| {role} | {fmt(row['official'])} | {fmt(row['validation_1000_1400'])} | {public_text} | {stress_text} | {'通過數值，仍須看片' if row['passes_metric_gate_only'] else '不通過／未完成'} |")
    repeat_rows = [rows[r]['official'] for r in ('dagger_full','dagger_full_seed2','dagger_full_seed3')]
    if all(r['state']=='complete' for r in repeat_rows):
        means = [r['mean_goals'] for r in repeat_rows]
        output['conditional_dagger_repeats'] = {'means':means,'mean':float(np.mean(means)),
            'sample_standard_deviation':float(np.std(means,ddof=1)), 'replicate_count':3,
            'limits':'Descriptive variability of three DAgger repeats with shared ancestry; not a significance test or independent teacher-training variance.'}
        lines += ['', f"三個DAgger seed的主要五seed平均為 {means}；再取平均 {np.mean(means):.6f}，三次間的樣本標準差 {np.std(means,ddof=1):.6f}。這是描述性變異，不是顯著性結論。"]
    lines += ['', 'seed1/2/3共用同一teacher與初始RMA，僅改DAgger的資料收集／擬合隨機種子；s2t另換teacher及其對應的RMA，不能混作同一控制變因。',
              'seed2的16情境均值差−0.01171875依Claude訊息200視為持平，屬事後決策例外，並非統計等效證明；其他否決條件仍有效。',
              '官方補充1000–1400已用於候選決策，不能再稱未見測試集；500–900不使用。逐檔來源SHA見JSON。']
    path = BASE/'p3_dagger_seed_review.json'
    path.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
