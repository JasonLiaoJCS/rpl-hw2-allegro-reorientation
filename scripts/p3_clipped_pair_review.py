"""Enforce the predeclared two-seed method gate, never an automatic model upgrade."""
import json
import hashlib
from scripts.p3_candidate_table import BASE, gate_checks


def pair_checks(rows, reference, threshold):
    if len(rows)!=2:
        raise ValueError('The preregistered comparison requires exactly two seeds')
    complete=all(r['official']['state']=='complete' for r in rows)
    mean=sum(r['official']['mean_goals'] for r in rows)/2 if complete else None
    checks={'both_development_complete':complete,
            'paired_mean_above_raw_mean_plus_sd':mean is not None and mean>threshold}
    for i,row in enumerate(rows,1):
        checks[f'seed{i}_passes_full_individual_gate']=all(gate_checks(row,reference).values())
    return checks,mean


def main():
    protocol_path=BASE/'p3_clipped_pair_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    table_path=BASE/'p3_candidates_latest.json'
    table_raw=table_path.read_bytes(); table_document=json.loads(table_raw); table=table_document['candidates']
    rows=[table[r] for r in protocol['roles']]
    checks,mean=pair_checks(rows,table['rma_v2'],protocol['pair_mean_threshold'])
    complete=all(r['official']['state']=='complete' and r['public_complete'] and r['stress_count']==16
        and r['validation_1000_1400']['state']=='complete' and not r['errors'] for r in rows)
    stop_path=BASE/'p3_clipped_pair_stop_206.json'
    stop=json.loads(stop_path.read_text()) if stop_path.exists() else None
    if stop and stop['protocol_sha256']!=hashlib.sha256(protocol_path.read_bytes()).hexdigest():
        raise ValueError('Stop decision belongs to a different preregistered protocol')
    result={'peer_message':204,'protocol':str(protocol_path),'checks':checks,
        'protocol_sha256':hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        'source_table_sha256':hashlib.sha256(table_raw).hexdigest(),
        'source_table_generated_utc':table_document['generated_utc'],
        'paired_development_mean':mean,'threshold':protocol['pair_mean_threshold'],
        'passes_numeric_pair_gate':all(checks.values()),'preview_only':True,
        'data_state':'complete' if complete else 'PARTIAL',
        'experiment_status':stop['experiment_status'] if stop else 'active_or_completed',
        'method_decision':('consider_promotion_after_video_and_provenance' if all(checks.values()) else 'stop_P3_DAgger_direction') if complete else 'await_remaining_results',
        'individual_summaries':{role:{k:table[role][k] for k in ('official','public','stress_count','stress_mean','validation_1000_1400')} for role in protocol['roles']},
        'individual_checks':{role:gate_checks(table[role],table['rma_v2']) for role in protocol['roles']},
        'limits':'Operational two-seed decision rule, not a significance test. No manifest change. Training provenance, videos and clean official grading remain required.'}
    if stop:
        result['method_decision']='stop_P3_DAgger_direction_after_206'
        result['stop_record']=str(stop_path)
        result['limits']+=' Remaining S2 evaluation was cancelled for futility; the paired threshold is not evaluable and data remains PARTIAL.'
    output=BASE/'p3_clipped_pair_review.json'
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    text=['# P3 clipped DAgger 雙seed決策','',
        f"事前門檻：兩組主要平均再平均須 > {protocol['pair_mean_threshold']:.9f}，且每組各自通過完整門檻。",
        f"目前雙組平均：{mean if mean is not None else 'PARTIAL'}。",
        f"資料狀態：{result['data_state']}。",
        f"數值決策：{'通過，仍須來源/影片/乾淨grade審查' if result['passes_numeric_pair_gate'] else ('未通過；依204結束此P3 DAgger方向' if complete else '未完成，繼續固定預算驗證')}。",'',
        *[f'- {name}: {value}' for name,value in checks.items()],
        '', '| 訓練seed | 主要平均／最低 | 掉落率 | 補充平均／最低 | public／stress完成數 |',
        '|---|---|---|---|---|']
    fmt=lambda s:f"{s['mean_goals']:.6f} / {s['minimum_base_seed_mean']:.6f}" if s['state']=='complete' else 'PARTIAL'
    for role,row in zip(protocol['roles'],rows):
        drop=f"{row['official']['drop_rate']:.2%}" if row['official']['state']=='complete' else 'PARTIAL'
        text.append(f"| {role} | {fmt(row['official'])} | {drop} | {fmt(row['validation_1000_1400'])} | {len(row['public'] or {})}/8；{row['stress_count']}/16 |")
    if stop:
        text[5]='決策：依Claude206在第一組完整失敗後停止此方向；第二組只完成評估seed0/100，其他驗證取消，不當作已完成的雙seed比較。'
    text += ['', '只換seed造成的單次高分不當作方法進步；三組raw的SD是這次的實務餘裕，不是統計顯著性界線。不得把held-out資料加入訓練。']
    output.with_suffix('.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('\n'.join(text))


if __name__=='__main__':
    main()
