"""Prespecified paired visibility contrasts; no post-test threshold or score choice."""
import argparse
from pathlib import Path
import numpy as np
from support import CONFIG, read_table, write, table
import json


def analyze(run, audit_path):
    rows=read_table(run/'metrics.csv');training=read_table(run/'training.csv');g=CONFIG['assessment'];n=CONFIG['neural']
    index={(int(r['replicate']),r['condition'],r['method'],r['form'],r['family']):r for r in rows}
    expected={(rep,c,a) for rep in n['replicates'] for c in n['conditions'] for a in n['arms']}
    observed={(int(r['replicate']),r['condition'],r['arm']) for r in training}
    adequacy=json.loads((run/'training_adequacy.json').read_text())
    audit=json.loads(audit_path.read_text())
    invariant=[r for r in read_table(run/'target_invariance.csv') if r['arm']=='hidden_fixed']
    invariant_ok=len(invariant)==36 and all(float(r['max_prediction_difference'])==0 for r in invariant)
    audit_ok=audit['status']=='REPLAY_VERIFIED' and Path(audit['run']).resolve()==run.resolve()
    adequate=len(training)==18 and observed==expected and not adequacy['deferred'] and all(r['stop_reason']=='dual_validation_plateau' for r in training)
    primary=lambda r: (r['method'] in n['arms'] and r['form']=='joint') or (r['method'] not in n['arms'] and r['form']=='score')
    normal_benign=[r for r in rows if r['anomalous']=='False' and primary(r)]
    fpr_ok=bool(normal_benign) and max(float(r['alarm_fraction']) for r in normal_benign)<=g['fpr_max']
    controls=[r for r in rows if r['family']=='relation_flip' and r['form']=='score']
    task_ok=len(controls)==36 and all((g['power_ap_min']<=float(r['ap'])<=g['power_ap_max']) if r['method']=='channel_power' else (float(r['ap'])>=g['task_band_ap_min'] if r['method'] in ['band_ridge','known_relation'] else True) for r in controls)
    hidden_benign=[r for r in normal_benign if r['method']=='hidden_fixed' and r['family']!='clean']
    benign_ok=bool(hidden_benign) and max(float(r['newly_alarming_fraction']) for r in hidden_benign)<=g['benign_new_alarm_max']
    contrasts=[];seed_gates=[]
    for rep in n['replicates']:
        complete=all((rep,c,a,'joint','relation_flip') in index for c in n['conditions'] for a in n['arms'])
        if not complete:continue
        for condition in n['conditions']:
            v=index[rep,condition,'visible_fixed','joint','relation_flip'];h=index[rep,condition,'hidden_fixed','joint','relation_flip']
            vp=index[rep,condition,'visible_fixed','pair_joint','relation_flip'];hp=index[rep,condition,'hidden_fixed','pair_joint','relation_flip']
            apv,aph=float(v['ap']),float(h['ap'])
            contrasts.append(dict(replicate=rep,condition=condition,visible_ap=apv,hidden_ap=aph,hidden_minus_visible_ap=aph-apv,
                relative_ap_change_percent=100*(aph-apv)/apv,visible_recall=float(v['alarm_fraction']),hidden_recall=float(h['alarm_fraction']),
                visible_pair_ap=float(vp['ap']),hidden_pair_ap=float(hp['ap']),hidden_minus_visible_pair_ap=float(hp['ap'])-float(vp['ap'])))
        mixed=next(r for r in contrasts if r['replicate']==rep and r['condition']=='mixed')
        positive=next(r for r in contrasts if r['replicate']==rep and r['condition']=='positive')
        seed_gates.append(dict(replicate=rep,
            historical_pattern_bridge=positive['visible_ap']>=g['high_ap'] and g['chance_ap_min']<=mixed['visible_ap']<=g['chance_ap_max'],
            mixed_ranking_rescue=mixed['hidden_ap']>=g['high_ap'] and mixed['hidden_minus_visible_ap']>=g['paired_gain_min'],
            mixed_recall_rescue=mixed['hidden_recall']>=g['mixed_recall_min'],
            positive_preserved=positive['hidden_ap']>=positive['visible_ap']-g['positive_ap_loss_max']))
    summaries=[]
    for condition in n['conditions']:
        sub=[r for r in contrasts if r['condition']==condition]
        if not sub:continue
        row={'condition':condition,'paired_replicates':len(sub)}
        for metric in ['visible_ap','hidden_ap','hidden_minus_visible_ap','relative_ap_change_percent','visible_recall','hidden_recall','visible_pair_ap','hidden_pair_ap','hidden_minus_visible_pair_ap']:
            vals=[r[metric] for r in sub];row[metric+'_mean']=float(np.mean(vals));row[metric+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        summaries.append(row)
    table(run/'visibility_contrasts.csv',contrasts);table(run/'visibility_summary.csv',summaries);table(run/'seed_gates.csv',seed_gates)
    gates={key:len(seed_gates)==3 and all(r[key] for r in seed_gates) for key in ['historical_pattern_bridge','mixed_ranking_rescue','mixed_recall_rescue','positive_preserved']}
    result=dict(audit_pass=audit_ok,target_exclusion_pass=invariant_ok,task_controls_pass=task_ok,complete_dual_plateau=adequate,all_primary_normal_benign_fpr_pass=fpr_ok,hidden_benign_new_alarm_pass=benign_ok,
        **gates,matched_contract_rescue=audit_ok and invariant_ok and adequate and task_ok and fpr_ok and benign_ok and all(gates[k] for k in ['mixed_ranking_rescue','mixed_recall_rescue','positive_preserved']),
        interpretation='Only the matched fixed-normalization contract estimates the visibility intervention. Historical bridge is separate. Neither success nor failure uniquely identifies a shortcut mechanism. Pair-only score remains secondary.',
        next_action='Report every condition and stop this bounded round; no automatic architecture, normalization or threshold search.')
    write(run/'assessment.json',result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);args=p.parse_args();analyze(args.run,args.audit)
