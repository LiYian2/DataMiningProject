"""All paired outcomes under predeclared thresholds; no rescue or winner selection."""
import argparse
from pathlib import Path
import numpy as np
from support import CONFIG, read_table, write, table


def analyze(run):
    rows=read_table(run/'metrics.csv');training=read_table(run/'training.csv');gate=CONFIG['assessment']
    index={(int(r['replicate']),r['condition'],r['method']):r for r in rows if r['family']=='relation_flip' and r['form']=='joint'}
    fitindex={(int(r['replicate']),r['condition'],r['arm']):r for r in training}
    def eligible(rep,condition,arm):
        fit=fitindex.get((rep,condition,arm))
        benign=[r for r in rows if int(r['replicate'])==rep and r['condition']==condition and r['method']==arm and r['form']=='joint' and r['anomalous']=='False']
        return bool(fit and fit['stop_reason']=='validation_plateau' and benign and max(float(r['alarm_fraction']) for r in benign)<=gate['fpr_max'])
    patterns=[];contrasts=[]
    for rep in CONFIG['neural']['replicates']:
        for arm in CONFIG['neural']['arms']:
            if not all((rep,c,arm) in index for c in CONFIG['neural']['conditions']):continue
            positive,negative,mixed=[float(index[rep,c,arm]['ap']) for c in ['positive','negative','mixed']]
            adequate=all(eligible(rep,c,arm) for c in CONFIG['neural']['conditions'])
            low=lambda x:gate['chance_ap_min']<=x<=gate['chance_ap_max']
            if not adequate:pattern='unresolved_training_or_fpr'
            elif positive>=gate['high_ap'] and negative>=gate['high_ap'] and low(mixed):pattern='frequency_sign_switch_difficulty'
            elif positive>=gate['high_ap'] and low(negative) and low(mixed):pattern='negative_relation_difficulty'
            elif min(positive,negative,mixed)>=gate['high_ap']:pattern='all_three_detectable_by_ap'
            else:pattern='mixed_or_other_outcome'
            patterns.append(dict(replicate=rep,size=arm,positive_ap=positive,negative_ap=negative,mixed_ap=mixed,
                negative_minus_positive=negative-positive,mixed_minus_negative=mixed-negative,
                training_and_fpr_eligible=adequate,pattern=pattern))
        for condition in CONFIG['neural']['conditions']:
            if not all((rep,condition,arm) in index for arm in CONFIG['neural']['arms']):continue
            small=float(index[rep,condition,'small']['ap']);large=float(index[rep,condition,'large']['ap'])
            contrasts.append(dict(replicate=rep,condition=condition,small_ap=small,large_ap=large,large_minus_small=large-small,
                training_and_fpr_eligible=eligible(rep,condition,'small') and eligible(rep,condition,'large')))
    summaries={}
    for condition in CONFIG['neural']['conditions']:
        matched=[r for r in contrasts if r['condition']==condition];values=[r['large_minus_small'] for r in matched]
        summaries[condition]=dict(paired_replicates=len(values),mean=float(np.mean(values)) if values else None,
            sample_sd=float(np.std(values,ddof=1)) if len(values)>1 else None,
            consistent_capacity_gain=len(values)==3 and all(r['training_and_fpr_eligible'] and r['large_minus_small']>=gate['capacity_gain_min'] for r in matched))
    table(run/'patterns.csv',patterns);table(run/'capacity_contrasts.csv',contrasts)
    result=dict(expected_fits=18,completed_fits=len(training),non_plateau_fits=[r for r in training if r['stop_reason']!='validation_plateau'],
        pattern_counts={arm:{key:sum(r['size']==arm and r['pattern']==key for r in patterns) for key in sorted({r['pattern'] for r in patterns})} for arm in CONFIG['neural']['arms']},
        capacity_contrasts=summaries,closeout='Stop A after reporting every frozen cell, including mixed/capped outcomes. No automatic next method experiment.')
    write(run/'assessment.json',result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);analyze(p.parse_args().run)
