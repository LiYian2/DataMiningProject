"""Report all predeclared paired contrasts and adequacy flags, without tuning."""
import argparse
from pathlib import Path
from support import CONFIG, read_table, write, table
import numpy as np


def analyze(run):
    rows=read_table(run/'metrics.csv'); training=read_table(run/'training.csv')
    primary={(int(r['replicate']),r['condition'],r['method']):float(r['ap']) for r in rows
             if r['family']=='relation_flip' and r['form']=='joint'}
    contrasts=[]
    for rep in CONFIG['neural']['replicates']:
        a=primary[rep,'stationary','oracle_mask'];b=primary[rep,'opposing','oracle_mask']
        c=primary[rep,'stationary','independent'];d=primary[rep,'opposing','independent']
        contrasts.append(dict(replicate=rep,same_oracle_ap=a,opposing_oracle_ap=b,
            same_oracle_minus_independent=a-c,opposing_oracle_minus_independent=b-d,
            interaction=(a-c)-(b-d),pattern_pass=a>=.9 and .4<=b<=.6 and a-c>=.3))
    benign=[r for r in rows if r['form']=='joint' and r['anomalous']=='False']
    inadequate=[r for r in training if r['stop_reason']!='validation_plateau']
    fpr_fail=[{k:r[k] for k in ['replicate','condition','method','family','alarm_fraction']} for r in benign if float(r['alarm_fraction'])>.08]
    result=dict(paired_replicates=len(contrasts),pattern_all_pass=all(r['pattern_pass'] for r in contrasts),
        completed_fits=len(training),expected_fits=18,non_plateau_fits=inadequate,
        joint_normal_benign_fpr_max=max(float(r['alarm_fraction']) for r in benign),
        joint_normal_benign_fpr_over_8pct=fpr_fail,
        paired_contrast_summary={key:dict(mean=float(np.mean([r[key] for r in contrasts])),sample_sd=float(np.std([r[key] for r in contrasts],ddof=1)))
            for key in ['same_oracle_ap','opposing_oracle_ap','same_oracle_minus_independent','opposing_oracle_minus_independent','interaction']},
        interpretation='Three fresh paired draws/fits, same generator and GPU; no significance or universal CATCH claim.')
    table(run/'paired_contrasts.csv',contrasts);write(run/'confirmation_assessment.json',result)
    print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    analyze(parser.parse_args().run)
