"""Saved-table comparison to frozen simple baselines and identical-rule fusion."""
import argparse
from pathlib import Path
import pandas as pd


def main():
    parser=argparse.ArgumentParser();parser.add_argument('bundle',type=Path);args=parser.parse_args()
    base=args.bundle/'results/dynamics';out=args.bundle/'summary'
    folder=base/'baseline-controls-2021'
    shifts=pd.read_csv(folder/'target_shift_cases.csv')
    metrics=['coverage','new_alarm_coverage','interior_new_coverage','hit','target_hit1','joint_hit1']
    shifts.groupby(['model','duration'])[metrics].mean().reset_index().to_csv(out/'baseline_duration_summary.csv',index=False)
    semantic=pd.read_csv(folder/'valve_semantic_cases.csv')
    semantic.groupby(['model','kind'])[metrics].mean().reset_index().to_csv(out/'baseline_semantic_summary.csv',index=False)
    normal=pd.read_csv(folder/'normal_scores.csv')
    rows=[]
    def add(name,n,s):
        rows.append(dict(method=name,normal_fpr=float(n.normal_fpr.iloc[0]),
            coverage8=float(s[s.duration==8].new_alarm_coverage.mean()),
            coverage128=float(s[s.duration==128].new_alarm_coverage.mean()),
            coverage512=float(s[s.duration==512].new_alarm_coverage.mean()),
            joint_hit1_128=float(s[s.duration==128].joint_hit1.mean())))
    for model in ('pca-time','if'):
        add(model,normal[(normal.model==model)&(normal.period=='train3')],shifts[shifts.model==model])
    pilot=base/'self-cross-v2-2021'
    normal=pd.read_csv(pilot/'normal_scores.csv');shifts=pd.read_csv(pilot/'target_shift_cases.csv')
    add('self',normal[(normal.model=='dense')&(normal.scoring=='self')&(normal.period=='train3')],
        shifts[(shifts.model=='dense')&(shifts.scoring=='self')])
    for model in ('dense','sparse','physical','shuffled'):
        add(model+'-dual',normal[(normal.model==model)&(normal.scoring=='dual')&(normal.period=='train3')],
            shifts[(shifts.model==model)&(shifts.scoring=='dual')])
    simple=base/'simple-dual-2021'
    if (simple/'status.json').exists():
        normal=pd.read_csv(simple/'normal_scores.csv');shifts=pd.read_csv(simple/'target_shift_cases.csv')
        add('self-pca-dual',normal[(normal.period=='train3')&(normal.scoring=='dual')],shifts[shifts.scoring=='dual'])
        shifts.groupby(['scoring','duration'])[metrics].mean().reset_index().to_csv(out/'simple_dual_duration_summary.csv',index=False)
        pd.read_csv(simple/'valve_semantic_cases.csv').groupby(['scoring','kind'])[metrics].mean().reset_index().to_csv(out/'simple_dual_semantic_summary.csv',index=False)
    table=pd.DataFrame(rows);table.to_csv(out/'neural_vs_simple.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':main()
