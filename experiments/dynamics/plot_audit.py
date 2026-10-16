"""Plot saved normal D/Z summaries without rereading datasets."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('bundle',type=Path)
    args=parser.parse_args()
    p=args.bundle
    d=pd.read_csv(p/'results/dynamics/pilot-audit-2021/raw_tracking.csv').query('valve=="PCV02"')
    fig,ax=plt.subplots(figsize=(9,3.7))
    x=range(len(d))
    ax.errorbar(x,d.position_mean,yerr=d.position_sd,fmt='o',capsize=4,
                label='Observed position: mean +/- SD',color='#22836E')
    ax.plot(x,d.command_mean,'s--',label='Command mean',color='#5470A5')
    ax.set_xticks(list(x),d.period,rotation=20)
    ax.set_ylabel('Valve position (%)')
    ax.set_title('The same command can accompany different normal tracking offsets')
    ax.legend(frameon=False,loc='lower left')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(p/f'summary/pcv02_normal_offsets.{ext}',dpi=180,bbox_inches='tight')


if __name__=='__main__':main()
