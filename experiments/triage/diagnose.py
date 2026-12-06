"""Explain frozen normal drift and assemble descriptive figures from saved outputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('MPLCONFIGDIR','/tmp/catch-triage-mpl')
import pickle
import signal
import time
import traceback
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from triage_core import *


def main():
    out=ROOT/'results/triage/diagnosis-v1';out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter()
    write(out/'status.json',dict(status='RUNNING',job_id=os.environ.get('SLURM_JOB_ID')))
    def stop(*args):raise TimeoutError('Fixed240s diagnosis budget.')
    signal.signal(signal.SIGALRM,stop);signal.alarm(240)
    try:
        inputs={}
        for base in (CPU,GPU):
            manifest=read(ROOT/base/'manifest.json')
            assert manifest['status']=='COMPLETED' and read(ROOT/base/'status.json')['status']=='COMPLETED'
            for name,digest in manifest['output_sha256'].items():
                assert sha(ROOT/base/name)==digest,name
                inputs[f'{base}/{name}']=digest
        extra=[f'{LOO}/model.npz',f'{LOO}/thresholds.json',f'{REF}/thresholds.json',
               f'{DATA}/scaler.pkl',f'{DATA}/columns.json',f'{PILOT}/geometry.npz',
               'results/context/attack-eligibility/event_eligibility.csv']
        inputs.update({n:sha(ROOT/n) for n in extra})
        write(out/'input_source_freeze.json',dict(input_sha256=inputs,
            source_sha256={f'experiments/triage/{n}':sha(Path(__file__).parent/n)
                           for n in ('diagnose.py','diagnose.sbatch','DIAGNOSIS.md','OBSERVATION_TIMING.md','triage_core.py')}))
        with (ROOT/DATA/'scaler.pkl').open('rb') as f:scaler=pickle.load(f)
        names=read(ROOT/DATA/'columns.json')['targets']
        e=np.load(ROOT/CPU/'train4_loo_residuals.npy')
        x=np.load(ROOT/CPU/'train4_inputs.npy')[:,:29].astype(np.float64)
        with np.load(ROOT/LOO/'model.npz') as z:model=dict(z)
        with np.load(ROOT/PILOT/'geometry.npz') as z:geo=dict(z)
        scores={'loo':np.load(ROOT/CPU/'train4_loo_scores.npy'),
                'catch-2021':np.load(ROOT/GPU/'train4_scores.npy')}
        thresholds={'loo':read(ROOT/LOO/'thresholds.json')['time'],
                    'catch-2021':read(ROOT/REF/'thresholds.json')['time']}
        a=np.vstack([np.eye(15),np.zeros((14,15))])-model['coefficient']
        mean_error=e.mean(0);predicted=x.mean(0)@a-model['intercept']
        assert np.allclose(mean_error,predicted,rtol=1e-10,atol=1e-12)
        assert np.allclose(error2(e).mean(0),mean_error**2+e.var(0),rtol=1e-10,atol=1e-12)
        alarm=scores['loo']>thresholds['loo'];energy=error2(e)
        alarm_energy=energy[alarm].sum(0); rows=[]
        for j,name in enumerate(names):
            mse=float(energy[:,j].mean())
            rows.append(dict(target=name,mean_error_fit_sd=float(mean_error[j]),
                mean_error_original_units=float(mean_error[j]*scaler.scale_[j]),
                observed_mean_original_units=float(x[:,j].mean()*scaler.scale_[j]+scaler.mean_[j]),
                fit_mean_original_units=float(scaler.mean_[j]),fit_scale_original_units=float(scaler.scale_[j]),
                mse=mse,bias2_fraction=float(mean_error[j]**2/mse),
                alarm_energy_share=float(alarm_energy[j]/alarm_energy.sum()),
                expected_fit_error_rms=float(np.sqrt(geo['fit_rms2'][j]))))
        pd.DataFrame(rows).to_csv(out/'all_target_drift.csv',index=False)
        split=np.linspace(0,len(e),9,dtype=int); blocks=[]
        for i,(start,end) in enumerate(zip(split[:-1],split[1:])):
            for method,score in scores.items():
                blocks.append(dict(block=i,start=int(start),end=int(end),model=method,
                                   **burden(score[start:end]>thresholds[method])))
        pd.DataFrame(blocks).to_csv(out/'normal_eight_blocks.csv',index=False)
        events=pd.read_csv(ROOT/CPU/'real_events.csv')
        eligible=pd.read_csv(ROOT/'results/context/attack-eligibility/event_eligibility.csv')
        boundaries=eligible.set_index(['record','attack_id'])
        available=[]
        for row in events.itertuples(index=False):
            event=boundaries.loc[(row.record,row.attack_id)]
            first=int(row.first_alarm_index) if row.detected else None
            available_at=((first//WIDTH+1)*WIDTH-1 if row.model.startswith('catch') else first) if first is not None else None
            available.append(dict(model=row.model,arm=row.arm,record=row.record,attack_id=row.attack_id,
                detected=row.detected,first_alarm_available_index=available_at,
                earliest_delay_seconds=available_at-int(event.start_index) if available_at is not None else None,
                available_before_event_end=available_at<int(event.end_exclusive) if available_at is not None else False,
                eligible=row.eligible,joint_first1=row.joint_first1,
                joint_first1_before_event_end=bool(row.eligible and row.detected and row.joint_first1 and available_at<int(event.end_exclusive))))
        availability=pd.DataFrame(available);availability.to_csv(out/'score_availability.csv',index=False)
        availability.groupby(['model','arm']).agg(events=('attack_id','size'),detected=('detected','sum'),
            available_before_event_end=('available_before_event_end','sum')).reset_index().to_csv(out/'availability_summary.csv',index=False)
        summary=pd.read_csv(ROOT/CPU/'real_localization_summary.csv')
        detect=pd.read_csv(ROOT/CPU/'real_detection_overlap.csv')
        selected=[('catch-2021','raw'),('catch-2021','calibration_rms'),('loo','raw'),('loo','fit_rms')]
        labels=['CATCH\nraw','CATCH\ncalibration RMS','LOO\nraw','LOO\nfit RMS']
        lookup=summary.set_index(['model','arm'])
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
        fig,axes=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
        p=np.arange(4);width=.35
        first=[lookup.loc[key].joint_first1*13 for key in selected]
        oracle=[lookup.loc[key].oracle_joint1*13 for key in selected]
        axes[0].bar(p-width/2,first,width,label='First-alarm trailing64',color='#186e77')
        axes[0].bar(p+width/2,oracle,width,label='Known full event',color='#d4a25f')
        axes[0].set(xticks=p,xticklabels=labels,ylim=(0,13),ylabel='Joint correct Top1 / all13 events',title='Real attacks: partial direct-target labels')
        axes[0].legend(fontsize=8)
        normals=[read(ROOT/GPU/'normal_burden.json'),read(ROOT/CPU/'train4_loo_normal.json')]
        axes[1].bar(['CATCH','LOO'],[r['normal_fpr']*100 for r in normals],color=['#186e77','#b64d46'])
        axes[1].set(ylabel='Normal points alarmed (%)',title='Untouched train4:54.61 hours')
        for i,r in enumerate(normals):axes[1].text(i,r['normal_fpr']*100+.5,f"{r['normal_fpr']*100:.2f}%",ha='center')
        modes=['CATCH','LOO'];p=np.arange(2)
        axes[2].bar(p-width/2,[r['alarm_episodes_per_hour'] for r in normals],width,label='Contiguous episodes',color='#186e77')
        axes[2].bar(p+width/2,[r['merged_episodes_per_hour'] for r in normals],width,label='Merge gaps <=60s',color='#d4a25f')
        axes[2].set(xticks=p,xticklabels=modes,ylabel='Normal alarm episodes/hour',title='Alarm frequency and alarm duration differ')
        axes[2].legend(fontsize=8)
        fig.suptitle('Detection, attribution and usable alarms require separate evidence')
        for suffix in ('png','pdf'):fig.savefig(out/f'triage-and-reliability.{suffix}',dpi=180)
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        frame=pd.DataFrame(blocks)
        for method,color in [('catch-2021','#186e77'),('loo','#b64d46')]:
            subset=frame[frame.model==method]
            axes[0].plot((subset.start+subset.end)/7200,subset.normal_fpr*100,'o-',label=method,color=color)
        axes[0].set(xlabel='Hours from train4 start',ylabel='Normal points alarmed (%)',title='Eight fixed consecutive blocks');axes[0].legend()
        drift=pd.DataFrame(rows).sort_values('alarm_energy_share',ascending=False).head(6)
        axes[1].barh(drift.target.iloc[::-1],drift.alarm_energy_share.iloc[::-1]*100,color='#b64d46')
        axes[1].set(xlabel='Share of LOO error energy at false-alarm points (%)',title='Largest contributions; all15 retained in CSV')
        for suffix in ('png','pdf'):fig.savefig(out/f'normal-drift.{suffix}',dpi=180)
        plt.close(fig)
        write(out/'checks.json',dict(complete_input_manifests_verified=True,
            mean_error_identity_max_difference=float(np.max(np.abs(mean_error-predicted))),
            bias_variance_decomposition_pass=True,no_detector_changes=True,no_new_model_inference=True))
        for name,digest in inputs.items():assert sha(ROOT/name)==digest,name
        products={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'}
        write(out/'manifest.json',dict(status='COMPLETED',output_sha256=products,seconds=time.perf_counter()-began,gpu_used=False))
        write(out/'status.json',dict(status='COMPLETED',job_id=os.environ.get('SLURM_JOB_ID')))
    except Exception:
        write(out/'status.json',dict(status='FAILED',traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
