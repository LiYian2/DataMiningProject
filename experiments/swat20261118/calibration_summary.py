"""Read only authenticated six-fit products; render tables and assemble after independent audit."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from . import calibration_common as c
from . import calibration_run as r

SUMMARY_SCOPE = "swat_independent_normal_calibration_summary"
POINT_METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1", "affiliation_f1",
    "normal_labeled_test_fpr", "calibration_fpr", "predicted_positive_points", "true_positive_points", "false_positive_points")
EVENT_METRICS = ("label_runs", "detected_label_runs", "fully_scored_label_runs", "unscored_label_runs", "scored_positive_points")


def source_identity():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.ROOT, text=True).strip()
    path = Path(__file__).resolve(); name = str(path.relative_to(c.ROOT))
    original = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=c.ROOT)
    c.require(hashlib.sha256(original).hexdigest() == c.sha(path), "Commit summary consumer before execution")
    return dict(commit=commit, sha256={name:c.sha(path)})


def write_csv(path, rows):
    c.require(bool(rows), f"Refuse empty table: {path}")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summaries(rows, keys, metrics):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
    result = []
    for key, members in sorted(grouped.items()):
        c.require(len(members) == 3 and {int(x['seed']) for x in members} == set(c.SEEDS), "Each descriptive group needs all three seeds")
        for metric in metrics:
            values = [float(x[metric]) for x in members if x[metric] is not None]
            c.require(all(math.isfinite(v) for v in values), "Unexpected nonfinite summary input")
            result.append(dict(zip(keys,key)) | dict(metric=metric, seeds=3, mean=float(np.mean(values)) if values else None,
                sample_sd=float(np.std(values,ddof=1)) if len(values)>1 else None,
                available=len(values), unavailable=3-len(values)))
    return result



def submission_for(job):
    identity=job['identity']
    path=c.ROOT/'results/redesign20261118/submissions'/f"{identity['name']}.json"
    value=c.read(path)
    c.require(value['command']==identity['command'] and str(value['gpu'])==str(identity['gpu']),
        'Submission differs from the actual wrapper command/card identity')
    return c.descriptor(path)


def collect(frozen):
    package = Path(frozen['package']); models = c.metadata(package/'model_freeze.json', frozen, 'models')
    tests = c.metadata(package/'test_freeze.json', frozen, 'tests')
    c.require(tests.get('allow_test') is True, 'Missing complete threshold gate')
    inputs = [c.descriptor(package/'freeze.json'), c.descriptor(package/'commands.json'),
        c.descriptor(package/'model_freeze.json'), c.descriptor(package/'test_freeze.json'),
        c.verify_job(frozen['job']), c.verify_job(models['job']), c.verify_job(tests['job']), frozen['main_receipt'],
        submission_for(frozen['job']),submission_for(models['job']),submission_for(tests['job']),
        *models['members'],*tests['members']]
    staged = []
    # Authenticate every candidate before reading any metric values.
    for cell in frozen['cells']:
        fit_folder, fit_receipt, fit_info = r.completed_fit(frozen,cell)
        cal_folder, eval_folder = package/'calibration'/cell['id'], package/'evaluation'/cell['id']
        cal_receipt = c.verify_receipt(cal_folder/'receipt.json', frozen,'calibrate',cell)
        eval_receipt = c.verify_receipt(eval_folder/'receipt.json', frozen,'evaluate',cell)
        for folder,receipt in ((fit_folder,fit_receipt),(cal_folder,cal_receipt),(eval_folder,eval_receipt)):
            inputs += r.native_members(folder,receipt)+[submission_for(receipt['job'])]
        staged.append((cell,fit_folder,fit_info,cal_folder,eval_folder))
    point=[]; events=[]; calibration=[]; history=[]; fits=[]; event_counts=[]
    for cell,fit_folder,info,cal_folder,eval_folder in staged:
        evaluated=c.read(eval_folder/'metrics.json'); normal=c.read(cal_folder/'calibration.json')
        c.require(evaluated['cell']==cell and normal['cell']==cell,'Result identity mismatch')
        c.require(evaluated['checkpoint']==normal['checkpoint'],'Test/calibration checkpoint mismatch')
        c.require(len(evaluated['rows'])==4,'Expected two supports by two thresholds')
        c.require({(x['support'],x['quantile']) for x in evaluated['rows']} ==
            {(support,q) for support in ('native_full_windows','common_prefix') for q in c.SPEC['quantiles']}, 'Point table cells differ')
        point += evaluated['rows']; event_rows=c.read(eval_folder/'label_runs.json')
        c.require(len(event_rows)==70 and {x['label_run_id'] for x in event_rows}=={f'run-{i:03d}' for i in range(1,36)}, 'All35 label-runs must remain visible')
        events += event_rows
        for q in c.SPEC['quantiles']:
            chosen=[x for x in event_rows if x['quantile']==q]
            c.require(len(chosen)==35 and all(x['id']==cell['id'] for x in chosen), 'Label-run identity/population changed')
            event_counts.append(dict(**cell,quantile=q,primary=q==.99,label_runs=35,
                detected_label_runs=sum(x['detected'] for x in chosen),
                fully_scored_label_runs=sum(x['scored_points']==x['duration_points'] for x in chosen),
                unscored_label_runs=sum(x['scored_points']==0 for x in chosen),
                scored_positive_points=sum(x['scored_points'] for x in chosen)))
        for op in normal['thresholds']:
            calibration.append(dict(**cell,**op,scored_points=normal['support']['scored_points'],
                unscored_tail_points=normal['support']['unscored_tail_points'],score_lambda=normal['score_lambda']))
        for row in c.read(fit_folder/'history.json'):
            history.append(dict(**cell,**row))
        fits.append(dict(**cell,mode=info['mode'],length=info['config']['seq_len'],batch_size=info['config']['batch_size'],
            maximum_epochs=info['config']['num_epochs'],actual_epochs=info['epochs'],updates=info['updates'],best_epoch=info['best_epoch'],
            best_validation_mse=info['best_validation_mse'],parameter_count=info['parameter_count'],
            best_checkpoint_sha256=info['checkpoint_sha256']['best'],terminal_checkpoint_sha256=info['checkpoint_sha256']['terminal'],
            scaler_sha256=info['scaler_sha256'],test_scored_points=evaluated['support']['scored_points'],
            test_unscored_tail_points=evaluated['support']['unscored_tail_points']))
    c.require(len(point)==24 and len(events)==420 and len(calibration)==12 and len(fits)==6,'Incomplete summary inputs')
    return dict(point_metrics=point,point_summary=summaries(point,('profile','support','quantile','primary'),POINT_METRICS),
        label_runs=events,label_run_counts=event_counts,
        label_run_summary=summaries(event_counts,('profile','quantile','primary'),EVENT_METRICS),
        calibration=calibration,training=history,fit_identities=fits),r.unique_descriptors(inputs)


def figures(tables,out,fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={2021:'#3b6d9e',3021:'#bd6938',4021:'#50815c'}
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for row,profile in enumerate(('score','label')):
        panel=[x for x in tables['point_metrics'] if x['profile']==profile]
        for column,settings in enumerate((
            [('AP\nnative','average_precision','native_full_windows',.99),('AP\ncommon','average_precision','common_prefix',.99),
             ('ROC AUC\nnative','roc_auc','native_full_windows',.99),('ROC AUC\ncommon','roc_auc','common_prefix',.99)],
            [('F1\nq99','f1','native_full_windows',.99),('F1\nq97','f1','native_full_windows',.97),
             ('Affiliation\nq99','affiliation_f1','native_full_windows',.99),('Affiliation\nq97','affiliation_f1','native_full_windows',.97),
             ('Normal FPR\nq99','normal_labeled_test_fpr','native_full_windows',.99),('Normal FPR\nq97','normal_labeled_test_fpr','native_full_windows',.97)])):
            ax=axes[row,column]; lower,upper=-.04,1.04
            for x,(_,metric,support,q) in enumerate(settings):
                found=sorted((v for v in panel if v['support']==support and v['quantile']==q),key=lambda v:v['seed'])
                values=[]
                for n,v in enumerate(found):
                    if v[metric] is None:continue
                    values.append(v[metric]);ax.scatter(x+(n-1)*.09,v[metric],color=colors[v['seed']],s=27,zorder=3,
                        label=str(v['seed']) if row==0 and column==0 and x==0 else None)
                if values:
                    spread=float(np.std(values,ddof=1)) if len(values)>1 else 0.
                    lower=min(lower,float(np.mean(values))-spread-.02);upper=max(upper,float(np.mean(values))+spread+.02)
                    ax.errorbar(x,np.mean(values),yerr=np.std(values,ddof=1) if len(values)>1 else 0,
                        color='black',fmt='_',capsize=4,lw=1.3,zorder=4)
            ax.set_xticks(range(len(settings)),[s[0] for s in settings]);ax.set_ylim(lower,upper)
            ax.grid(axis='y',alpha=.2);ax.set_title(f'{profile} profile — '+('point discrimination' if column==0 else 'fixed normal operating points'))
            ax.set_ylabel('Fraction / score')
    axes[0,0].legend(title='Training seed',loc='best',fontsize=8)
    fig.suptitle('SWaT: six newly trained fits with independent normal calibration')
    fig.supxlabel('Three raw seeds and mean ± sample SD; no significance claim. Native tails unscored. Normal FPR uses normal-labeled test points.',fontsize=9)
    if fixture:fig.text(.5,.5,'SOFTWARE FIXTURE — NOT RESULTS',ha='center',rotation=22,fontsize=24,color='crimson',alpha=.5)
    for suffix in ('png','pdf'):fig.savefig(out/f'calibration_results.{suffix}',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,profile in zip(axes,('score','label')):
        for seed in c.SEEDS:
            rows=sorted((x for x in tables['training'] if x['profile']==profile and x['seed']==seed),key=lambda x:x['epoch'])
            fit=next(x for x in tables['fit_identities'] if x['profile']==profile and x['seed']==seed)
            ax.plot([x['epoch'] for x in rows],[x['validation_mse'] for x in rows],'-o',ms=4,color=colors[seed],label=str(seed))
            ax.scatter([fit['best_epoch']],[fit['best_validation_mse']],marker='*',s=130,color=colors[seed],edgecolor='black',lw=.4,zorder=4)
        ax.set_title(f'{profile}: normal validation');ax.set_xlabel('Completed epoch');ax.set_ylabel('All-channel TIME MSE')
        ax.margins(y=.18);ax.grid(alpha=.2);ax.set_xticks(range(1,c.config_for(profile)['num_epochs']+1))
    axes[0].legend(title='Training seed',fontsize=8)
    fig.supxlabel('Stars: released best selection (last exact minimum tie). Maximum epochs and patience are published settings; no full-convergence claim.',fontsize=9)
    if fixture:fig.text(.5,.5,'SOFTWARE FIXTURE — NOT RESULTS',ha='center',rotation=22,fontsize=22,color='crimson',alpha=.5)
    for suffix in ('png','pdf'):fig.savefig(out/f'calibration_learning_curves.{suffix}',dpi=170)
    plt.close(fig)


def display(value,sd):
    if value is None:return 'NA'
    return f'{value:.6f} ± {sd:.6f}' if sd is not None else f'{value:.6f} (SD unavailable)'


def report(tables,frozen,out):
    lines=['# SWaT independent normal-calibration adaptation','',
        'All six newly trained score/label identities completed with independent fit, validation and normal-calibration roles. These are separately adapted configurations; the earlier released-profile Table 2 remains unchanged.','',
        '| Profile | Normal threshold | Test AP | Test ROC AUC | Unadjusted point F1 | Affiliation F1 | Normal-labeled test FPR |',
        '|---|---|---|---|---|---|---|']
    for profile in ('score','label'):
        for q in (.99,.97):
            values=[]
            for metric in ('average_precision','roc_auc','f1','affiliation_f1','normal_labeled_test_fpr'):
                row=next(x for x in tables['point_summary'] if x['profile']==profile and x['support']=='native_full_windows' and x['quantile']==q and x['metric']==metric)
                values.append(display(row['mean'],row['sample_sd']))
            lines.append('| '+ ' | '.join([profile,'q99 (primary)' if q==.99 else 'q97 (secondary)',*values])+' |')
    lines += ['', 'Entries are mean ± sample SD over three training seeds on one fixed dataset, not significance tests or independent plants. AP/ROC repeat across thresholds because the underlying score vector is unchanged. All six seed values, both thresholds, both native/common supports and any unavailable values are retained in [point_metrics.csv](point_metrics.csv) and [point_summary.csv](point_summary.csv).', '',
        'The score and label profiles retain their distinct released capacities, L=2048/192, batch=32/64, maximum epochs=3/5, loss weights and single stochastic inference pass. Both use their own newly trained fit-only StandardScaler. Normal roles are fit [0,297000), validation [299047,396000), calibration [398047,495000); two 2047-row gaps are discarded. Calibration contributes 96256/96768 complete-window score points, with 697/185 points unscored.', '',
        'Native test support is 448512 points for score and 449856 for label. The corresponding 1407/63 trailing points remain unscored and are never padded. The separate common-prefix table uses 448512 points. The complete population of 35 positive label-runs comes from all 449919 test labels, including any unsupported tail. [label_runs.csv](label_runs.csv) retains coverage and offline threshold hits; these are not verified attack IDs or online report-timeliness metrics. No point adjustment is applied.', '',
        'Thresholds q99 and q97 are fixed from the same independent normal vector before test inference. Strict comparisons explicitly use float64. The [calibration table](calibration.csv) records the actual normal exceedance count; nominal calibration FPR does not guarantee low test-normal burden. Undefined affiliation remains NA. Integer CSV indices are not original wall-clock timestamps, and no hourly-rate claim is made.', '',
        'The adaptation changes fit amount, scaler, validation support, threshold and tail convention relative to the earlier released run. Differences therefore cannot be attributed solely to threshold leakage. q99 versus q97 within one new model is an operating-point comparison. Small, negative and null findings are retained; no test-driven configuration choice or repeated fitting is performed.', '',
        '[Result figure](calibration_results.png) ([PDF](calibration_results.pdf)) and [normal learning curves](calibration_learning_curves.png) ([PDF](calibration_learning_curves.pdf)) retain all three seeds. Normal best selection follows released EarlyStopping, including its last-exact-tie behavior; terminal states are audit-only. [Fit identities](fit_identities.csv) and [training history](training.csv) report actual epochs and updates. A fixed maximum epoch budget does not establish full convergence.', '',
        f'Producer freeze SHA256: `{c.sha(Path(frozen["package"])/"freeze.json")}`. Final MAIN receipt SHA256: `{frozen["main_receipt"]["sha256"]}`. Source and original arrays/checkpoints remain independently authenticated by the enclosing receipts. Large arrays and weights remain remote. This table is generated from completed producer outputs; independent saved-score replay and native/outer completion are required before final package assembly. Human clean-checkout replay remains a separate team action.','']
    (out/'RESULTS.md').write_text('\n'.join(lines))


def verify_summary(package,frozen):
    folder=Path(package)/'summary';value=c.read(folder/'receipt.json')
    c.require(value.get('status')=='COMPLETED' and value.get('scope')==SUMMARY_SCOPE
        and value['producer_freeze_sha256']==c.sha(Path(package)/'freeze.json'),'Summary incomplete or foreign')
    for name,digest in value['source']['sha256'].items():c.require(c.sha(c.ROOT/name)==digest,'Summary source changed')
    for row in value['inputs']:c.verify_descriptor(row)
    for name,digest in value['output_sha256'].items():c.require(c.sha(folder/name)==digest,f'Summary output changed: {name}')
    c.verify_job(value['job']);return value


def summarize(args,frozen):
    folder=args.package_dir.resolve()/'summary';c.require(not folder.exists(),'Preserve existing summary output')
    job=c.wrapper_guard(args.job_name,'cpu');source=source_identity();tables,inputs=collect(frozen)
    folder.mkdir(parents=True,exist_ok=False)
    value=dict(status='RUNNING',scope=SUMMARY_SCOPE,job=job,source=source,inputs=inputs,
        producer_freeze_sha256=c.sha(args.package_dir/'freeze.json'),started_utc=c.utc())
    c.write(folder/'receipt.json',value);tick=time.perf_counter()
    try:
        for name,rows in tables.items():write_csv(folder/f'{name}.csv',rows)
        figures(tables,folder);report(tables,frozen,folder)
        for name,digest in source['sha256'].items():c.require(c.sha(c.ROOT/name)==digest,'Summary source changed during rendering')
        value.update(status='COMPLETED',rows={k:len(v) for k,v in tables.items()},formal_fits=6,seeds=list(c.SEEDS),no_significance_test=True)
    except BaseException as error:
        value.update(status='FAILED',error=repr(error),traceback=traceback.format_exc());raise
    finally:
        value.update(ended_utc=c.utc(),seconds=time.perf_counter()-tick,output_sha256=c.outputs(folder));c.write(folder/'receipt.json',value)
    return value


def complete(args,frozen):
    package=args.package_dir.resolve();out=package/'package_receipt.json'
    c.require(not out.exists(),'Preserve existing final package receipt')
    job=c.wrapper_guard(args.job_name,'cpu');source=source_identity()
    _,inputs=collect(frozen);summary=verify_summary(package,frozen)
    audit_path=args.audit_receipt.resolve();audit=c.read(audit_path)
    c.require(audit.get('status')=='COMPLETED' and audit.get('scope')=='swat_independent_numeric_audit'
        and audit.get('module')=='calibration' and audit.get('producer_freeze_sha256')==c.sha(package/'freeze.json')
        and audit.get('summary_receipt_sha256')==c.sha(package/'summary/receipt.json'),'Missing independent numeric audit or mismatched identity')
    c.verify_job(audit['job'])
    for row in audit['inputs']:c.verify_descriptor(row)
    for name,digest in audit['output_sha256'].items():c.require(c.sha(audit_path.parent/name)==digest,'Changed independent audit output')
    for name,digest in audit['source_sha256'].items():c.require(c.sha(c.absolute(name))==digest,'Independent audit source changed')
    c.require(c.final_main(frozen['main_receipt']['path'],full=True)==frozen['main_receipt'],'Main identity changed')
    data_manifest=c.verify_cache(frozen['cache'],raw=True)
    artifacts=inputs+[c.descriptor(path) for path in sorted(package.rglob('*')) if path.is_file()]
    artifacts += [c.verify_job(summary['job']),c.verify_job(audit['job']),
        submission_for(summary['job']),submission_for(audit['job']),submission_for(job)]
    artifacts += [c.descriptor(c.ROOT/name) for name in frozen['source']['sha256']]
    artifacts += [c.descriptor(c.ROOT/name) for name in source['sha256']]
    artifacts += [c.descriptor(c.absolute(name)) for name in audit['source_sha256']]
    artifacts += [c.descriptor(Path(frozen['cache'])/name) for name in c.CACHE_SHA]
    artifacts += [c.descriptor(c.absolute(data_manifest['source']))]
    artifacts=r.unique_descriptors(artifacts)
    value=dict(status='COMPLETED',scope='complete_swat_independent_calibration_package',final_calibration_package=True,
        module='calibration',formal_fits=6,cells=frozen['cells'],main_receipt=frozen['main_receipt'],
        producer_freeze=c.descriptor(package/'freeze.json'),summary_receipt=c.descriptor(package/'summary/receipt.json'),
        independent_audit=c.descriptor(audit_path),source=source,producer_source=frozen['source'],
        complete_job=job,artifacts=artifacts,created_utc=c.utc(),
        completion_note='Native assembly is complete. Verify this complete_job outer receipt COMPLETED/exit0 before accepting the package; it is not self-hashed while RUNNING.',
        statistics='Raw three-seed values and sample SD; no significance, causal or independent-plant claim')
    c.write(out,value);return dict(receipt=c.descriptor(out),artifacts=len(artifacts),formal_fits=6)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('summarize','complete'))
    parser.add_argument('--package-dir',type=Path,required=True);parser.add_argument('--job-name',required=True)
    parser.add_argument('--threads',type=int,choices=(2,),default=2);parser.add_argument('--audit-receipt',type=Path)
    args=parser.parse_args();frozen=c.load_freeze(args.package_dir)
    if args.stage=='complete':c.require(args.audit_receipt is not None,'complete requires --audit-receipt')
    print(json.dumps({'summarize':summarize,'complete':complete}[args.stage](args,frozen),indent=2,allow_nan=False),flush=True)


if __name__=='__main__':main()
