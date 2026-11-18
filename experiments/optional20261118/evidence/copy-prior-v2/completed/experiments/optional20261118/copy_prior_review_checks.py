"""Full synthetic consumer and rejection checks; no real experiment inputs."""
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile
from unittest.mock import patch

from . import copy_prior as cp,copy_prior_checks as fixture


def main():
    with tempfile.TemporaryDirectory(prefix='copy-prior-review-FIXTURE-') as temporary:
        root=Path(temporary)
        class Retain:
            def __init__(self,*a,**kw):pass
            def __enter__(self):return str(root)
            def __exit__(self,*a):pass
        with patch.object(fixture.tempfile,'TemporaryDirectory',Retain):fixture.integration_checks()
        package=root/'new-optional';jobs=root/'results/redesign20261118'
        for stage,name in (('freeze','opt-copyprior-source-freeze-v2-recovery1'),('summarize','opt-copyprior-summarize-v2')):
            command=[sys.executable,'-B','-m','experiments.optional20261118.copy_prior_evaluate',stage,'--package-dir',str(package)]
            cp.write(jobs/'jobs'/name/'receipt.json',dict(name=name,status='COMPLETED',exit_code=0,threads=2,command=command))
        for path in (jobs/'jobs').glob('*/receipt.json'):
            value=cp.read(path);name=value['name']
            if 'source-freeze' in name:phase=0
            elif name.startswith('opt-copyprior-fit-'):phase=1
            elif 'freeze-checkpoints' in name:phase=2
            elif name.startswith('opt-copyprior-normal-'):phase=3
            elif 'calibrate' in name:phase=4
            elif 'freeze-attacks' in name:phase=5
            elif name.startswith('opt-copyprior-attack-'):phase=6
            elif name.startswith('opt-copyprior-evaluate-'):phase=7
            else:phase=8
            value.update(started_utc=f'2026-11-18T{phase:02d}:00:00+00:00',ended_utc=f'2026-11-18T{phase:02d}:10:00+00:00')
            cp.write(path,value);cp.write(package/'submissions'/f'{name}.json',dict(name=name,command=value['command']))
        # Add synthetic timing to the existing schema fixture, retaining its
        # actual native calibration/evaluator CSVs and consistent receipt hashes.
        mapping={str(p):cp.sha(p) for p in (jobs/'jobs').glob('*/receipt.json')}
        checkpoint=cp.read(package/'checkpoint_freeze.json')
        checkpoint['artifacts'].update({p:v for p,v in mapping.items() if p in checkpoint['artifacts']})
        cp.write(package/'checkpoint_freeze.json',checkpoint)
        cal=cp.read(package/'calibration_receipt.json');cal['checkpoint_freeze_sha256']=cp.sha(package/'checkpoint_freeze.json')
        cal['input_sha256'].update({p:v for p,v in mapping.items() if p in cal['input_sha256']});cp.write(package/'calibration_receipt.json',cal)
        attack=cp.read(package/'attack_freeze.json');attack['checkpoint_freeze_sha256']=cp.sha(package/'checkpoint_freeze.json')
        attack['calibration_receipt_sha256']=cp.sha(package/'calibration_receipt.json')
        attack['prerequisite_job_sha256'].update({p:v for p,v in mapping.items() if p in attack['prerequisite_job_sha256']})
        cp.write(package/'attack_freeze.json',attack)
        proof=package/'summary/receipt.json';saved=cp.read(proof)
        saved['checkpoint_freeze_sha256']=cp.sha(package/'checkpoint_freeze.json');saved['attack_freeze_sha256']=cp.sha(package/'attack_freeze.json')
        for block in ('copy','prior'):
            for choice in ('best','terminal'):
                path=package/block/f'evaluation-receipt-{choice}.json';value=cp.read(path);value['attack_freeze_sha256']=cp.sha(package/'attack_freeze.json')
                cp.write(path,value);saved['input_sha256'][str(path)]=cp.sha(path)
        saved['input_sha256'].update({p:v for p,v in mapping.items() if p in saved['input_sha256']});cp.write(proof,saved)
        command=[sys.executable,'-B',str(cp.HERE/'copy_prior_review.py'),'--package-dir',str(package),'--job-results-dir',str(jobs)]
        def run(name):return subprocess.run(command+['--out',str(package/name)],capture_output=True,text=True)
        complete=run('independent-review');assert complete.returncode==0,complete.stderr
        accepted=cp.read(package/'independent-review/receipt.json')
        assert accepted['point_rows']==384 and accepted['event_rows']==4992 and accepted['normal_edge_difference_rows']==24360
        path=package/'summary/paired_AP.csv';before=path.read_bytes();receipt=proof.read_bytes()
        try:
            with path.open() as f:reader=csv.DictReader(f);names=reader.fieldnames;values=list(reader)
            values[0]['value']=str(float(values[0]['value'])+.123)
            with path.open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=names);writer.writeheader();writer.writerows(values)
            changed=json.loads(receipt)
            for item in changed['artifacts']:
                if item['path']==str(path):item['sha256']=cp.sha(path)
            cp.write(proof,changed)
            rejected=run('reject-forged-AP');assert rejected.returncode!=0 and 'Independent paired AP difference differs' in rejected.stderr
        finally:path.write_bytes(before);proof.write_bytes(receipt)
        for prefix in ('report','normal'):
            path=package/f'summary/paired_{prefix}_metrics.csv';before=path.read_bytes();receipt=proof.read_bytes()
            stats=package/f'summary/paired_{prefix}_summary.csv';stats_before=stats.read_bytes()
            try:
                with path.open() as f:reader=csv.DictReader(f);names=reader.fieldnames;values=list(reader)
                with stats.open() as f:reader=csv.DictReader(f);stats_names=reader.fieldnames;statistics_rows=list(reader)
                # Shift every seed equally and also update the corresponding
                # mean/signs. A summary-only check would accept this forgery.
                for row in values:row['value']=str(float(row['value'])+1)
                for row in statistics_rows:
                    row['mean']=str(float(row['mean'])+1)
                    row['positive']='3';row['zero']='0';row['negative']='0'
                for target,columns,entries in ((path,names,values),(stats,stats_names,statistics_rows)):
                    with target.open('w',newline='') as f:writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(entries)
                changed=json.loads(receipt)
                for item in changed['artifacts']:
                    if item['path'] in (str(path),str(stats)):item['sha256']=cp.sha(Path(item['path']))
                cp.write(proof,changed)
                rejected=run('reject-forged-'+prefix)
                assert rejected.returncode!=0 and 'Independent paired '+prefix+' difference differs' in rejected.stderr,rejected.stderr
            finally:path.write_bytes(before);stats.write_bytes(stats_before);proof.write_bytes(receipt)
        path=jobs/'jobs/opt-copyprior-evaluate-copy-best-v2/receipt.json';before=path.read_bytes();receipt=proof.read_bytes()
        try:
            changed=json.loads(before);changed['started_utc']='2026-11-18T05:01:00+00:00';cp.write(path,changed)
            changed=json.loads(receipt);changed['input_sha256'][str(path)]=cp.sha(path);cp.write(proof,changed)
            rejected=run('reject-early-evaluation');assert rejected.returncode!=0 and 'Stage barrier time order differs: attack->evaluate' in rejected.stderr
        finally:path.write_bytes(before);proof.write_bytes(receipt)
    print(json.dumps(dict(status='PASS',checks=['full_96_identity_native_consumer','rehashed_false_AP_contrast_refused',
        'consistently_rehashed_false_report_and_normal_contrasts_refused','rehashed_prebarrier_evaluation_refused'],real_experiment_inputs_read=False),indent=2))


if __name__=='__main__':main()
