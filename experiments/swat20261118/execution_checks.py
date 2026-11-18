"""Temporary receipt/queue fixtures for the metadata-only execution ledger."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import execution as e


def read_json(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value));return path


def fixture(root):
    root=Path(root);wrappers=root/'results/redesign20261118';science=root/'results/swat20261118'
    sources=root/'fixture-auditor.py';sources.write_text('# synthetic fixture only\n')
    jobs=[]
    def job(name,gpu='cpu',exit_code=0,start=20,end=21,integer_gpu=False,argv=None):
        i=len(jobs)+1;argv=argv or ['python','-m','experiments.swat20261118.audit','calibration','--job-name',name]
        gpu_key=str(gpu);socket=e.SOCKETS['cpu' if gpu_key=='cpu' else 'gpu'+gpu_key]
        value=dict(name=name,gpu=int(gpu_key) if integer_gpu else gpu_key,command=argv,threads=2,
            status='COMPLETED' if exit_code==0 else 'FAILED',exit_code=exit_code,
            started_utc=f'2026-11-18T00:{start:02d}:00+00:00',ended_utc=f'2026-11-18T00:{end:02d}:00+00:00',
            seconds=(end-start)*60,hostname='fixture-host',parent_commit='executed')
        receipt=write(wrappers/'jobs'/name/'receipt.json',value)
        write(wrappers/'submissions'/f'{name}.json',dict(name=name,gpu=gpu,socket=socket,tsp_id=i,command=argv,source_commit='submitted'))
        jobs.append(dict(id=i,gpu=gpu_key,socket=socket,exit_code=exit_code,name=name,command=argv))
        return dict(path=str(receipt),identity=dict(name=name)), dict(receipt_path=str(receipt),name=name)
    cal_complete,_=job('cal-complete',argv=['python','-m','experiments.swat20261118.calibration_summary','complete']);cal_audit,_=job('cal-audit',start=21,end=22)
    cal_summary,_=job('cal-summary',start=22,end=23,argv=['python','-m','experiments.swat20261118.calibration_summary','summarize'])
    _,bridge_summary=job('bridge-summary',start=23,end=24,argv=['python','-m','experiments.swat20261118.bridge','summarize'])
    bridge_audit,_=job('bridge-audit',start=24,end=25,argv=['python','-m','experiments.swat20261118.audit','bridge'])
    job('old-bridge-failed',0,-15,start=0,end=5,integer_gpu=True,
        argv=['python','-m','experiments.swat20261118.bridge_core','fit','--id','label-strict-current-2021'])
    job('cal-score-released-failed',0,1,start=4,end=10,
        argv=['python','-m','experiments.swat20261118.calibration_run','fit','--id','calibration-score-2021'])
    job('cal-score-stable-late',1,0,start=6,end=15,
        argv=['python','-m','experiments.swat20261118.calibration_run','fit','--id','calibration-score-2021','--mode','stable'])
    def output(folder):
        folder.mkdir(parents=True,exist_ok=True);(folder/'table.csv').write_text('fixture,value\nsynthetic,1\n')
        return {'table.csv':e.sha(folder/'table.csv')}
    cdir= science/'calibration-v1';bdir=science/'bridge-v2'
    cfreeze=write(cdir/'freeze.json',dict(status='FROZEN',scope='swat_independent_normal_calibration_6'))
    csummary=write(cdir/'summary/receipt.json',dict(status='COMPLETED',scope='swat_independent_normal_calibration_summary',
        producer_freeze_sha256=e.sha(cfreeze),job=cal_summary,output_sha256=output(cdir/'summary')))
    bfreeze=write(bdir/'checkpoint_freeze.json',dict(status='FROZEN',kind='swat_bridge_complete_checkpoint_block'))
    bsummary=write(bdir/'summary/receipt.json',dict(status='COMPLETED',scope='swat_label_implementation_bridge',
        identities=12,new_fits=9,reused_released_label=3,new_evaluations=9,parent_job=bridge_summary,
        checkpoint_freeze=e.descriptor(bfreeze),artifacts=[e.descriptor(bdir/'summary'/'table.csv')] if output(bdir/'summary') else []))
    audits=[]
    for module,directory,freeze,summary,parent,counts in (
        ('calibration',cdir,cfreeze,csummary,cal_audit,dict(fits=6,point_rows=24,event_rows=420,full_label_runs=35,normal_operating_points=12)),
        ('bridge',bdir,bfreeze,bsummary,bridge_audit,dict(identities=12,new_fits=9,reused_originals=3,new_thresholds_verified=9,full_label_runs=35))):
        audits.append(write(directory/'independent-audit/receipt.json',dict(status='COMPLETED',scope='swat_independent_numeric_audit',
            module=module,independent_arithmetic_passed=True,producer_freeze_sha256=e.sha(freeze),summary_receipt_sha256=e.sha(summary),
            counts=counts,job=parent,output_sha256=output(directory/'independent-audit'),source_sha256={'fixture-auditor.py':e.sha(sources)})))
    package=write(cdir/'package_receipt.json',dict(status='COMPLETED',scope='complete_swat_independent_calibration_package',
        final_calibration_package=True,formal_fits=6,cells=[dict(id=f'calibration-{p}-{s}') for p in ('score','label') for s in (2021,3021,4021)],
        complete_job=cal_complete,independent_audit=e.descriptor(audits[0]),producer_freeze=e.descriptor(cfreeze),summary_receipt=e.descriptor(csummary)))
    def run(command,env,**unused):
        socket=env['TS_SOCKET']
        if command[1]=='-s':return 'finished\n'
        assert command==['tsp','-l']
        lines=['ID State Output E-Level Times(r/u/s) Command [run=1/2]']
        for row in jobs:
            if row['socket']==socket:
                lines.append(f"{row['id']} finished /tmp/fixture-out {row['exit_code']%256} 1.0/0.0/0.0 [fixture]python -m experiments.redesign20261118.job --name {row['name']} --gpu {row['gpu']} --threads 2 -- "+' '.join(row['command']))
        lines.append('999 queued (file) [unrelated]do-not-touch')
        return '\n'.join(lines)+'\n'
    return [package,bsummary,*audits],wrappers,science,run,jobs


class Checks(unittest.TestCase):
    def test_intervals_half_open_zero_invalid_and_elapsed_sum(self):
        rows=[dict(start='2026-11-18T00:00:00Z',end='2026-11-18T01:00:00Z',seconds=3600),
              dict(start='2026-11-18T01:00:00Z',end='2026-11-18T02:00:00Z',seconds=3600),
              dict(start='2026-11-18T01:00:00Z',end='2026-11-18T01:00:00Z',seconds=0)]
        self.assertEqual(e.intervals(rows),dict(peak_concurrent_workers=1,interval_union_hours=2.,summed_worker_hours=2.))
        with self.assertRaises(ValueError):e.intervals([dict(rows[0],end='2026-11-17T00:00:00Z')])
        with self.assertRaises(ValueError):e.intervals([dict(rows[0],seconds=-1)])

    def test_real_schema_roles_dynamic_stable_gpu_types_and_tsp_signal_exit(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            with patch.object(e,'ROOT',Path(temp)),patch.object(e,'WRAPPERS',wrappers),patch.object(e.subprocess,'check_output',side_effect=run):
                roles,required=e.completed_packages(paths)
                self.assertEqual(len(roles),4);self.assertEqual(len(required),5)
                rows=e.job_rows();self.assertEqual(len(rows),8)
                self.assertIn('cal-score-stable-late',{r['name'] for r in rows})
                self.assertEqual({r['gpu'] for r in rows},{'cpu','0','1'})
                queues,listings=e.terminal_queues(rows)
                self.assertEqual(next(r for r in rows if r['exit_code']==-15)['tsp_exit_code'],241)
                self.assertEqual(queues['gpu0']['states']['queued'],1)
                self.assertIn('do-not-touch',listings['execution-queue-gpu0.txt'])
                self.assertEqual(e.intervals([r for r in rows if r['gpu']=='0'])['peak_concurrent_workers'],2)

    def test_signed_and_unsigned_e_levels_preserve_original_values(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            with patch.object(e,'WRAPPERS',wrappers):baseline=e.job_rows()
            for raw in (-15,241):
                def native(command,env,**kw):
                    text=run(command,env,**kw)
                    return text.replace(' 241 ',f' {raw} ') if command[1]=='-l' else text
                rows=copy.deepcopy(baseline)
                with patch.object(e.subprocess,'check_output',side_effect=native):e.terminal_queues(rows)
                failed=next(r for r in rows if r['exit_code']==-15)
                self.assertEqual(failed['tsp_exit_code'],raw)
                self.assertEqual(failed['tsp_exit_code_mod256'],241)

    def test_archived_wrappers_against_exact_captured_live_tsp_lines(self):
        check=read_json(e.ROOT/'experiments/swat20261118/evidence/audit-execution-v1/signed_exit_check.json')
        self.assertEqual(check['status'],'PASSED')
        captured=e.ROOT/check['live_capture']['path']
        self.assertEqual(e.sha(captured),check['live_capture']['sha256'])
        live=read_json(captured);rows=[]
        for item in check['archived_wrappers']:
            path=e.ROOT/item['path'];self.assertEqual(e.sha(path),item['sha256'])
            wrapper=read_json(path);native=next(r for r in live['rows'] if r['name']==wrapper['name'])
            self.assertEqual(item['sha256'],native['wrapper']['sha256'])
            self.assertEqual(wrapper['exit_code'],-15);self.assertEqual(native['native_signed_e_level'],-15)
            rows.append(dict(name=wrapper['name'],socket=native['socket'],id=native['tsp_id'],exit_code=wrapper['exit_code']))
        self.assertEqual({(r['gpu'],r['tsp_id']) for r in live['rows']},{('0',364),('1',387)})
        def captured_query(command,env,**kw):
            found=[r for r in live['rows'] if r['socket']==env['TS_SOCKET']]
            if command[1]=='-s':
                return next(r['native_tsp_state'] for r in found if r['tsp_id']==int(command[2]))
            return 'ID State Output E-Level Times(r/u/s) Command\n'+'\n'.join(r['native_tsp_line'] for r in found)+'\n'
        with patch.object(e.subprocess,'check_output',side_effect=captured_query):e.terminal_queues(rows)
        self.assertTrue(all(r['tsp_exit_code']==-15 and r['tsp_exit_code_mod256']==241 for r in rows))

    def test_receipt_roles_links_and_outer_failure_rejected(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            with patch.object(e,'ROOT',Path(temp)):
                bad=json.loads(paths[3].read_text());bad['summary_receipt_sha256']='0'*64;write(paths[3],bad)
                with self.assertRaisesRegex(ValueError,'Bridge audit belongs'):e.completed_packages(paths)
                bad['summary_receipt_sha256']=e.sha(paths[1]);write(paths[3],bad)
                p=wrappers/'jobs/bridge-audit/receipt.json';v=json.loads(p.read_text());v['status']='RUNNING';write(p,v)
                with self.assertRaisesRegex(ValueError,'Critical outer'):e.completed_packages(paths)
                with self.assertRaises(ValueError):e.completed_packages(paths[:3]+[paths[0]])

    def test_tsp_exit_state_id_and_name_mismatch_rejected(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            with patch.object(e,'WRAPPERS',wrappers):rows=e.job_rows()
            for mode in ('exit','state','name','missing'):
                def changed(command,env,**kw):
                    text=run(command,env,**kw)
                    if mode=='state' and command[1]=='-s':return 'running\n'
                    if command[1]=='-l':
                        if mode=='exit':return text.replace(' 241 ', ' 143 ')
                        if mode=='name':return text.replace('--name old-bridge-failed ', '--name another-job ')
                        if mode=='missing':return '\n'.join(x for x in text.splitlines() if '--name old-bridge-failed ' not in x)+'\n'
                    return text
                with patch.object(e.subprocess,'check_output',side_effect=changed):
                    with self.assertRaises(ValueError):e.terminal_queues(copy.deepcopy(rows))

    def test_interrupted_publish_resumes_and_replay_is_byte_identical(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            original=e.write_exact
            def fail(path,payload):
                if path.name=='execution-queue-gpu0.txt':raise OSError('injected power-loss boundary')
                return original(path,payload)
            with patch.object(e,'ROOT',Path(temp)),patch.object(e,'WRAPPERS',wrappers),patch.object(e.subprocess,'check_output',side_effect=run):
                with patch.object(e,'write_exact',side_effect=fail):
                    with self.assertRaises(OSError):e.finish(paths,out)
                self.assertTrue((out/'execution-checkpoint.json').exists());self.assertTrue((out/'execution-jobs.csv').exists())
                self.assertFalse((out/'execution-complete.json').exists())
                report=e.finish(paths,out);before=(out/'execution-complete.json').read_bytes()
                self.assertEqual(report['status_counts'],{'COMPLETED':6,'FAILED':2})
                self.assertGreater(report['resources']['0']['summed_worker_hours'],0)
                self.assertEqual(e.finish(paths,out),report);self.assertEqual((out/'execution-complete.json').read_bytes(),before)
                (out/'execution-jobs.csv').write_text('tampered')
                with self.assertRaisesRegex(ValueError,'Conflicting existing output'):e.finish(paths,out)

    def test_changed_prepared_measurement_rejected(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            with patch.object(e,'ROOT',Path(temp)),patch.object(e,'WRAPPERS',wrappers),patch.object(e.subprocess,'check_output',side_effect=run):
                e.finish(paths,out);p=out/'execution-checkpoint.json';v=json.loads(p.read_text())
                v['report']['resources']['0']['summed_worker_hours']=0;write(p,v)
                with self.assertRaisesRegex(ValueError,'Prepared resource summary'):e.finish(paths,out)


    def test_pinned_real_administrative_cancellation_is_zero_and_not_a_failed_worker(self):
        archive=e.ROOT/'experiments/swat20261118/evidence/calibration-v1-recorder-retirement'
        administrative=archive/'cancelled-before-start.json'
        with tempfile.TemporaryDirectory(prefix='swat-execution-cancel-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            submission=wrappers/'submissions'/f'{e.CANCELLED_NAME}.json'
            submission.write_bytes((archive/'submissions'/submission.name).read_bytes())
            def queue(command,env,**kw):
                if command[1:]==['-s','391']:
                    raise e.subprocess.CalledProcessError(255,command,output='',stderr='Error in the request: The job 391 cannot be stated.\n')
                return run(command,env,**kw)
            with patch.object(e,'ROOT',Path(temp)),patch.object(e,'WRAPPERS',wrappers),patch.object(e.subprocess,'check_output',side_effect=queue):
                with self.assertRaisesRegex(ValueError,'Missing wrapper'):e.job_rows()
                rows=e.job_rows([administrative]);cancelled=next(row for row in rows if row['name']==e.CANCELLED_NAME)
                self.assertEqual(cancelled['status'],'CANCELLED_BEFORE_START');self.assertIsNone(cancelled['start'])
                self.assertIsNone(cancelled['receipt_path']);self.assertEqual(cancelled['seconds'],0)
                e.terminal_queues(rows);self.assertEqual(cancelled['tsp_state'],'removed_before_start')
                self.assertEqual(e.intervals([cancelled]),dict(peak_concurrent_workers=0,interval_union_hours=0.,summed_worker_hours=0.))
                result=e.finish(paths,out,[administrative]);self.assertEqual(result['status_counts']['CANCELLED_BEFORE_START'],1)
                self.assertEqual(result['cancelled_before_start'],[e.CANCELLED_NAME])
                self.assertNotIn(e.CANCELLED_NAME,result['failed'])
                receipt=wrappers/'jobs'/e.CANCELLED_NAME/'receipt.json';write(receipt,{'status':'FAILED'})
                with self.assertRaisesRegex(ValueError,'execution artifacts'):e.job_rows([administrative])

    def test_admin_tampering_and_reappearing_queue_id_rejected(self):
        archive=e.ROOT/'experiments/swat20261118/evidence/calibration-v1-recorder-retirement'
        administrative=archive/'cancelled-before-start.json'
        with tempfile.TemporaryDirectory(prefix='swat-execution-cancel-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            submission=wrappers/'submissions'/f'{e.CANCELLED_NAME}.json';submission.write_bytes((archive/'submissions'/submission.name).read_bytes())
            changed=Path(temp)/'forged-admin.json';body=read_json(administrative);body['charged_worker_seconds']=1;write(changed,body)
            with patch.object(e,'WRAPPERS',wrappers):
                with self.assertRaisesRegex(ValueError,'Unreviewed'):e.job_rows([changed])
                rows=e.job_rows([administrative])
                def exists(command,env,**kw):
                    value=run(command,env,**kw)
                    return value+'391 queued (file) [foreign]must-not-be-reused\n' if command[1]=='-l' and env['TS_SOCKET']==e.SOCKETS['gpu1'] else value
                with patch.object(e.subprocess,'check_output',side_effect=exists):
                    with self.assertRaisesRegex(ValueError,'unexpectedly remains'):e.terminal_queues(rows)
                submission.write_text(submission.read_text()+' ')
                with self.assertRaisesRegex(ValueError,'Cancelled submission differs'):e.job_rows([administrative])

    def test_v2_summary_audit_wrappers_and_recovery_binding(self):
        with tempfile.TemporaryDirectory(prefix='swat-execution-v2-fixture-') as temp:
            paths,wrappers,out,run,jobs=fixture(temp)
            cal=read_json(paths[0]);freeze=Path(cal['producer_freeze']['path']);frozen=read_json(freeze)
            modes={f'calibration-{p}-{seed}':'stable' if p=='score' else 'released' for p in ('score','label') for seed in (2021,3021,4021)}
            frozen.update(version=2,amendment=dict(previous_freeze={'sha256':'1'*64},selected_modes=modes));write(freeze,frozen)
            for name,old,new in [('cal-complete','calibration_summary','calibration_v2_summary'),('cal-summary','calibration_summary','calibration_v2_summary'),('cal-audit','audit','audit_calibration_v2')]:
                rp=wrappers/'jobs'/name/'receipt.json';row=read_json(rp)
                row['command']=[arg.replace('experiments.swat20261118.'+old,'experiments.swat20261118.'+new) for arg in row['command']]
                if name=='cal-audit':row['command'].remove('calibration')
                write(rp,row);sp=wrappers/'submissions'/f'{name}.json';sub=read_json(sp);sub['command']=row['command'];write(sp,sub)
            summary=Path(cal['summary_receipt']['path']);body=read_json(summary);body['producer_freeze_sha256']=e.sha(freeze);write(summary,body)
            audit=read_json(paths[2]);audit.update(version=2,producer_freeze_sha256=e.sha(freeze),summary_receipt_sha256=e.sha(summary),
                recovery_verification=dict(status='PASSED',version=2,previous_freeze_sha256='1'*64,score_numerical_failures=3,
                    label_recording_failures=2,fresh_fits=6,previous_attempts_reused=False,checked_before_result_arrays=True,selected_modes=modes));write(paths[2],audit)
            cal.update(producer_freeze=e.descriptor(freeze),summary_receipt=e.descriptor(summary),independent_audit=e.descriptor(paths[2]));write(paths[0],cal)
            old_name='cal-score-stable-late';new_name='swat-calibration-score-2021-fit-stable-v2'
            late=read_json(wrappers/'jobs'/old_name/'receipt.json');late['name']=new_name
            late['command']=['python','-m','experiments.swat20261118.calibration_v2','fit','--id','calibration-score-2021','--mode','stable']
            write(wrappers/'jobs'/new_name/'receipt.json',late)
            sub=read_json(wrappers/'submissions'/f'{old_name}.json');sub.update(name=new_name,tsp_id=101,command=late['command'])
            write(wrappers/'submissions'/f'{new_name}.json',sub)
            with patch.object(e,'ROOT',Path(temp)),patch.object(e,'WRAPPERS',wrappers):
                roles,required=e.completed_packages(paths);self.assertEqual(len(roles),4);self.assertEqual(len(required),5)
                rows=e.job_rows();self.assertEqual(len(rows),9)
                self.assertIn(new_name,{row['name'] for row in rows})
                self.assertIn('cal-score-released-failed',{row['name'] for row in rows if row['status']=='FAILED'})
                audit['recovery_verification']['fresh_fits']=5;write(paths[2],audit)
                cal['independent_audit']=e.descriptor(paths[2]);write(paths[0],cal)
                with self.assertRaisesRegex(ValueError,'V2 recovery'):e.completed_packages(paths)


if __name__=='__main__':unittest.main(verbosity=2)
