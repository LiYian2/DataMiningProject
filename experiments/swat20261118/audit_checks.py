"""Analytic and actual-schema synthetic checks; no real data, fits or jobs."""
from __future__ import annotations
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from . import audit as a


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,allow_nan=False))
    return path


def desc(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def metric_namespace():
    # Local fixture only: omit unrelated statsmodels package initializer when absent.
    # The actual affiliation and classification functions remain unmodified.
    sys.path.insert(0,str(a.ROOT/'CATCH'))
    name='ts_benchmark.evaluation.metrics'
    if importlib.util.find_spec('statsmodels') is None and name not in sys.modules:
        namespace=ModuleType(name);namespace.__path__=[str(a.ROOT/'CATCH/ts_benchmark/evaluation/metrics')]
        namespace.__package__=name;sys.modules[name]=namespace


class AnalyticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):metric_namespace()

    def test_quantile_order_statistics_and_dtype_boundary(self):
        rng=np.random.default_rng(401)
        for values in (np.ones(23,dtype=np.float32),rng.normal(size=101).astype(np.float32),
                       np.array([1.,np.nextafter(np.float32(1),np.float32(2))],dtype=np.float32)):
            for q in (.97,.99):
                self.assertEqual(a.quantile_linear(values,q),float(np.quantile(values.astype(np.float64),q,method='linear')))
        values=np.array([1.,np.nextafter(np.float32(1),np.float32(2))],dtype=np.float32)
        tau=a.quantile_linear(values,.99)
        self.assertEqual(int((values.astype(np.float64)>tau).sum()),1)
        self.assertEqual(int((values>float(tau)).sum()),0)  # NumPy2 weak scalar regression.
        native=np.percentile(values,99)
        self.assertTrue(np.array_equal(values>native,values>np.percentile(values,99)))
        with self.assertRaises(ValueError):a.quantile_linear([0,float('nan')],.99)

    def test_large_derived_float_roundoff_preserves_exact_counts(self):
        expected=100000.33333333333
        rounded=expected
        for _ in range(8):rounded=float(np.nextafter(rounded,np.inf))
        a.same(rounded,expected)
        with self.assertRaises(ValueError):a.same(float(np.nextafter(rounded,np.inf)),expected)
        with self.assertRaises(ValueError):a.same(100001,100000)

    def test_tail_run_full_denominator_and_empty_predictions(self):
        y=np.array([0,1,1,0,0,1,1,1,1],dtype=np.uint8)
        rows=a.event_rows(y,[0,2,0,0,0,0],1.,dict(id='fixture'),.99,100)
        self.assertEqual(len(rows),2);self.assertTrue(rows[0]['detected'])
        self.assertEqual((rows[1]['duration_points'],rows[1]['scored_points'],rows[1]['unscored_tail_points']), (4,1,3))
        self.assertFalse(rows[1]['detected']);self.assertIsNone(rows[1]['first_positive_index'])
        scores=[0,0,0,0,0]
        rows=a.event_rows(y,scores,1.,dict(id='fixture'),.99,100)
        self.assertEqual(rows[1]['scored_points'],0);self.assertEqual(rows[1]['coverage'],0)
        self.assertIsNone(a.confusion_metrics(y,np.zeros(len(y)))['affiliation_f1'])

    def test_confusion_analytic_no_adjustment(self):
        y=np.array([0,1,1,0,1,0]);pred=np.array([0,1,0,0,1,1])
        metrics=a.confusion_metrics(y,pred)
        self.assertEqual(metrics['true_positive_points'],2);self.assertEqual(metrics['false_positive_points'],1)
        self.assertEqual(metrics['recall'],2/3);self.assertEqual(metrics['f1'],2/3)
        self.assertEqual(metrics['normal_labeled_test_fpr'],1/3)

    def test_paired_factorial_sd_and_fresh_provenance(self):
        rows=[]
        for attention in ('released','strict'):
            for update in ('released','current'):
                x,y=int(attention=='strict'),int(update=='current')
                for i,seed in enumerate(a.SEEDS):
                    value=.2+.01*x+.02*y+(.03+.001*i)*x*y
                    rows.append(dict(attention=attention,update=update,seed=seed,affiliation_f1=value,f1=value/2))
        cells,paired,summary=a.bridge_contrasts(rows)
        self.assertEqual((len(cells),len(paired),len(summary)),(8,30,20))
        target=next(r for r in summary if r['contrast']=='attention_update_interaction' and r['metric']=='affiliation_f1' and r['n']==3)
        self.assertAlmostEqual(target['mean'],.031,places=14);self.assertAlmostEqual(target['sample_sd'],.001,places=14)
        self.assertEqual(target['positive'],3)
        for invalid in (rows[:-1],rows+rows[:1],rows[:-1]+rows[:1]):
            with self.assertRaises(ValueError):a.bridge_contrasts(invalid)

    def test_sha_and_unbound_array(self):
        with tempfile.TemporaryDirectory(prefix='swat-audit-fixture-') as temp:
            path=Path(temp)/'scores.npy';np.save(path,np.array([1.,2.]))
            evidence=a.Evidence()
            with self.assertRaises(ValueError):evidence.array(path)
            item=desc(path);evidence.bind(item);np.testing.assert_array_equal(evidence.array(path),[1,2])
            np.save(path,np.array([1.,3.]))
            with self.assertRaises(ValueError):evidence.bind(item)
            with self.assertRaises(ValueError):evidence.array(path)

    def test_failed_job_duplicate_row_and_time_order(self):
        with tempfile.TemporaryDirectory(prefix='swat-audit-fixture-') as temp:
            path=write(Path(temp)/'job.json',dict(status='RUNNING',exit_code=None,threads=2))
            with self.assertRaises(ValueError):a.Evidence().job(dict(path=str(path)))
        with self.assertRaises(ValueError):a.indexed([dict(id='x'),dict(id='x')],('id',))
        with self.assertRaises(ValueError):a.ordered_times('2026-11-18T02:00:00Z','2026-11-18T01:00:00Z','fixture')
        with self.assertRaises(ValueError):a.table_matches([dict(id='wrong',v=1)],[dict(id='right',v=1)],('id',),'fixture')


def calibration_fixture(root):
    """Real six-cell producer JSON/CSV layout, synthetic full-size cheap arrays.

    The checked function receives these only through direct unit-test calls, not a
    CLI fixture bypass. Every file is under the temporary fixture directory.
    """
    from . import calibration_run as producer
    root=Path(root);package=root/'package';package.mkdir();cache=root/'cache';cache.mkdir()
    labels=np.zeros(944919,dtype=np.uint8)
    for i in range(34):labels[495000+1000+12000*i:495000+1000+12000*i+1562]=1
    labels[-1513:]=1
    assert int(labels.sum())==54621 and len(a.runs(labels[495000:]))==35
    np.save(cache/'labels.npy',labels);(cache/'features.npy').write_bytes(b'fixture-only-no-feature-values')
    write(cache/'manifest.json',dict(sha256=a.RAW_SHA,shape=[944919,51]))
    cache_sha={p.name:desc(p)['sha256'] for p in cache.iterdir()}
    source=root/'fixture_source.txt';source.write_text('synthetic producer metadata')
    sources={str(source):desc(source)['sha256']}
    def job(name,t,id=None):
        path=write(root/'jobs'/f'{name}.json',dict(status='COMPLETED',exit_code=0,threads=2,name=name,
            command=['fixture',id] if id else ['fixture'],ended_utc=f'2026-11-18T00:{t:02d}:10+00:00'))
        return dict(path=str(path),identity=dict(name=name))
    cells=[dict(id=f'calibration-{p}-{seed}',profile=p,seed=seed) for p in ('score','label') for seed in a.SEEDS]
    configs={p:dict(seq_len=2048 if p=='score' else 192,batch_size=32 if p=='score' else 64,num_epochs=3 if p=='score' else 5) for p in ('score','label')}
    main=write(root/'main.json',dict(status='COMPLETED',final_main_package=True))
    frozen=dict(status='FROZEN',scope='swat_independent_normal_calibration_6',package=str(package),cache=str(cache),
        cells=cells,spec=dict(fit=[0,297000],validation=[299047,396000],calibration=[398047,495000],test=[495000,944919],
            gap=2047,quantiles=[.99,.97],draws=1,test_common_prefix=448512),source=dict(sha256=sources),
        job=job('initial',1),main_receipt=desc(main),configs=configs)
    write(package/'freeze.json',frozen);freeze_hash=desc(package/'freeze.json')['sha256']
    def stage(folder,stage,cell,minute):
        outputs={p.name:desc(p)['sha256'] for p in folder.iterdir() if p.is_file()}
        value=dict(status='COMPLETED',stage=stage,cell=cell,freeze_sha256=freeze_hash,source_sha256=sources,
            output_sha256=outputs,job=job(stage+'-'+cell['id'],minute+1,cell['id']),
            started_utc=f'2026-11-18T00:{minute:02d}:00+00:00',ended_utc=f'2026-11-18T00:{minute+1:02d}:00+00:00')
        write(folder/'receipt.json',value)
        return [desc(folder/'receipt.json')]+[desc(folder/name) for name in outputs]
    models=[];model_members=[];tests=[];test_members=[];points=[];events=[];cal_rows=[];history_rows=[];fit_rows=[]
    for cell in cells:
        p=cell['profile'];length=configs[p]['seq_len'];n_epochs=configs[p]['num_epochs'];b=configs[p]['batch_size']
        folder=package/'fits'/cell['id']/'released';folder.mkdir(parents=True)
        for name in ('best.pt','terminal.pt','scaler.pkl','post_training_rng.pt'):(folder/name).write_bytes((cell['id']+name).encode())
        history=[dict(epoch=i+1,validation_mse=1/(i+1),early_stop=False) for i in range(n_epochs)]
        write(folder/'history.json',history)
        fit=dict(cell=cell,best_epoch=n_epochs,epochs=n_epochs,fit_bounds=[0,297000],validation_bounds=[299047,396000],config=configs[p],
            train_windows=297000-length+1,train_batches_per_epoch=int(np.ceil((297000-length+1)/b)),
            updates=n_epochs*int(np.ceil((297000-length+1)/b)),best_validation_mse=1/n_epochs,
            checkpoint_sha256={n:desc(folder/f'{n}.pt')['sha256'] for n in ('best','terminal')},scaler_sha256=desc(folder/'scaler.pkl')['sha256'])
        write(folder/'fit.json',fit);write(folder/'scaler_parameters.json',dict(n_samples=297000,fit_bounds=[0,297000]))
        model_members+=stage(folder,'fit',cell,2)
        model=dict(**cell,mode='released',fit_dir=str(folder),best=desc(folder/'best.pt'),terminal=desc(folder/'terminal.pt'),
            scaler=desc(folder/'scaler.pkl'),rng=desc(folder/'post_training_rng.pt'))
        models.append(model)
        cdir=package/'calibration'/cell['id'];cdir.mkdir(parents=True)
        normal=np.linspace(0,1,96953//length*length,dtype=np.float32);np.save(cdir/'scores.npy',normal)
        (cdir/'rng_before.pt').write_bytes(b'fixture-before');(cdir/'rng_after.pt').write_bytes(b'fixture-after')
        ops=producer.thresholds(normal)
        cal=dict(cell=cell,checkpoint=model['best'],thresholds=ops,rng_after=desc(cdir/'rng_after.pt'),
            support=producer.support(398047,495000,length),score_lambda=0. if p=='score' else .05)
        write(cdir/'calibration.json',cal);test_members+=stage(cdir,'calibrate',cell,5)
        tests.append(dict(**cell,thresholds=ops,test_rng=cal['rng_after'],checkpoint=model['best']))
        edir=package/'evaluation'/cell['id'];edir.mkdir(parents=True)
        n=449919//length*length;values=np.zeros(n,dtype=np.float32);values[labels[495000:495000+n]==1]=1.1
        values[::(3000+a.SEEDS.index(cell['seed'])*1000)]=1.2
        np.save(edir/'scores.npy',values)
        for op in ops:np.save(edir/f"predictions_q{round(op['quantile']*100)}.npy",(values.astype(np.float64)>op['threshold']).astype(np.uint8))
        rows=producer.metric_rows(labels[495000:495000+n],values,ops,cell,448512)
        local_events=producer.label_run_rows(labels[495000:],values,ops,cell,495000)
        write(edir/'metrics.json',dict(cell=cell,checkpoint=model['best'],rows=rows,support=producer.support(495000,944919,length)))
        write(edir/'label_runs.json',local_events);stage(edir,'evaluate',cell,8)
        points+=rows;events+=local_events
        cal_rows += [dict(**cell,**op,scored_points=len(normal),unscored_tail_points=96953-len(normal),score_lambda=cal['score_lambda']) for op in ops]
        history_rows += [dict(**cell,**row) for row in history]
        fit_rows.append(dict(**cell,actual_epochs=n_epochs,best_epoch=n_epochs,best_validation_mse=1/n_epochs,
            updates=fit['updates'],mode='released',length=length,batch_size=b,maximum_epochs=n_epochs,
            best_checkpoint_sha256=model['best']['sha256'],terminal_checkpoint_sha256=model['terminal']['sha256'],
            scaler_sha256=model['scaler']['sha256'],test_scored_points=n,test_unscored_tail_points=449919-n))
    for stage_name,rows,members,minute,extra in [('models',models,model_members,4,{}),('tests',tests,test_members,7,dict(allow_test=True,thresholds=12))]:
        write(package/('model_freeze.json' if stage_name=='models' else 'test_freeze.json'),dict(status='FROZEN',stage=stage_name,
            cells=rows,members=members,freeze_sha256=freeze_hash,source_sha256=sources,job=job(stage_name,minute),
            created_utc=f'2026-11-18T00:{minute:02d}:00+00:00',**extra))
    directory=package/'summary';directory.mkdir()
    a.write_csv(directory/'point_metrics.csv',points);a.write_csv(directory/'label_runs.csv',events)
    summarized=[]
    for p in ('score','label'):
        for support in ('native_full_windows','common_prefix'):
            for q in (.99,.97):
                for metric in a.CAL_POINT_METRICS:
                    selected=[r[metric] for r in points if (r['profile'],r['support'],r['quantile'])==(p,support,q)]
                    valid=[v for v in selected if v is not None]
                    summarized.append(dict(profile=p,support=support,quantile=q,primary=q==.99,metric=metric,
                        seeds=3,mean=statistics.mean(valid) if valid else None,sample_sd=statistics.stdev(valid) if len(valid)>1 else None,
                        available=len(valid),unavailable=3-len(valid)))
    a.write_csv(directory/'point_summary.csv',summarized)
    a.write_csv(directory/'calibration.csv',cal_rows);a.write_csv(directory/'training.csv',history_rows)
    a.write_csv(directory/'fit_identities.csv',fit_rows)
    counts=[]
    for cell in cells:
        for q in (.99,.97):
            found=[r for r in events if r['id']==cell['id'] and r['quantile']==q]
            counts.append(dict(**cell,quantile=q,primary=q==.99,label_runs=35,
                detected_label_runs=sum(r['detected'] for r in found),fully_scored_label_runs=sum(r['scored_points']==r['duration_points'] for r in found),
                unscored_label_runs=sum(r['scored_points']==0 for r in found),scored_positive_points=sum(r['scored_points'] for r in found)))
    from . import calibration_summary as summary_producer
    event_summary=summary_producer.summaries(counts,('profile','quantile','primary'),summary_producer.EVENT_METRICS)
    a.write_csv(directory/'label_run_counts.csv',counts);a.write_csv(directory/'label_run_summary.csv',event_summary)
    write(directory/'receipt.json',dict(status='COMPLETED',scope='swat_independent_normal_calibration_summary',
        producer_freeze_sha256=freeze_hash,source=dict(sha256=sources),job=job('summary',10),
        output_sha256={p.name:desc(p)['sha256'] for p in directory.iterdir()}))
    return package,cache_sha


class IntegrationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):metric_namespace()

    def test_full_six_identity_actual_producer_schema_and_gate(self):
        with tempfile.TemporaryDirectory(prefix='swat-audit-fixture-full-') as temp:
            package,hashes=calibration_fixture(temp)
            with patch.object(a,'CACHE_SHA',hashes):
                result=a.audit_calibration(package,a.Evidence())
                self.assertEqual(result['counts'],dict(fits=6,point_rows=24,event_rows=420,full_label_runs=35,normal_operating_points=12))
                rows=result['results']['label_runs']
                self.assertEqual(sum(r['unscored_tail_points']>0 for r in rows),12)
                # Gate fails before any array read if one test worker is incomplete.
                job=Path(temp)/'jobs/evaluate-calibration-label-4021.json'
                value=json.loads(job.read_text());value['status']='RUNNING';value['exit_code']=None;write(job,value)
                with patch.object(a.Evidence,'array',side_effect=AssertionError('premature array read')):
                    with self.assertRaisesRegex(ValueError,'Outer job incomplete'):a.audit_calibration(package,a.Evidence())


if __name__=='__main__':
    unittest.main(verbosity=2)
