"""Small analytic checks for the optional copy/permutation interventions."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.optional20261118 import copy_prior as cp


def expect_failure(fn):
    try:
        fn()
    except (ValueError, AssertionError, FileNotFoundError):
        return
    raise AssertionError("Expected refusal did not occur")


def integration_checks():
    """Actual stage consumers on /tmp synthetic bytes; no real model/data reads.

    Training and inference producers are replaced by explicit fixture artifacts.
    Normal calibration, evaluator, metadata barriers and final summaries execute
    their real code. No tsp call is made.
    """
    from . import copy_prior_evaluate as ev
    from experiments.redesign20261118 import evaluate as scoring, predict, data
    passed=[]
    with tempfile.TemporaryDirectory(prefix='catch-copy-prior-integration-FIXTURE-') as tmp:
        root=Path(tmp);prepared=root/'prepared';prepared.mkdir();templates=root/'templates';templates.mkdir()
        manifest=dict(targets=list(data.TARGETS),records={},array_sha256={})
        def save(path,value):cp.write(path,value);return path
        def bytes_file(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value);return path
        def npy(path,value):path.parent.mkdir(parents=True,exist_ok=True);np.save(path,value);manifest['array_sha256'][str(path.relative_to(prepared))]=cp.sha(path)
        template_paths={}
        for record,split in (*cp.NORMAL_PREDICTIONS,*cp.ATTACK_PREDICTIONS):
            n=14592 if record in cp.NORMAL_RECORDS else 4096
            segments=[(1024,n)] if split=='calibration' else [(0,n)]
            manifest['records'][record]={'splits':{split:{'segments':segments},'fit':{'segments':[(0,256)]},'validation':{'segments':[(512,768)]}}}
            time=np.arange(n).astype('datetime64[s]').astype('datetime64[ns]')
            npy(prepared/record/'timestamps.npy',time)
            npy(prepared/record/'B.npy',np.tile(np.arange(29,dtype=np.float32),(n,1)))
            energy=(1+np.arange(n)[:,None]/n+np.arange(15)[None,:]/100).astype(np.float32)
            frequency=(energy*energy+.5).astype(np.float32)
            for mode,schedule in (('offline',scoring.offline_schedule(segments,256)),
                                  ('R128',scoring.report_schedule(segments,256,128)),('R256',scoring.report_schedule(segments,256,256))):
                arrays,offsets=predict.allocate_schedule(schedule,time,15);indices=arrays['row_index']
                for component in predict.COMPONENTS:arrays[component].fill(0)
                arrays['energy'][:]=energy[indices];arrays['mean_error_energy'][:]=energy[indices]
                arrays['frequency_energy'][:]=frequency[indices];arrays['joint_energy'][:]=energy[indices]+.05*frequency[indices]
                for i,item in enumerate(schedule):
                    a,b=item['emit_start'],item['emit_end_exclusive'];q=item['available_at']
                    for source,score,rank in ((energy,'score','rank_energy'),(frequency,'frequency_score','rank_frequency_energy'),
                                             (energy+.05*frequency,'joint_score','rank_joint_energy')):
                        arrays[score][i]=source[a:b].mean(1,dtype=np.float64).max()
                        arrays[rank][i]=source[q-63:q+1].mean(0,dtype=np.float64)
                path=templates/f'{record}_{split}_{mode}.npz';np.savez_compressed(path,**arrays);template_paths[record,split,mode]=path
        events=[]
        for record,total,eligible in (('test1',14,7),('test2',38,6)):
            labels=np.zeros(4096,dtype=np.uint8)
            for i in range(total):
                a=300+70*i;b=a+40;labels[a:b]=1
                events.append(dict(attack_id=f'{record}-{i}',record=record,start_index=a,end_exclusive=b,label_duration_points=b-a,
                    direct_scored_targets=data.TARGETS[i%15] if i<eligible else '',P1_scope='in_scope'))
            npy(prepared/record/'labels.npy',labels)
        scoring.write_csv(prepared/'events.csv',events);manifest['array_sha256']['events.csv']=cp.sha(prepared/'events.csv')
        save(prepared/'manifest.json',manifest)
        common=dict(length=256,updates=8000,batch_size=32,draws=8,data_manifest_sha256=cp.sha(prepared/'manifest.json'))
        original_sources={name:cp.sha(ev.OLD/name) for name in ('model.py','train.py','inference.py','data.py')}
        def fit_files(folder,view,mask,seed,optional=None):
            folder.mkdir(parents=True,exist_ok=True)
            history=[dict(update=u,validation_mse=.1+abs(u-7800)/100000,train_mean={'mask_gradient_norm':.01}) for u in range(200,8001,200)]
            contract=dict(data_manifest_sha256=common['data_manifest_sha256'],batch_size=32,validation_every=200,validation_draws=8,
                source_sha256=original_sources.copy(),normal_input_sha256={str(Path(p).relative_to(prepared)):v for p,v in cp.data_guards(prepared,cp.NORMAL_RECORDS).items()})
            if optional:contract['source_sha256'].update({'optional_copy_prior.py':cp.sha(cp.HERE/'copy_prior.py'),'optional_specification':cp.digest(optional)})
            first=bytes_file(folder/'checkpoint_007800.pt',('FIXTURE BEST '+str(folder)).encode())
            last=bytes_file(folder/'checkpoint_008000.pt',('FIXTURE TERMINAL '+str(folder)).encode())
            fit=dict(normal_only=True,attack_arrays_read=False,input=view,mask=mask,access='ordinary',seed=seed,length=256,updates=8000,
                samples=256000,parameters=123,initial_state_sha256=f'fixture-{view}-{mask}-{seed}',order_target_chain_sha256=f'fixture-order-{seed}',
                best_update=7800,best_validation_mse=.1,best_checkpoint=first.name,final_checkpoint=last.name,
                best_checkpoint_sha256=cp.sha(first),final_checkpoint_sha256=cp.sha(last),contract=contract)
            if optional:fit.update(optional=optional)
            columns=cp.copy_columns(optional['candidate']['variant']) if optional and optional['candidate']['block']=='copy' else data.COLUMNS_BY_VIEW[view]
            save(folder/'config.json',dict(columns=columns,canonical_pairing=[[name,i] for i,name in enumerate(columns)],validation_window_sha256='FIXTURE-WINDOWS'))
            save(folder/'history.json',history);bytes_file(folder/'steps.jsonl',b'{"update":200}\n');save(folder/'fit.json',fit)
            save(folder/'status.json',dict(status='COMPLETED',fit_sha256=cp.sha(folder/'fit.json')))
            return fit
        def files_at(folder):return {str(p):cp.sha(p) for p in folder.rglob('*') if p.is_file()}
        def original_predictions(folder,fit,checkpoint):
            folder.mkdir(parents=True,exist_ok=True)
            for record,split in (*cp.NORMAL_PREDICTIONS,*cp.ATTACK_PREDICTIONS):
                artifacts=[]
                for mode in ('offline','R128','R256'):
                    path=folder/f'{record}_{split}_{mode}.npz';path.hardlink_to(template_paths[record,split,mode])
                    artifacts.append(dict(mode=mode,path=path.name,sha256=cp.sha(path)))
                save(folder/f'{record}_{split}_prediction_manifest.json',dict(status='COMPLETED',label_arrays_read=False,
                    contract=dict(record=record,split=split,checkpoint_sha256=cp.sha(checkpoint),draws=8,seed=fit['seed'],length=256,
                                  input=fit['input'],mask=fit['mask'],access='ordinary',data_manifest_sha256=common['data_manifest_sha256']),artifacts=artifacts))
        main=root/'references';prior=main/'enhancement-v1/prior';inference=main/'inference/all'
        original={};main_catalogs={c:[] for c in cp.CHOICES};prior_catalogs={c:[] for c in cp.CHOICES}
        for view in ('B','controller','copy'):
            for mask in cp.MASKS:
                for seed in cp.SEEDS:
                    identifier=f'main-{view}-{mask}-{seed}';folder=main/'fits'/identifier
                    fit=fit_files(folder,view,mask,seed);original[view,mask,seed]=(folder,fit)
                    for choice,prefix in (('best','best'),('terminal','final')):
                        checkpoint=folder/fit[prefix+'_checkpoint'];pred=inference/'predictions'/identifier/cp.sha(checkpoint)[:16]
                        original_predictions(pred,fit,checkpoint)
                        main_catalogs[choice].append(dict(id=identifier,family='main',input=view,mask=mask,access='ordinary',seed=seed,
                            checkpoint=str(checkpoint),checkpoint_sha256=cp.sha(checkpoint),prediction_dir=str(pred)))
        for variant in ('none','physical','shuffled','generic'):
            for seed in cp.SEEDS:
                if variant=='none':folder,fit=original['B','frequency',seed]
                else:
                    folder=main/'prior-fits'/f'{variant}-{seed}';fit=fit_files(folder,'B','frequency',seed)
                    fit['prior']={'strength':.005 if variant=='generic' else .02};save(folder/'fit.json',fit)
                for choice,prefix in (('best','best'),('terminal','final')):
                    checkpoint=folder/fit[prefix+'_checkpoint'];identifier=f'prior-{variant}-{seed}'
                    pred=prior/'predictions'/identifier/cp.sha(checkpoint)[:16]
                    original_predictions(pred,fit,checkpoint)
                    prior_catalogs[choice].append(dict(id=identifier,variant=variant,family='physical',input='B',mask='frequency',access='ordinary',seed=seed,
                        fit_dir=str(folder),normal_validation_mse=.1 if choice=='best' else .1+200/100000,
                        checkpoint=str(checkpoint),checkpoint_sha256=cp.sha(checkpoint),prediction_dir=str(pred)))
                    matrix=np.full((29,29),.5);np.fill_diagonal(matrix,1)
                    save(prior/'normal'/identifier/cp.sha(checkpoint)[:16]/'graph.json',dict(status='COMPLETED',normal_only=True,
                        checkpoint_sha256=cp.sha(checkpoint),expected_keep_matrix=matrix.tolist(),expected_offdiagonal_density=.5,expected_row_degree=matrix.sum(1).tolist()))
        for choice in cp.CHOICES:
            save(inference/f'catalog-{choice}.json',dict(length=256,candidates=main_catalogs[choice]))
            save(prior/f'catalog-{choice}.json',dict(length=256,candidates=prior_catalogs[choice]))
        save(inference/'checkpoint_freeze.json',dict(common=common))
        bound={**files_at(main),**files_at(prepared)}
        # Real main receipts bind full normal history, not unused per-step logs.
        bound={p:v for p,v in bound.items() if not p.endswith('/steps.jsonl')}
        main_receipt=save(root/'main.json',dict(status='COMPLETED',scope='complete_main_package',final_main_package=True,
            artifacts=[dict(path=p,sha256=v) for p,v in bound.items()]))
        enhanced=save(root/'enhancement.json',dict(status='COMPLETED',scope='complete_enhancement_package',final_enhancement_package=True,
            artifacts=[dict(path=p,sha256=v) for p,v in bound.items()]))
        package=root/'new-optional'
        sources={str(p):cp.sha(p) for p in ev.sources()}
        with patch.object(ev,'ROOT',root),patch.object(ev,'source_freeze',return_value=sources):
            frozen=ev.freeze(package,prepared,main_receipt,enhanced)
            assert len(frozen['references'])==30 and len(frozen['new_candidates'])==18
            assert len(frozen['new_candidates'][0]['fit_dir'])>0
            passed.append('real_reference_catalog_schema_without_fit_dir_or_normal_MSE')
            assert not any(p.endswith('/steps.jsonl') for p in frozen['binding_sha256'])
            passed.append('unused_reference_steps_not_required_but_fit_and_full_history_remain_authenticated')
            def job(stage,identifier=None,choice=None,block=None):
                name=ev.job_name(stage,identifier,choice,block)
                save(root/'results/redesign20261118/jobs'/name/'receipt.json',dict(name=name,status='COMPLETED',exit_code=0,threads=2,
                    command=ev.worker_command(package,stage,identifier,choice,block)))
            expect_failure(lambda:ev.attack_barrier(package,frozen))
            for row in frozen['new_candidates']:
                declaration=dict(schema=cp.SCHEMA,candidate=next(x for x in cp.new_candidates() if x['id']==row['id']),design=cp.specification(),
                    freeze_sha256=cp.sha(package/'source_freeze.json'),reference_fit_sha256=row['reference_fit_sha256'])
                folder=Path(row['fit_dir']);fit=fit_files(folder,row['input'],row['mask'],row['seed'],declaration)
                save(folder/'optional.json',declaration)
                if row['block']=='prior':fit['validation_density']={'expected_offdiagonal_density':.5};save(folder/'density.json',fit['validation_density'])
                save(folder/'fit.json',fit);save(folder/'status.json',dict(status='COMPLETED',fit_sha256=cp.sha(folder/'fit.json')))
                job('fit',row['id'])
            check=ev.freeze_checkpoints(package);job('freeze-checkpoints')
            assert len(check['new_fits'])==18 and {k:len(v['candidates']) for k,v in ev.catalogs(package).items()}=={(b,c):30 if b=='copy' else 18 for b in ev.BLOCKS for c in cp.CHOICES}
            assert len(ev.unique_new(package))==36
            passed.append('complete_18_fit_and_30_plus_18_best_terminal_catalog_freeze')
            # Exercise the real prediction wrapper with a no-forward producer.
            # The old prepared copy view deliberately does not exist here.
            from experiments.redesign20261118 import inference
            selected=next(x for x in ev.unique_new(package) if x['block']=='copy')
            selected=dict(selected,prediction_dir=str(root/'prediction-wrapper-fixture'))
            payload=dict(seed=selected['seed'],contract=cp.read(Path(selected['fit_dir'])/'fit.json')['contract'])
            model=SimpleNamespace(config=SimpleNamespace(seq_len=256,mask_mode=selected['mask'],access='ordinary',n_vars=32))
            def no_forward(model,array,timestamps,record,schedules,seed,**kwargs):
                assert record=='train1' and kwargs['draws']==8 and kwargs['batch_size']==32 and kwargs['window_batch_size']==32
                assert np.array_equal(array,cp.transform_copy(data.load_view(prepared,record,'B'),selected['variant']))
                return {mode:scoring.load_npz(template_paths[record,'calibration',mode]) for mode in schedules}, {'R_equals_L_replay':{'exact_on_common_support':True}}
            with patch.object(inference,'load_model',return_value=(model,payload)),patch.object(predict,'predict_schedules',side_effect=no_forward):
                prediction=ev.predict_record(frozen,selected,'train1','calibration',package/'checkpoint_freeze.json','cpu')
            assert all(not p.endswith('/copy.npy') for p in prediction['contract']['input_sha256'])
            ev.prediction_products(frozen,selected,(('train1','calibration'),),package/'checkpoint_freeze.json')
            passed.append('real_prediction_wrapper_reads_B_only_and_records_exact_copy_transform')
            def prediction_worker(row,stage):
                barrier=package/('checkpoint_freeze.json' if stage=='normal' else 'attack_freeze.json')
                pairs=cp.NORMAL_PREDICTIONS if stage=='normal' else cp.ATTACK_PREDICTIONS
                folder=Path(row['prediction_dir']);folder.mkdir(parents=True,exist_ok=True)
                declaration=cp.read(Path(row['fit_dir'])/'optional.json')
                for record,split in pairs:
                    artifacts=[]
                    for mode in ('offline','R128','R256'):
                        path=folder/f'{record}_{split}_{mode}.npz';path.hardlink_to(template_paths[record,split,mode])
                        artifacts.append(dict(mode=mode,path=path.name,sha256=cp.sha(path)))
                    contract=dict(record=record,split=split,checkpoint_sha256=row['checkpoint_sha256'],seed=row['seed'],input=row['input'],mask=row['mask'],
                        access='ordinary',length=256,draws=8,data_manifest_sha256=common['data_manifest_sha256'],optional_id=row['id'],variant=row['variant'],
                        source_freeze_sha256=cp.sha(package/'source_freeze.json'),barrier_sha256=cp.sha(barrier),
                        optional_specification_sha256=cp.digest(declaration),source_sha256=frozen['source_sha256'],underlying_input_view='B',
                        input_sha256=cp.data_guards(prepared,(record,)),columns=cp.copy_columns(row['variant']) if row['block']=='copy' else list(data.BASE_COLUMNS))
                    save(folder/f'{record}_{split}_prediction_manifest.json',dict(status='COMPLETED',label_arrays_read=False,contract=contract,
                        diagnostics={'R_equals_L_replay':{'exact_on_common_support':True}},artifacts=artifacts))
                products=ev.prediction_products(frozen,row,pairs,barrier);destination=ev.worker_folder(package,row,stage)
                if row['block']=='prior' and stage=='normal':
                    matrix=np.full((29,29),.5);np.fill_diagonal(matrix,1)
                    graph=save(destination/'graph.json',dict(status='COMPLETED',normal_only=True,checkpoint_sha256=row['checkpoint_sha256'],
                        expected_keep_matrix=matrix.tolist(),expected_offdiagonal_density=.5,expected_row_degree=matrix.sum(1).tolist()))
                    products[str(graph)]=cp.sha(graph)
                save(destination/'receipt.json',dict(status='COMPLETED',normal_only=stage=='normal',attack_arrays_read=False,label_arrays_read=False,
                    checkpoint_sha256=row['checkpoint_sha256'],checkpoint_freeze_sha256=cp.sha(package/'checkpoint_freeze.json'),
                    attack_freeze_sha256=cp.sha(barrier) if stage=='attack' else None,artifacts=products))
                job(stage,row['id'],row['checkpoint_choice'])
            for row in ev.unique_new(package):prediction_worker(row,'normal')
            calibration=ev.calibrate(package);job('calibrate')
            assert calibration['normal_only'] and not calibration['attack_arrays_read']
            calibrated=cp.read(package/'copy/calibration-best.json')
            assert calibrated['primary']['primary_quantile']==.95
            thresholds=next(iter(calibrated['candidates'].values()))['score_sensitivity']['thresholds']
            assert len(thresholds)==6 and len(set(thresholds.values()))>=5
            passed.append('native_independent_six_score_calibrations_and_q95_report_support')
            attack=ev.freeze_attacks(package);job('freeze-attacks');ev.attack_barrier(package,frozen)
            altered=dict(attack,new_fit_count=17);save(package/'attack_freeze.json',altered)
            expect_failure(lambda:ev.attack_barrier(package,frozen));save(package/'attack_freeze.json',attack)
            passed.append('incomplete_attack_barrier_refused')
            for row in ev.unique_new(package):prediction_worker(row,'attack')
            for block in ev.BLOCKS:
                for choice in cp.CHOICES:
                    ev.evaluate(package,block,choice);job('evaluate',choice=choice,block=block)
            result=ev.summarize(package)
            assert result['status']=='COMPLETED' and result['new_fits']==18
            assert len(ev.csv_rows(package/'summary/point_metrics.csv'))==384
            assert len(ev.csv_rows(package/'summary/offline_events.csv'))==96*52
            assert len(ev.csv_rows(package/'summary/report_localization.csv'))==96*13*12
            assert len(ev.csv_rows(package/'summary/expected_edge_differences.csv'))==2*3*5*812
            summaries=ev.csv_rows(package/'summary/paired_AP_summary.csv')
            assert summaries and all(float(x['mean'])==0 and int(x['zero'])==3 for x in summaries)
            assert ev.freeze(package,prepared,main_receipt,enhanced)==frozen
            assert ev.freeze_checkpoints(package)==check and ev.calibrate(package)==calibration
            assert ev.freeze_attacks(package)==attack and ev.summarize(package)==result
            passed.append('full_native_evaluation_summary_96_identities_full52_13_zero_results_retained')
            # Content tampering is rejected even when the receipt path still exists.
            target=Path(ev.unique_new(package)[0]['prediction_dir'])/'test1_evaluation_prediction_manifest.json'
            before=target.read_bytes();payload=cp.read(target);payload['contract']['draws']=16;save(target,payload)
            expect_failure(lambda:ev.all_attack(package,frozen));target.write_bytes(before)
            passed.append('prediction_draw_or_receipt_tampering_refused')
            # Refusing fixture or incomplete package flags precedes a heavy hash scan.
            bad=save(root/'bad-package.json',dict(status='COMPLETED',scope='complete_main_package',final_main_package=True,fixture_only=True,artifacts=[]))
            expect_failure(lambda:ev.package_members(bad,'complete_main_package'))
            passed.append('explicit_fixture_package_cannot_authorize_new_experiments')
    return passed


def arithmetic_and_submission_checks():
    from . import copy_prior_evaluate as ev
    from experiments.redesign20261118 import campaign
    points=[]
    for choice in cp.CHOICES:
        for s,seed in enumerate(cp.SEEDS,1):
            for r,record in enumerate(('test1','test2'),1):
                for variant,base,increment in (('B',.1,0),('controller',.4,.03),('copy_original',.3,.02),
                                               ('copy_lc_pc',.3,.01),('copy_cross_loop',.3,.015)):
                    for mask in cp.MASKS:
                        points.append(dict(block='copy',checkpoint_choice=choice,seed=seed,record=record,variant=variant,mask=mask,
                                           ap=base+(increment*s*r if mask=='frequency' else 0)))
                for variant,base in (('physical',.5),('none',.4),('generic',.5),('shuffle19017',.45),('shuffle19018',.47),('shuffle19019',.49)):
                    points.append(dict(block='prior',checkpoint_choice=choice,seed=seed,record=record,variant=variant,mask='frequency',
                                       ap=base+(.01*s*r if variant.startswith('shuffle') else 0)))
    contrasts=ev.point_contrasts(points)
    stats=ev.paired_statistics(contrasts,('block','checkpoint_choice','record','variant','mask','metric'))
    x=next(x for x in stats if x['checkpoint_choice']=='best' and x['record']=='equal_record_mean' and
           x['variant']=='copy_lc_pc' and x['metric']=='mask_interaction')
    assert np.isclose(x['mean'],.06) and np.isclose(x['sample_sd'],.03) and x['positive']==3
    y=next(x for x in stats if x['checkpoint_choice']=='best' and x['record']=='equal_record_mean' and x['variant']=='mean_three_fixed_shuffles')
    assert abs(y['mean'])<1e-15 and np.isclose(y['sample_sd'],.015)
    expect_failure(lambda:ev.paired_statistics(contrasts+[contrasts[0]],('block','checkpoint_choice','record','variant','mask','metric')))
    with tempfile.TemporaryDirectory(prefix='catch-copy-prior-submit-FIXTURE-') as tmp:
        folder=Path(tmp);identifier=cp.new_candidates()[0]['id'];calls=[]
        def subprocess_output(argv,**kwargs):
            if argv[:2]==['tsp','-l']:return ''
            if argv[:2]==['tsp','-L']:calls.append(argv);return '17\n'
            if argv[0]=='git':return 'FIXTURE-COMMIT\n'
            raise AssertionError(argv)
        with patch.object(ev,'load',return_value={'new_candidates':cp.new_candidates()}),patch.object(campaign,'OUT',folder/'ledger'), \
             patch.object(campaign.subprocess,'check_output',side_effect=subprocess_output),redirect_stdout(io.StringIO()):
            a=ev.submit(folder/'package','fit','0',identifier);b=ev.submit(folder/'package','fit','0',identifier)
            assert a==b and len(calls)==1 and a['name'].startswith('opt-copyprior-fit-')
            expect_failure(lambda:ev.submit(folder/'package','fit','1',identifier))
            expect_failure(lambda:ev.submit(folder/'package','fit','cpu',identifier))
            expect_failure(lambda:ev.submit(folder/'package','calibrate','cpu',identifier))
            assert len(calls)==1
    return ['nonzero_equal_record_seed_pairing_and_shuffle_nesting_arithmetic',
            'idempotent_tsp_submission_exact_identity_and_queue_guard_without_real_submit']


def checks():
    import torch
    torch.set_num_threads(2)
    from experiments.redesign20261118 import train, data, model
    from experiments.redesign20261118.physical import design
    passed=[]
    base=np.arange(37*29,dtype=np.float32).reshape(37,29)/31
    for name,sources in cp.NEW_COPY_SETS.items():
        actual=cp.transform_copy(base,name)
        assert actual.dtype==np.float32 and actual.shape==(37,32)
        assert np.array_equal(actual[:,:29],base)
        assert np.array_equal(actual[:,:15],base[:,:15])
        assert not np.shares_memory(actual,base)
        for j,source in enumerate(sources):
            assert np.array_equal(actual[:,29+j],base[:,data.BASE_COLUMNS.index(source)])
        assert set(sources).isdisjoint(data.TARGETS)
    passed.append('exact_redundant_copy_preserves_base_and_targets')
    expect_failure(lambda:cp.transform_copy(base.astype(np.float64),'copy_lc_pc'))
    expect_failure(lambda:cp.transform_copy(base,'unfrozen_set'))
    passed.append('unknown_or_nonstandard_input_refused')

    old,metadata=design();matrices={seed:cp.permutation_design(seed)[0] for seed in (19017,19018,19019)}
    assert np.array_equal(matrices[19017],old['shuffled'])
    assert len({m.tobytes() for m in matrices.values()})==3
    unknown=[i for i,n in enumerate(data.BASE_COLUMNS) if n in metadata['unknown_nodes']]
    for matrix in matrices.values():
        assert matrix.sum()==260 and not np.diag(matrix).any()
        assert not matrix[unknown].any() and not matrix[:,unknown].any()
        assert np.array_equal(np.sort(matrix.sum(0)),np.sort(old['physical'].sum(0)))
        assert np.array_equal(np.sort(matrix.sum(1)),np.sort(old['physical'].sum(1)))
    passed.append('original_shuffle_replayed_two_new_fixed_shuffles_preserve_degree_and_exemptions')

    logits=torch.zeros((2,3,29,29),dtype=torch.float64,requires_grad=True)
    selection=torch.from_numpy(matrices[19018]);loss=.02*(2*logits).sigmoid()[...,selection].mean();loss.backward()
    assert loss.item()==.01
    assert torch.count_nonzero(logits.grad[...,~selection])==0
    assert torch.allclose(logits.grad[...,selection],torch.full((2,3,260),.01/(2*3*260),dtype=torch.float64),atol=1e-18,rtol=0)
    passed.append('prior_penalty_derivative_only_on_selected_260_edges')

    rng=np.random.default_rng(5)
    fixtures={r:rng.standard_normal((128,29),dtype=np.float32) for r in ('train1','train2')}
    times={r:np.arange(128).astype('datetime64[s]').astype('datetime64[ns]') for r in fixtures}
    manifest={'records':{r:{'splits':{'fit':{'segments':[[0,64]]},'validation':{'segments':[[64,128]]}}} for r in fixtures}}
    calls=[]
    def original(root,view):
        calls.append(view);assert view=='B'
        return manifest,fixtures,times,{r+'/B.npy':'fixture-sha' for r in fixtures}
    row=next(r for r in cp.new_candidates() if r['block']=='copy')
    original_columns=data.COLUMNS_BY_VIEW
    original_step=train.synchronous_step
    with tempfile.TemporaryDirectory(prefix='catch-copy-prior-checks-') as tmp:
        folder=Path(tmp);status=folder/'status.json'
        with patch.object(train,'normal_data',original):
            with cp.training_adapter(row,{'fixture':True},folder):
                _,arrays,stamps,inputs=train.normal_data(folder,'copy')
                assert set(arrays)=={'train1','train2'} and calls==['B']
                assert train.synchronous_step is original_step
                assert train.COLUMNS_BY_VIEW['copy']==cp.copy_columns(row['variant'])
                assert data.COLUMNS_BY_VIEW is original_columns
                for r in fixtures:assert np.array_equal(arrays[r],cp.transform_copy(fixtures[r],row['variant']))
                train.write_json(status,{'status':'COMPLETED'})
                assert cp.read(status)['status']=='TRAINED_AWAITING_OPTIONAL_AUDIT'
            assert train.normal_data is original
        assert train.synchronous_step is original_step and train.COLUMNS_BY_VIEW is original_columns
        cp.write(folder/'immutable.json',{'value':1},once=True)
        expect_failure(lambda:cp.write(folder/'immutable.json',{'value':2},once=True))
        assert cp.read(folder/'immutable.json')=={'value':1}
    passed.append('normal_loader_only_changes_appended_values_and_restores_hooks')
    passed.append('base_completion_is_provisional_and_immutable_spec_is_preserved')

    cfg=model.ModelConfig(seq_len=32,n_vars=32,mask_mode='frequency')
    a=model.initialize_model(cfg,2021,'cpu');b=model.initialize_model(cfg,2021,'cpu')
    assert model.state_digest(a)==model.state_digest(b)
    identities=[('train1',0),('train2',64000000000)]
    assert torch.equal(model.paired_gumbels(2021,identities,[-1,-1],1,channel_ids=cfg.channel_ids),
                       model.paired_gumbels(2021,identities,[-1,-1],1,channel_ids=tuple(range(32))))
    passed.append('copy_sets_keep_original_32_slot_initialization_and_paired_noise')
    spec=cp.specification();rows=spec['candidates']
    assert len(rows)==18 and sum(x['block']=='copy' for x in rows)==12 and sum(x['block']=='prior' for x in rows)==6
    assert {x['seed'] for x in rows}=={2021,3021,4021}
    assert spec['checkpoint_choices']==['best','terminal'] and not spec['selection_uses_new_attack_results']
    passed.append('complete_predeclared_12_plus_6_candidate_registry')
    # A density failure must never leave the base trainer's provisional success.
    from experiments.redesign20261118 import physical,inference
    with tempfile.TemporaryDirectory(prefix='catch-copy-prior-failure-FIXTURE-') as tmp:
        folder=Path(tmp);reference=folder/'reference';reference.mkdir()
        fit=dict(initial_state_sha256='fixture',order_target_chain_sha256='fixture',samples=256000,updates=8000,
                 best_update=7800,best_checkpoint='fixture.pt')
        cp.write(reference/'fit.json',fit)
        selected=next(dict(r) for r in cp.new_candidates() if r['block']=='prior')
        selected.update(fit_dir=str(folder/'fit'),reference_fit=str(reference),reference_fit_sha256=cp.sha(reference/'fit.json'))
        freeze=folder/'freeze.json';cp.write(freeze,{'fixture_only':True})
        frozen=dict(new_candidates=[selected],data_dir=str(folder))
        def fake_train(args):
            train.write_json(Path(args.out)/'status.json',{'status':'COMPLETED'})
            assert cp.read(Path(args.out)/'status.json')['status']=='TRAINED_AWAITING_OPTIONAL_AUDIT'
            return dict(fit)
        with patch.object(cp,'checked_freeze',return_value=frozen),patch.object(cp,'data_guards',return_value={}), \
             patch.object(train,'train',side_effect=fake_train),patch.object(inference,'load_model',return_value=(None,None)), \
             patch.object(physical,'validation_density',side_effect=ValueError('fixture density failure')):
            expect_failure(lambda:cp.train_candidate(freeze,selected['id'],'cpu'))
            status=cp.read(Path(selected['fit_dir'])/'status.json')
            assert status['status']=='FAILED' and status['stage']=='normal_selected_density'
            optional=Path(selected['fit_dir'])/'optional.json';optional.write_text('{"different":true}\n');before=optional.read_bytes()
            expect_failure(lambda:cp.train_candidate(freeze,selected['id'],'cpu'));assert optional.read_bytes()==before
        assert train.synchronous_step is original_step
    passed.append('density_failure_marks_failed_and_differing_existing_spec_is_preserved')
    passed.extend(arithmetic_and_submission_checks())
    passed.extend(integration_checks())
    return passed


if __name__=='__main__':
    result=checks()
    print(json.dumps({'status':'PASS','checks':result,'count':len(result)},indent=2))
