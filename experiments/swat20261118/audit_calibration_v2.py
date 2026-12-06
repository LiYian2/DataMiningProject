"""Independent v2 recovery admission followed by the unchanged SWaT arithmetic audit.

No producer imports, neural model, training, inference, or task submission. The
old auditor remains byte-identical for the separately frozen bridge campaign.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import traceback

from . import audit as base

ROOT = base.ROOT
MODULE = 'experiments.swat20261118.calibration_v2'
SUMMARY_MODULE = 'experiments.swat20261118.calibration_v2_summary'
BEFORE = 'selected = self.best_score is None or -float(val_loss) >= self.best_score + self.delta'
AFTER = 'selected = bool(self.best_score is None or -float(val_loss) >= self.best_score + self.delta)'


def command_is(job, module, stage=None):
    expected = ['-m', module] + ([stage] if stage else [])
    command = job.get('command', [])
    base.require(sum(command[i:i+len(expected)] == expected for i in range(len(command))) == 1,
                 'Foreign module/stage in wrapper command')
    return command


def option(command, name, expected):
    base.require(command.count(name) == 1, f'Missing/duplicate command option: {name}')
    index = command.index(name)
    base.require(index+1 < len(command) and command[index+1] == expected, f'Command option differs: {name}')


def patch_contract(evidence):
    path = ROOT/'experiments/swat20261118/calibration_run.py'
    evidence.remember(path)
    text = path.read_text(); lines = text.splitlines(keepends=True)
    function = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'training_adapter')
    start = min([function.lineno, *[x.lineno for x in function.decorator_list]])
    source = ''.join(lines[start-1:function.end_lineno])
    base.require(source.count(BEFORE) == 1, 'Original recorder source seam differs')
    patched = source.replace(BEFORE, AFTER)
    return dict(function='training_adapter', before=BEFORE, after=AFTER,
        original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        patched_source_sha256=hashlib.sha256(patched.encode()).hexdigest())


def recovery(package, evidence):
    """Complete recovery metadata checks before the existing audit can load arrays."""
    package = package.resolve()
    frozen = evidence.native(package/'freeze.json', 'FROZEN')
    amendment = frozen.get('amendment', {})
    base.require(frozen.get('version') == 2 and amendment.get('kind') == 'recorder_numpy_bool_to_python_bool',
                 'Wrong versioned recording amendment')
    base.require(all(amendment.get(key) is True for key in
                 ('fresh_initialization', 'previous_attempts_not_reused', 'scientific_spec_unchanged')),
                 'Recovery must restart each seed without previous weights')
    base.require(amendment.get('patch') == patch_contract(evidence), 'Amendment differs beyond the recorded bool repair')
    previous_path = evidence.bind(amendment['previous_freeze'])
    previous = evidence.native(previous_path, 'FROZEN')
    old_package = previous_path.parent.resolve()
    base.require(old_package != package and Path(previous['package']).resolve() == old_package
                 and Path(frozen['package']).resolve() == package, 'Recovery mixed package locations')
    base.require(previous.get('version', 1) == 1 and previous['scope'] == frozen['scope'] == 'swat_independent_normal_calibration_6',
                 'Expected the preserved original calibration block')
    for key in ('spec', 'cells', 'configs', 'cache', 'main_receipt', 'cache_sha256', 'raw_sha256', 'data_manifest'):
        base.require(previous[key] == frozen[key], f'Cross-version scientific/data identity changed: {key}')
    evidence.sources(previous['source']['sha256']); evidence.sources(frozen['source']['sha256'])
    base.require(all(frozen['source']['sha256'].get(key) == value for key,value in previous['source']['sha256'].items()),
                 'Original producer dependency was modified')
    added = set(frozen['source']['sha256'])-set(previous['source']['sha256'])
    base.require(added == {f'experiments/swat20261118/{name}' for name in
                 ('calibration_v2.py','calibration_v2_checks.py','calibration_v2_protocol.md')},
                 'Versioned producer source set differs from the frozen repair')
    old_job = evidence.job(previous['job']); new_job = evidence.job(frozen['job'])
    command_is(old_job, 'experiments.swat20261118.calibration_run', 'freeze')
    command_is(new_job, MODULE, 'freeze')
    base.ordered_times(old_job['ended_utc'], frozen['created_utc'], 'original freeze -> recovery freeze')
    expected = [dict(id=f'calibration-{p}-{seed}', profile=p, seed=seed) for p in ('score','label') for seed in base.SEEDS]
    base.require(frozen['cells'] == expected, 'Recovery requires the exact original six identities')
    modes = {cell['id']: 'stable' if cell['profile'] == 'score' else 'released' for cell in expected}
    base.require(amendment['selected_modes'] == modes, 'Recovery sampler modes changed')
    previous_commands = old_package/'commands.json'
    command_bundle = base.read(previous_commands)
    base.require(command_bundle.get('freeze') == dict(path=str(previous_path), sha256=evidence.digest(previous_path)),
                 'Original command bundle belongs to another freeze')
    evidence.remember(previous_commands)
    old_outer_path = base.absolute(previous['job']['path'])
    members = {str(previous_path): evidence.digest(previous_path),
               str(previous_commands): evidence.digest(previous_commands), str(old_outer_path): evidence.digest(old_outer_path)}
    for key, profile, seeds in [('score_numerical_failures','score',base.SEEDS),
                               ('label_recording_failures','label',(2021,3021))]:
        rows = amendment[key]
        ids = {f'calibration-{profile}-{seed}' for seed in seeds}
        base.require(len(rows) == len(ids) and {row['id'] for row in rows} == ids, 'Incomplete/duplicate predecessor failures')
        for row in rows:
            cell = next(value for value in expected if value['id'] == row['id'])
            base.same(row, cell, 'failure identity')
            path = evidence.bind(row['native']); outer_path = evidence.bind(row['outer'])
            base.require(path == old_package/'fits'/cell['id']/'released'/'receipt.json', 'Failure is not the original released attempt')
            failed = evidence.native(path, 'FAILED'); outer = base.read(outer_path)
            base.same(failed, dict(scope=frozen['scope'], stage='fit', cell=cell,
                freeze_sha256=evidence.digest(previous_path), source_sha256=previous['source']['sha256']), 'original failed attempt')
            base.require(Path(failed['job']['path']).resolve() == outer_path, 'Failure binds another outer wrapper')
            base.require(outer.get('status') == 'FAILED' and outer.get('exit_code') not in (None,0)
                         and outer.get('threads') == 2, 'Predecessor wrapper is not terminal failure')
            base.same(outer, failed['job']['identity'], 'failed wrapper identity')
            command = command_is(outer, 'experiments.swat20261118.calibration_run', 'fit')
            option(command, '--id', cell['id']); option(command, '--package-dir', str(old_package))
            error = failed.get('error', '')
            base.require(row['error'] == error, 'Original exception changed')
            if profile == 'score':
                base.require(error.startswith('FloatingPointError('), 'Stable mode lacks actual released numerical failure')
            else:
                base.require(error == "TypeError('Object of type bool is not JSON serializable')"
                             and 'json.dumps(row, allow_nan=False)' in failed.get('traceback',''), 'Wrong original recorder exception')
            base.require(bool(failed.get('output_sha256')), 'Missing original failure outputs')
            expected_outputs = {str((path.parent/name).resolve()): digest for name,digest in failed['output_sha256'].items()}
            actual_outputs = {str(evidence.bind(item)): item['sha256'] for item in row['outputs']}
            base.require(len(actual_outputs) == len(row['outputs']) and actual_outputs == expected_outputs,
                         'Failure outputs are incomplete or substituted')
            evidence.outputs(failed, path.parent)
            base.ordered_times(outer['ended_utc'], frozen['created_utc'], 'predecessor failure -> new freeze')
            members.update({str(path): evidence.digest(path), str(outer_path): evidence.digest(outer_path), **actual_outputs})
    models = evidence.native(package/'model_freeze.json', 'FROZEN')
    base.require(models.get('version') == 2 and models.get('previous_weights_loaded_for_fit') is False,
                 'Model freeze does not attest to fresh v2 fits')
    model_members = {str(evidence.bind(item)): item['sha256'] for item in models['members']}
    base.require(len(model_members) == len(models['members']), 'Duplicate model-freeze evidence members')
    base.require(all(model_members.get(path) == digest for path,digest in members.items()), 'Model freeze omits preserved predecessor evidence')
    base.require(len(models['cells']) == 6 and {cell['id'] for cell in models['cells']} == set(modes), 'Incomplete v2 checkpoint identities')
    for cell in expected:
        model = next(row for row in models['cells'] if row['id'] == cell['id'])
        mode = modes[cell['id']]; directory = package/'fits'/cell['id']/mode
        base.require(model['mode'] == mode and Path(model['fit_dir']).resolve() == directory,
                     'Selected checkpoint is not the new prescribed fit')
        fit_receipt = evidence.native(directory/'receipt.json')
        job = evidence.job(fit_receipt['job'], cell['id'])
        command = command_is(job, MODULE, 'fit')
        option(command, '--package-dir', str(package)); option(command, '--id', cell['id']); option(command, '--mode', mode)
        base.require(fit_receipt['inputs'] == [dict(path=str(package/'freeze.json'), sha256=evidence.digest(package/'freeze.json'))],
                     'Fresh fit unexpectedly consumes an old checkpoint/RNG input')
        base.require(fit_receipt['freeze_sha256'] == evidence.digest(package/'freeze.json'), 'New fit binds another source freeze')
        evidence.outputs(fit_receipt, directory)
        fit = base.read(directory/'fit.json')
        base.require(fit['cell'] == cell and fit['mode'] == mode and fit['seed_function'] == 'released fix_random_seed',
                     'Fit mode/seed initialization receipt differs')
        base.ordered_times(new_job['ended_utc'], fit_receipt['started_utc'], 'new freeze outer completion -> fresh fit')
    summary = evidence.native(package/'summary/receipt.json')
    command_is(evidence.job(summary['job']), SUMMARY_MODULE, 'summarize')
    return dict(status='PASSED', version=2, previous_freeze_sha256=evidence.digest(previous_path),
        score_numerical_failures=3, label_recording_failures=2, fresh_fits=6, previous_attempts_reused=False,
        selected_modes=modes, checked_before_result_arrays=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--job-name',required=True); parser.add_argument('--threads',type=int,choices=(2,),default=2)
    args=parser.parse_args(); job=base.own_job(args.job_name)
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False); evidence=base.Evidence()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(); source={}
    for name in ('audit.py','audit_checks.py','audit_PROTOCOL.md','audit_calibration_v2.py',
                 'audit_calibration_v2_checks.py','audit_recorder_checks.py','audit_calibration_v2_PROTOCOL.md'):
        path=Path(__file__).parent/name;relative=str(path.relative_to(ROOT));digest=evidence.digest(path)
        raw=subprocess.check_output(['git','show',f'{commit}:{relative}'],cwd=ROOT)
        base.require(hashlib.sha256(raw).hexdigest()==digest,'Commit independent v2 auditor before reading results')
        source[relative]=digest
    receipt=dict(status='RUNNING',scope='swat_independent_numeric_audit',module='calibration',job=job,
        version=2,started_utc=base.now(),source_commit=commit,source_sha256=source,threads=2,
        model_forward=False,new_training=False,metric_absolute_tolerance=base.ATOL,derived_float_ulp_allowance=8,
        threshold_and_decision_comparison='exact',versions={name:importlib.metadata.version(name) for name in ('numpy','scikit-learn','scipy')})
    base.write(out/'receipt.json',receipt)
    try:
        verified=recovery(args.package_dir,evidence)
        result=base.audit_calibration(args.package_dir.resolve(),evidence)
        for name,rows in result.pop('results').items():base.write_csv(out/f'{name}.csv',rows)
        notes=['Versioned recovery: three original released numerical failures and two recorder failures retained; all six selected fits initialize afresh.',
               *result['notes']]
        (out/'REVIEW.md').write_text('# Independent v2 recovery and saved-result audit\n\n'+'\n'.join('- '+value for value in notes)
            +'\n\nAI-assisted audit; human clean-checkout replay remains separate.\n')
        receipt.update(result,status='COMPLETED',independent_arithmetic_passed=True,recovery_verification=verified)
    except BaseException:
        receipt.update(status='FAILED',traceback=traceback.format_exc());raise
    finally:
        receipt.update(ended_utc=base.now(),inputs=[dict(path=path,sha256=digest) for path,digest in sorted(evidence.bound.items())],
            output_sha256={path.name:evidence.digest(path) for path in sorted(out.iterdir()) if path.is_file() and path.name!='receipt.json'})
        base.write(out/'receipt.json',receipt)
    print(__import__('json').dumps(dict(status='COMPLETED',receipt=str(out/'receipt.json'),sha256=evidence.digest(out/'receipt.json'),counts=receipt['counts'])))


if __name__=='__main__':main()
