"""Independent normal-only reproduction of the NumPy EarlyStopping recorder bug.

The native class and v1 adapter are loaded unchanged. The sole local in-memory
fix wraps the selected expression with bool; it is not a production monkeypatch.
All tensors are tiny synthetic fixtures and all checkpoint files are temporary.
"""
import argparse
import __future__
import ast
from contextlib import nullcontext, redirect_stdout
import copy
import hashlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import calibration_run as v1

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_stopping():
    path = ROOT / 'CATCH/ts_benchmark/baselines/catch/utils/tools.py'
    spec = importlib.util.spec_from_file_location('_independent_native_stopping', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EarlyStopping


def fixed_adapter():
    tree = ast.parse(inspect.getsource(v1.training_adapter))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'selected' for t in node.targets):
            found.append(node)
    require(len(found) == 1, 'Recorder assignment changed; review the fixture')
    found[0].value = ast.Call(func=ast.Name(id='bool', ctx=ast.Load()), args=[found[0].value], keywords=[])
    namespace = dict(v1.__dict__)
    exec(compile(ast.fix_missing_locations(tree), '<independent-one-bool-repair>', 'exec', flags=__future__.annotations.compiler_flag, dont_inherit=True), namespace)
    return namespace['training_adapter']


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state().clone())


def equal_rng(left, right):
    require(left['python'] == right['python'], 'Python RNG differs')
    require(left['numpy'][0] == right['numpy'][0] and left['numpy'][2:] == right['numpy'][2:], 'NumPy RNG metadata differs')
    np.testing.assert_array_equal(left['numpy'][1], right['numpy'][1])
    require(torch.equal(left['torch'], right['torch']), 'Torch CPU RNG differs')


def equal_weights(left, right):
    require(set(left) == set(right), 'Tensor state keys differ')
    for key in left:
        require(torch.equal(left[key], right[key]), f'Tensor differs: {key}')


def run_case(adapter, dtype, losses):
    random.seed(8301); np.random.seed(8301); torch.manual_seed(8301)
    module = SimpleNamespace(EarlyStopping=native_stopping(), train_val_split=lambda *args: None)
    original_stopping = module.EarlyStopping
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.2), torch.nn.Linear(3, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    snapshots = []
    with tempfile.TemporaryDirectory(prefix='swat-recorder-independent-') as temporary:
        folder = Path(temporary)
        context = adapter(module, folder, [0, 2], [3, 5], 5) if adapter else nullcontext(None)
        with context as record:
            stopper = module.EarlyStopping(patience=2)
            error = None
            for epoch, value in enumerate(losses, 1):
                optimizer.zero_grad(set_to_none=True)
                data = torch.randn(4, 3)
                target = torch.randn(4, 1)
                loss = (model(data)-target).square().mean()
                loss.backward(); optimizer.step()
                # Explicit dtype probes: native float32 and wider NumPy float64.
                validation = float(value) if dtype is float else dtype(value)
                before = rng()
                try:
                    with redirect_stdout(io.StringIO()):
                        stopper(validation, model)
                except TypeError as exc:
                    error = dict(epoch=epoch, type=type(exc).__name__, message=str(exc))
                after = rng(); equal_rng(before, after)
                snapshots.append(dict(epoch=epoch, model=copy.deepcopy(model.state_dict()),
                    checkpoint=copy.deepcopy(stopper.check_point), rng=after,
                    counter=stopper.counter, early_stop=stopper.early_stop,
                    best_score=float(stopper.best_score), best_score_type=type(stopper.best_score).__name__,
                    validation_type=type(validation).__name__))
                if error or stopper.early_stop:
                    break
            history = copy.deepcopy(record['history']) if record else []
            lines = (folder/'validation.jsonl').read_text().splitlines() if (folder/'validation.jsonl').exists() else []
            saved = torch.load(folder/'best.pt', weights_only=True) if (folder/'best.pt').exists() else None
            best_epoch = record['best_epoch'] if record else None
        require(module.EarlyStopping is original_stopping, 'Adapter did not restore native class')
    return dict(snapshots=snapshots, history=history, lines=lines, saved=saved,
        best_epoch=best_epoch, error=error, optimizer=copy.deepcopy(optimizer.state_dict()))


def compare(left, right):
    require(len(left['snapshots']) == len(right['snapshots']), 'Epoch count differs')
    for a, b in zip(left['snapshots'], right['snapshots']):
        equal_weights(a['model'], b['model']); equal_weights(a['checkpoint'], b['checkpoint']); equal_rng(a['rng'], b['rng'])
        for key in ('counter', 'early_stop', 'best_score', 'best_score_type', 'validation_type'):
            require(a[key] == b[key], f'Native state differs: {key}')
    require(left['optimizer']['param_groups'] == right['optimizer']['param_groups'], 'Optimizer configuration differs')
    require(set(left['optimizer']['state']) == set(right['optimizer']['state']), 'Optimizer states differ')
    for key in left['optimizer']['state']:
        equal_weights(left['optimizer']['state'][key], right['optimizer']['state'][key])


def check():
    torch.set_num_threads(2)
    safe = fixed_adapter(); results = []
    # Every second NumPy scalar comparison returns np.bool_, including both
    # improving and worsening observations. Python floats are the safe control.
    for dtype in (float, np.float32, np.float64):
        for name, losses in [('improvement', [1., .5, .25]), ('tie', [1., 1., 1.]),
                             ('worse_to_stop', [1., 2., 3.])]:
            native = run_case(None, dtype, losses)
            old = run_case(v1.training_adapter, dtype, losses)
            repaired = run_case(safe, dtype, losses)
            compare(native, repaired)
            require(repaired['error'] is None and len(repaired['lines']) == 3, 'Repaired recording incomplete')
            expected_best = {'improvement': 3, 'tie': 3, 'worse_to_stop': 1}[name]
            require(repaired['best_epoch'] == expected_best, 'Last minimum or patience changed')
            require(all(type(row['selected']) is bool for row in repaired['history']), 'Non-JSON selected type remains')
            equal_weights(repaired['saved'], repaired['snapshots'][-1]['checkpoint'])
            if dtype is float:
                require(old['error'] is None, 'Python-float control unexpectedly failed')
                compare(old, repaired)
            else:
                require(old['error'] and old['error']['epoch'] == 2 and 'bool' in old['error']['message'], 'Missing exact NumPy second-epoch failure')
                require(type(old['history'][1]['selected']) is np.bool_, 'Wrong failing field')
                require(len(old['history']) == 2 and len(old['lines']) == 1, 'Exception write order differs')
                compare(old, run_case(None, dtype, losses[:2]))
                equal_weights(old['saved'], old['snapshots'][-1]['checkpoint'])
                require(old['best_epoch'] == (2 if name != 'worse_to_stop' else 1), 'Native best update did not precede serialization failure')
            results.append(dict(dtype=dtype.__name__, case=name, original_error=old['error'],
                original_complete_json_lines=len(old['lines']), repaired_complete_json_lines=len(repaired['lines']),
                repaired_best_epoch=expected_best, weights_optimizer_cpu_rng_and_selection_exact=True))
    # Execute the unchanged actual detect_validate method, isolated from the
    # full CATCH constructor, to verify the scalar at the real calling seam.
    catch_path = ROOT/'CATCH/ts_benchmark/baselines/catch/CATCH.py'
    tree = ast.parse(catch_path.read_text())
    method = next(n for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == 'CATCH'
                  for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'detect_validate')
    namespace = dict(np=np, torch=torch)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(catch_path), 'exec'), namespace)
    class TupleModel(torch.nn.Module):
        def forward(self, value):
            return value*.75, None, None
    owner = SimpleNamespace(config=SimpleNamespace(), model=TupleModel())
    with patch.object(torch.cuda, 'is_available', return_value=False):
        average = namespace['detect_validate'](owner, [(torch.ones(2,4,3), None)], torch.nn.MSELoss())
    require(type(average) is np.float32, 'Native validation scalar expectation changed')
    v2 = ROOT/'experiments/swat20261118/calibration_v2.py'
    production_v2 = None
    if v2.exists():
        from . import calibration_v2
        actual_adapter, patch_receipt = calibration_v2.recording_patch()
        before = inspect.getsource(v1.training_adapter)
        old = 'selected = self.best_score is None or -float(val_loss) >= self.best_score + self.delta'
        new = 'selected = bool(self.best_score is None or -float(val_loss) >= self.best_score + self.delta)'
        require(before.count(old) == 1, 'Independent seam changed')
        expected = before.replace(old, new)
        require(patch_receipt == dict(function='training_adapter', before=old, after=new,
                original_source_sha256=hashlib.sha256(before.encode()).hexdigest(),
                patched_source_sha256=hashlib.sha256(expected.encode()).hexdigest()), 'Wrong one-bool patch receipt')
        def code_identity(code):
            return (code.co_code, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
                    code.co_argcount, code.co_kwonlyargcount, code.co_posonlyargcount, code.co_flags,
                    tuple(code_identity(value) if inspect.iscode(value) else value for value in code.co_consts))
        require(code_identity(actual_adapter.__wrapped__.__code__) == code_identity(safe.__wrapped__.__code__),
                'Executed adapter bytecode differs beyond the independently constructed bool repair')
        for dtype in (np.float32, np.float64):
            compare(run_case(None, dtype, [1., .5, .5, .6, .7]),
                    run_case(actual_adapter, dtype, [1., .5, .5, .6, .7]))
        production_v2 = dict(sha256=digest(v2), exact_ast_delta='selected = bool(original expression)',
            five_epoch_tie_patience_weights_optimizer_rng_exact=True)
    return dict(status='PASSED', fixture=True, normal_synthetic_only=True, real_swat_values_read=False,
        models='tiny CPU Linear/Dropout fixture; original CATCH EarlyStopping and actual v1 adapter',
        native_validation_scalar=type(average).__name__, cases=results, production_v2=production_v2,
        limits='CPU fixture proves recorder equivalence, not cross-device training determinism or successful recovery of any failed fit.',
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),
            ROOT/'experiments/swat20261118/calibration_run.py', ROOT/'CATCH/ts_benchmark/baselines/catch/utils/tools.py', catch_path]},
        versions=dict(numpy=np.__version__, torch=torch.__version__))


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); require(not args.out.exists(),'Use a fresh evidence path')
    result=check(); args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'],cases=len(result['cases']),out=str(args.out))))


if __name__ == '__main__':
    main()
