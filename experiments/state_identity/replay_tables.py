"""Rebuild tables/figures from the distributed package in an independent directory."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'results/state-identity-package-v1/a40-state-identity'
OUT = ROOT / 'results/state-identity-replay-v1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    project = OUT / 'project'
    project.mkdir()
    for prefix in ('source', 'prepared_inputs'):
        shutil.copytree(BUNDLE / prefix, project, dirs_exist_ok=True)
    shutil.copytree(BUNDLE / 'results', project / 'results', dirs_exist_ok=True)
    result = project / 'results/state_identity/summary-v1'
    expected = result.with_name('expected-summary-v1')
    result.rename(expected)
    for name in ('analyze.py', 'figures.py', 'figures_extra.py'):
        subprocess.run([sys.executable, str(project / 'experiments/state_identity' / name)],
                       cwd=project, check=True)
    products = sorted(expected.glob('*.csv')) + [expected / name for name in
        ('decision.json', 'checks.json', 'threshold_diagnosis.json', 'RESULTS.md')]
    checks = []
    for original in products:
        actual = result / original.name
        assert sha(actual) == sha(original), original.name
        checks.append(dict(file=original.name, sha256=sha(actual), byte_identical=True))
    plots = sorted(result.rglob('*.png'))
    for plot in plots:
        assert sha(plot) == sha(expected / plot.relative_to(result)), plot.name
    report = dict(status='COMPLETED', project=str(project), checks=checks,
        identical_png_figures=len(plots), model_fits=0, model_forwards=0,
        new_attack_or_train4_access=False, training_arrays_required=False,
        independent_raw_data_retraining=False, elapsed_seconds=time.perf_counter()-started)
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
