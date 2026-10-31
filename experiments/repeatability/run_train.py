"""Two predeclared matched cells; failures and partial products are preserved."""
import argparse
import json
import os
import signal
import subprocess
import time
import traceback

from adapter import (OUT, NEW_SEEDS, FREEZE, ROOT, cf, torch, snapshot, preflight,
                     training_bindings, finalize_cell_metadata, verify_pair, cell_folder, verify)


def on_timeout(signum, frame):
    # Raise once so the historical trainer can serialize its model/optimizer/batch.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise TimeoutError('Frozen job wall-clock budget reached; no retry or shortened training.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=NEW_SEEDS, required=True)
    parser.add_argument('--pair', choices=('frequency', 'shared'), required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, on_timeout)
    out = OUT / f'seed-{args.seed}-{args.pair}-v1'
    out.mkdir(parents=True, exist_ok=False)
    begin, phase = time.perf_counter(), 'source_and_input_integrity'
    cf.write_json(out / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
    active_cell = None
    try:
        frozen = json.loads(FREEZE.read_text())
        verify(frozen)
        inventory = snapshot(out, frozen)
        cf.check_prospective_freeze()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        assert torch.cuda.is_available() and 'A40' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        data, _ = cf.load_cache()
        phase = 'four_cell_seed_and_rng_preflight'
        digest = preflight(out / 'preflight', data, args.seed, inventory)
        completed = []
        for cell in (f'{args.pair}-real', f'{args.pair}-copy'):
            phase = f'train_{cell}'
            folder = cell_folder(args.seed, cell)
            folder.mkdir(parents=True, exist_ok=False)
            active_cell = folder
            cf.write_json(active_cell / 'status.json', {'status': 'RUNNING', 'job_id': os.environ.get('SLURM_JOB_ID')})
            snapshot(active_cell, frozen)
            rng_rows = []
            try:
                with training_bindings(args.seed, out / 'preflight', digest, rng_rows):
                    cf.train_cell(active_cell, cell, data, inventory)
                finalize_cell_metadata(active_cell, args.seed, rng_rows)
            finally:
                # Save even an incomplete RNG trace if numerical failure or timeout occurs.
                cf.write_json(active_cell / 'training_rng_trace.json', rng_rows)
            cf.write_json(active_cell / 'status.json', {'status': 'COMPLETED', 'job_id': os.environ.get('SLURM_JOB_ID')})
            completed.append(active_cell)
            active_cell = None
        phase = 'paired_integrity_audit'
        pairing = verify_pair(completed)
        verify(frozen, include_inputs=False)
        cf.write_json(out / 'manifest.json', {'training_seed': args.seed, 'pair': args.pair,
            'cells': [folder.name.removesuffix('-v1') for folder in completed], 'pairing': pairing,
            'evaluation_rng_base': 2021, 'elapsed_seconds': time.perf_counter() - begin,
            'gpu': torch.cuda.get_device_name(0), 'job_id': os.environ.get('SLURM_JOB_ID'),
            'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'train4_used': False, 'attack_data_parsed': False})
        cf.write_json(out / 'status.json', {'status': 'COMPLETED'})
    except Exception:
        failed = {'status': 'FAILED', 'phase': phase, 'traceback': traceback.format_exc(),
                  'elapsed_seconds': time.perf_counter() - begin, 'no_automatic_retry': True}
        cf.write_json(out / 'status.json', failed)
        if active_cell is not None:
            cf.write_json(active_cell / 'status.json', failed)
        raise


if __name__ == '__main__':
    main()
