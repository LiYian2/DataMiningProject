"""Subsecond descriptive scan of saved arrays; no fitting or model execution.

Run locally: python experiments/triage/describe_saved_drift.py /path/to/catch-triage
This companion does not modify either completed experiment package.
"""
import argparse
import time
from triage_core import *

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('results',type=Path)
    root=parser.parse_args().results
    out=root/'drift-companion';out.mkdir(exist_ok=False)
    began=time.perf_counter()
    files=['cpu-v2/train4_loo_residuals.npy','cpu-v2/train4_inputs.npy',
           'diagnosis-v1/all_target_drift.csv']
    hashes={name:sha(root/name) for name in files}
    e=np.load(root/files[0],mmap_mode='r');x=np.load(root/files[1],mmap_mode='r')
    columns=pd.read_csv(root/files[2],float_precision='round_trip')
    rows=[];edges=np.linspace(0,len(e),9,dtype=int)
    for block,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        for j,column in columns.iterrows():
            error=e[a:b,j];measured=x[a:b,j].astype(np.float64)*column.fit_scale_original_units+column.fit_mean_original_units
            prediction=measured-error*column.fit_scale_original_units
            mse=float(np.square(error).mean());assert mse>0
            assert np.isclose(mse,error.mean()**2+error.var(),rtol=1e-10,atol=1e-12)
            rows.append(dict(block=block,target=column.target,start=int(a),end=int(b),
                observed_mean=float(measured.mean()),predicted_mean=float(prediction.mean()),
                bias_original_units=float(error.mean()*column.fit_scale_original_units),
                mse_fit_sd=mse,bias2_fraction=float(error.mean()**2/mse)))
    path=out/'all_targets_eight_blocks.csv';pd.DataFrame(rows).to_csv(path,index=False)
    write(out/'manifest.json',dict(source_sha256=sha(__file__),input_sha256=hashes,
        output_sha256={path.name:sha(path)},rows=len(rows),seconds=time.perf_counter()-began,
        executor='local lightweight saved-array description',new_model_execution=False))
