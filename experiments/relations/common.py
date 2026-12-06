"""Data contract for paired controller-context experiments."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONTEXT = ROOT/'experiments/context'
sys.path.insert(0,str(CONTEXT))
from audit_normal import read_features, write_json
from tracking_common import normal_record, sha

DATA = ROOT/'results/relations/normal-data-2021'
SPLITS = {'fit':(0,196608),'validation':(198656,231424),'calibration':(233472,266240)}
MODES = ['existing','real','duplicate','noise']
WIDTH = 2048


def paired_normal(record):
    assert record in (1,2,3)
    hai=normal_record(record)
    end=read_features(ROOT/f'dataset/haiend-23.05/end-train{record}.csv',225)
    assert hai.index.isin(end.index).all()
    extra=end.index.difference(hai.index)
    assert ((extra<hai.index[0])|(extra>hai.index[-1])).all()
    return hai,end.loc[hai.index]


def load_arrays():
    assert json.loads((DATA/'status.json').read_text())['status']=='COMPLETED'
    return ({i:np.load(DATA/f'train{i}_real.npy',mmap_mode='r') for i in (1,2,3)},
            {i:np.load(DATA/f'train{i}_noise.npy',mmap_mode='r') for i in (1,2,3)})


def inputs(real, noise, mode, record, indices):
    x=np.array(real[record][indices],dtype=np.float32,order='C',copy=True)
    if mode=='existing': x[...,29:]=0
    elif mode=='duplicate': x[...,29:]=x[...,np.arange(21)%15]
    elif mode=='noise': x[...,29:]=noise[record][indices]
    elif mode!='real': raise ValueError(mode)
    assert x.shape[-1]==50 and np.isfinite(x).all()
    return x


def period_segments(real):
    for role in ['validation','calibration']:
        for record in (1,2):
            a,b=SPLITS[role]
            yield f'{role}{record}',record,a,b
    yield 'train3',3,0,len(real[3])//WIDTH*WIDTH
