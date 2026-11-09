"""Unchanged A2 data law, adding globally negative coupling by exact sign flip."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('closeout_frozen_a2',ROOT/'experiments/relation_cancellation/data.py')
ORIGINAL=importlib.util.module_from_spec(spec);spec.loader.exec_module(ORIGINAL)
SETTINGS=json.loads((HERE/'config.json').read_text())
CONFIG={**ORIGINAL.CONFIG,'conditions':SETTINGS['condition_signs'],
        'split_offsets':SETTINGS['neural']['split_offsets'],'split_sizes':SETTINGS['neural']['split_sizes']}
bins=ORIGINAL.bins
alter=ORIGINAL.alter


def make_normal(seed,count,condition):
    assert condition in CONFIG['conditions']
    x=ORIGINAL.make_normal(seed,count,'opposing' if condition=='mixed' else 'stationary')
    if condition=='negative':x[:,:,1]*=-1
    return x


def known_score(x,condition):
    z=np.fft.rfft(x,axis=1,norm='ortho')
    return np.concatenate([np.abs(z[:,bins(band),1]-sign*z[:,bins(band),0])**2
        for band,sign in zip(CONFIG['bands'],CONFIG['conditions'][condition])],axis=1).mean(1)


def population_covariances(condition):
    variance=CONFIG['length']/(2*sum(len(bins(band)) for band in CONFIG['bands']))
    covariance=variance/(1+CONFIG['noise_sd']**2)
    matrices=[]
    for sign in CONFIG['conditions'][condition]:
        matrix=np.eye(4)*variance;matrix[0,1]=matrix[1,0]=sign*covariance;matrices.append(matrix)
    return np.stack(matrices)
