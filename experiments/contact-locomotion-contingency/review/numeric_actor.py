"""Numeric deterministic41->256->256->6 tanh mean actor and affine export."""
from pathlib import Path
import numpy as np

KEYS=('W1','b1','W2','b2','W3','b3')
SHAPES=((256,41),(256,),(256,256),(256,),(6,256),(6,))


class NumericActor:
    def __init__(self,path):
        with np.load(Path(path),allow_pickle=False) as z:
            if set(z.files)!=set(KEYS):raise ValueError('Exactly six numeric arrays required')
            self.weights={}
            for key,shape in zip(KEYS,SHAPES):
                value=z[key]
                if value.shape!=shape or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('Invalid numeric actor tensor')
                self.weights[key]=value.astype(np.float64)

    def __call__(self,observation):
        value=np.asarray(observation,dtype=np.float64)
        if value.shape[-1]!=41:raise ValueError('Expected41raw observable inputs')
        for i in (1,2,3):value=np.tanh(value@self.weights[f'W{i}'].T+self.weights[f'b{i}'])
        return value


def affine_normalizer(normalizer):
    mean=np.asarray(normalizer.mean,dtype=np.float64).copy()
    std=np.maximum(np.asarray(normalizer.std,dtype=np.float64),.1)
    # Terrain, goal, clock, flags and dwell retain public physical units.
    mean[27:]=0.;std[27:]=1.
    if mean.shape!=(41,) or std.shape!=(41,):raise ValueError('Unexpected normalizer dimension')
    return mean,std


def export_mean(path,normalizer,policy):
    dense=policy['params']
    if set(dense)!={'hidden_0','hidden_1','hidden_2'}:raise ValueError('Expected exactly two tanh hidden layers')
    first=dense['hidden_0'];second=dense['hidden_1'];last=dense['hidden_2']
    mean,std=affine_normalizer(normalizer)
    kernel=np.asarray(first['kernel'],dtype=np.float64)
    if kernel.shape!=(41,256) or np.asarray(last['kernel']).shape!=(256,12):raise ValueError('Unexpected Gaussian policy shape')
    weights={'W1':(kernel/std[:,None]).T,
       'b1':np.asarray(first['bias'],np.float64)-(mean/std)@kernel,
       'W2':np.asarray(second['kernel'],np.float64).T,'b2':np.asarray(second['bias'],np.float64),
       'W3':np.asarray(last['kernel'],np.float64)[:,:6].T,'b3':np.asarray(last['bias'],np.float64)[:6]}
    weights={key:value.astype(np.float32) for key,value in weights.items()}
    np.savez_compressed(path,**weights)
    return weights
