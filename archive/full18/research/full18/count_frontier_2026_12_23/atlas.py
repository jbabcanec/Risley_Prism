"""Inputs and exact Snell proposal engine. No angles or ratios are read."""
import sys, json, gzip
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'direct_inverse_2026_12_22'/'field_replay'
sys.path.insert(0,str(HERE.parents[2]))
from research.full18.realizability_2026_12_22.engine import fit

def read(tag):
    a=json.loads(gzip.decompress((OLD/'coordinates.json.gz').read_bytes()))[tag]
    h=F(a['pitch'])
    ox,oy=map(F,a['origin'])
    cloud=[(ox+h*i,oy+h*j) for i,j in a['grid']]
    return cloud,h,F(a['original_radius_squared'])

def xy(z):
    return np.stack([z.real,z.imag],axis=-1)

def cc(z):
    return z[...,0]+1j*z[...,1]

def trace(x,t,pitch):
    return cc(fit.forward(x,t))/pitch
