"""Generate noisy partial Snell clouds. The exclusion uses only p,e."""
import numpy as np
from research.full18.realizability_2026_12_22.engine.fit import forward
from fractions import Fraction as Q


def sample(m,turn='.97'):
    """Return exact cloud, tolerance, supplied physical witness and duration."""
    x=list(map(Q,[Q(1-m,4),Q(1+m,4),Q(1,4),'.285','.305','.16',0,0,0,'1.545','1.545','1.52',182,9,'.0002','-.0001','.04','-.03']))
    T=4*Q(turn)
    y=forward(np.array(x,float),np.linspace(0,float(T),16385))
    assert np.isfinite(y).all()
    y+=np.random.default_rng(2026).uniform(-.01,.01,size=y.shape)
    z=np.unique(np.rint(y*50).astype('int64'),axis=0)
    p=[(Q(int(a),50),Q(int(b),50)) for a,b in z]
    return p,Q(1,4),x,T
