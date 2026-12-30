"""Independent synthetic unordered point clouds for blind wedge-count tests.

Only points and epsilon are solver inputs. Identifiers are for bookkeeping.
Hidden labels and hardware are for scoring after all predictions are fixed.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import gcd, isqrt
import numpy as np


SEED = 2026122259
N = 2304
PERIOD = 8
EPSILON = "0.10"


def _profiles():
    rng = np.random.default_rng(SEED)
    records = []
    for n in (1, 2, 3):
        pool = [k for k in combinations(range(1,6), n) if gcd(*k)==1]
        if n == 1:
            pool *= 4
        rng.shuffle(pool)
        for i, k in enumerate(pool[:4]):
            magnitudes = rng.permutation(k)
            signs = np.ones(n, int)*int(rng.choice([-1,1]))
            if n > 1 and i:
                signs[int(rng.integers(0,n))] *= -1
            turns = (magnitudes*signs).tolist()
            slopes = (rng.integers(350,1151,n)/10000).tolist()
            phases = (rng.integers(-50000,50000,n)/100000).tolist()
            records.append((turns, slopes, phases, i, "regular"))
    for index in rng.permutation(len(records)):
        yield records[index]


def _controls():
    yield [1,1], [.070,.055], [.19,.19], 1, "co-rotating pair"
    yield [-1,-1,-1], [.063,.042,.047], [-.28]*3, 2, "co-rotating triple"
    yield [2,-3,5], [.056,.089,.042], [.21]*3, 0, "shared reflection axis"
    yield [-2,3,1], [.075,.067,.0003], [.16,-.21,.28], 3, "weak final wedge"


def _hardware(turns, slopes, phases):
    n = len(turns)
    zeros = [0.]*(3-n)
    return ([k/PERIOD for k in turns]+zeros + slopes+zeros + phases+zeros
            + [1.5]*n+[1.]*(3-n) + [45.,4.,0.,0.,0.,0.])


def _require(valid):
    if not np.all(valid):
        raise ArithmeticError("failed physical traversal check")


def _forward(x,t):
    """3D unit-vector refraction and ray/plane intersection, independent of fitting."""
    p = np.zeros((len(t),3))
    d = p.copy()
    d[:,2] = 1
    z = 0.
    for j in range(3):
        n = x[9+j]
        # Horizontal entrance, followed by a tilted exit through (0,0,z+3).
        d[:,:2] /= n
        h2 = 1-(d[:,:2]**2).sum(axis=1)
        _require(h2>0)
        d[:,2] = np.sqrt(h2)
        angle = 2*np.pi*(x[6+j]+t*x[j])
        r = x[3+j]
        normal = np.column_stack((-r*np.cos(angle),-r*np.sin(angle),np.ones_like(t)))
        normal /= np.sqrt(1+r*r)
        inc = (normal*d).sum(axis=1)
        _require(inc>0)
        length = ((np.array([0.,0.,z+3])-p)*normal).sum(axis=1)/inc
        _require(length>0)
        p += d*length[:,None]
        # Tangential momentum conservation at the glass/air interface.
        tangent = n*(d-inc[:,None]*normal)
        h2 = 1-(tangent**2).sum(axis=1)
        _require(h2>0)
        d = tangent+np.sqrt(h2)[:,None]*normal
        _require(d[:,2]>0)
        z += 3 + (x[12] if j==2 else x[13])
        air = (z-p[:,2])/d[:,2]
        _require(air>0)
        p += d*air[:,None]
    return p[:,:2]


def _make(profile, seed):
    turns,slopes,phases,level,kind = profile
    x = _hardware(turns,slopes,phases)
    rng = np.random.default_rng(seed)
    # One turn interval is divided into N cells. Jitter is an integer
    # number of 1/10000-cell increments, with the first sample pinned.
    j = (0,600,1000,1200)[level]
    ticks = np.arange(N)*10000+rng.integers(-j,j+1,N)
    ticks[0] = 0
    t = ticks*(PERIOD/(10000*N))
    clean = _forward(x,t)
    radius = (0.,.0025,.005,.008)[level]
    angle = rng.uniform(0.,2*np.pi,N)
    noise = (radius*np.sqrt(rng.random(N)))[:,None]*np.column_stack(
        (np.cos(angle),np.sin(angle)))
    coords = np.rint(10000*(clean+noise)).astype(np.int64)
    truth = dict(count=len(turns), turns=turns, hardware=x, period=PERIOD,
                 noise_radius_mm=radius, jitter_cell=j/10000, kind=kind)
    return coords,rng.permutation(N),truth,ticks


def _generate(profiles, offset):
    for index,profile in enumerate(profiles,1):
        coords,order,truth,_ = _make(profile,SEED+offset+index)
        yield f"p{offset+index:03d}", coords[order]/10000, EPSILON, truth


def cases():
    """Twelve regular (neutral ID, unordered points, epsilon, hidden truth) tuples."""
    yield from _generate(_profiles(),0)


def controls():
    """Four structured ambiguities. Keep their scores separate from regular cases."""
    yield from _generate(_controls(),100)


def audit():
    """Bound both directed errors for every generator, including between samples.

    This checks the data construction with hidden correspondences. It is
    independent of any subsequent inference, and is unnecessary for fitting.
    """
    from research.full18.geometric_2026_12_22 import pathproof
    worst,checked = Q(0),0
    for offset,profiles in ((0,_profiles()),(100,_controls())):
        for index,profile in enumerate(profiles,1):
            coords,_,truth,ticks = _make(profile,SEED+offset+index)
            pts = [(Q(int(a),10000),Q(int(b),10000)) for a,b in coords]
            pts.append(pts[0])
            times = [Q(int(t)*PERIOD,10000*N) for t in ticks]+[Q(PERIOD)]
            cert = pathproof.certify(truth["hardware"], times, pts, ".009",
                                     metric="euclidean")
            if not cert:
                raise ArithmeticError("continuous data audit failed")
            err = Q(cert["upper_mm"])
            # Add half of the longest chord. Round its length up before
            # converting coordinate ticks to millimetres.
            d = np.diff(coords,axis=0,append=coords[:1])
            longest2 = int((d*d).sum(axis=1).max())
            upper = err+Q(isqrt(longest2-1)+1,20000)
            if upper > Q(6,100):
                raise ArithmeticError("failed 60 micrometre data audit")
            worst = max(worst,upper)
            checked += 1
    return checked, worst


if __name__=="__main__":
    n,upper = audit()
    print(n, "curves passed. Maximum Hausdorff bound in mm", upper)
