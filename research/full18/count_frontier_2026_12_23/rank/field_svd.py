"""Sufficient SVD exclusions for a calibrated finite unordered drawing.

Run with Python 3.11, no nonstandard packages. Uses integer grid arithmetic
and directed square-root rounding. No numerical SVD is trusted.
"""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import gzip
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from research.full18.window_inverse_2026_12_22 import convexity, extent
ARCHIVE = HERE.parents[1]/'direct_inverse_2026_12_22'/'field_replay'/'coordinates.json.gz'
S = 1 << 48


def require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def sqrt_bound(x, up):
    """A dyadic enclosure endpoint with denominator 2^48."""
    q = Q(x)
    k = isqrt((q.numerator*S*S)//q.denominator)
    return Q(k+int(up and k*k*q.denominator < q.numerator*S*S), S)


def moments(points):
    """Compute the centered weighted Gram statistics for uniform grid weights.

    The number of integer operations is linear. The input may include
    duplicates. Coordinates must be integers in a common unit.
    """
    n = len(points)
    if n == 0:
        raise ValueError('empty cloud')
    sx = sy = sxx = sxy = syy = 0
    for x,y in points:
        if type(x) is not int or type(y) is not int:
            raise ValueError('integer grid required')
        sx += x
        sy += y
        sxx += x*x
        sxy += x*y
        syy += y*y
    a,b,c = n*sxx-sx*sx, n*sxy-sx*sy, n*syy-sy*sy
    # The normalized Gram matrix is [[a,b],[b,c]] / n^2.
    disc = (a-c)**2+4*b*b
    small = max(Q(0),(a+c-sqrt_bound(disc,True))/(2*n*n))
    largest = 0
    nearest = None
    for x,y in points:
        d2 = (n*x-sx)**2+(n*y-sy)**2
        largest = max(largest,d2)
        nearest = d2 if nearest is None else min(nearest,d2)
    L,d = sqrt_bound(largest,True)/n,sqrt_bound(nearest,True)/n
    depth = max(Q(0), small/L-d) if L else Q(0)
    return dict(sigma2_squared_lower=small,trace=Q(a+c,n*n),
                max_center_distance_upper=L,min_center_distance_upper=d,
                depth_lower=depth)


def exclude(points,pitch_mm,error_mm):
    """Return a lower bound 1, 2, 3 or 4 (infeasible through three).

    A result <=3 never proves feasibility. Four uses the same radius
    inequality for three active wedges.
    """
    pitch,eps = Q(pitch_mm),Q(error_mm)
    if pitch<=0 or eps<0:
        raise ValueError('positive pitch and nonnegative tolerance required')
    stats = moments(points)
    lo = 1
    if pitch*stats['depth_lower'] > 2*eps:
        convexity.check()
        lo = 2
    for k in (1,2,3):
        if pitch*pitch*stats['trace'] > (extent.radius(k)+eps)**2:
            lo = max(lo,k+1)
    return lo


def audit():
    table = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    rows = []
    for key,item in sorted(table.items()):
        if '_' in key:
            continue
        grid = item['grid']
        pitch = Q(item['pitch'])
        R2 = Q(item['original_radius_squared'])
        x0,y0 = map(Q,item['origin'])
        require(R2==max((x0+x*pitch)**2+(y0+y*pitch)**2 for x,y in grid),'radius mismatch')
        R = sqrt_bound(R2,True)
        s = moments(grid)
        lower = exclude(grid,pitch,R/20)
        require(lower==2 and pitch*s['depth_lower'] > R/10,'insufficient depth')
        # Printed positive lower bounds are rounded DOWN.
        depth = 10**6 * s['depth_lower']*pitch//R
        sigma = 10**6 * sqrt_bound(s['sigma2_squared_lower'],False)*pitch//R
        rows.append((key,len(grid),f'{sigma/10**6:.6f}',f'{depth/10**6:.6f}',lower))
    require(len(rows)==12,'archive size')
    print('panel,points,normalized_sigma2_lower,normalized_depth_lower,minimum_count_lower_at_5pct')
    for r in rows:
        print(*r,sep=',')


if __name__=='__main__':
    audit()
