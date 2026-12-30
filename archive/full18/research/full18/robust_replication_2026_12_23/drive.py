"""Compile and audit closed, forward-only, three-prism controls in the 8 mm disk.

Use as a script from this directory. All drive values in the receipt are
integer half-angle offsets in units of 1e-12. A drive runs at mean 1 turn/s.
Only the proposal and preview functions require NumPy.
"""
import argparse
import json
from fractions import Fraction as F
from math import factorial
from pathlib import Path

from certificate import Interval, I, S, norm, check
from optics import BASE, B, spot
from planner import rational, schedule, targets

DEN = 10**12

def compile_drive(points,epsilon,reserve,limit=200000):
    import numpy as np
    n,steps,K = schedule(points,epsilon,reserve)
    if limit is not None and K>limit:
        raise ValueError(f"{K} knots needed, exceeding the requested work limit {limit}")
    X = np.array(list(targets(steps)),dtype=float)
    s = (np.arange(K)%n)*(2*np.pi/n)
    c,d = np.cos(s),np.sin(s)
    tx,ty = c*X[:,0]+d*X[:,1],c*X[:,1]-d*X[:,0]
    a,b = np.zeros(K),np.zeros(K)
    J = np.array(B,dtype=float)
    for _ in range(43):
        x,y = spot(a,b,np.sqrt,float,lambda *_:None)
        x,y = x-tx,y-ty
        a = np.clip(a-J[0,0]*x-J[0,1]*y,-.1,.1)
        b = np.clip(b-J[1,0]*x-J[1,1]*y,-.1,.1)
    ctrl = np.rint(np.stack((a,b),axis=1)*DEN).astype(np.int64).tolist()
    program = dict(format="snell-balanced-8mm-v1",per_turn=n,reserve_mm=str(rational(reserve)),z=ctrl)
    verify(points,epsilon,reserve,program)
    return program

def angle_table(n):
    # Bounds from the alternating series for Machin's identity.
    def atan_inv(k):
        p = sum(F((-1)**j,(2*j+1)*k**(2*j+1)) for j in range(18))
        return I(p,p+F(1,37*k**37))
    tau = 32*atan_inv(5)-8*atan_inv(239)
    assert 6280*S < 1000*tau.l and 1000*tau.h < 6284*S
    coefs = [I(F((-1)**(j//2),factorial(j))) for j in range(26)]
    # Reduce to [0,pi/2]. Both Taylor remainders are < 1/S.
    assert F(1571,1000)**25*S < factorial(25)
    assert F(1571,1000)**26*S < factorial(26)
    table = []
    for j in range(n):
        quadrant,r = divmod(4*j,n)
        x = tau*I(F(r,4*n))
        xx = x*x
        c,d = coefs[24],coefs[25]
        for k in range(22,-1,-2):
            c,d = coefs[k]+xx*c,coefs[k+1]+xx*d
        c,d = c+Interval(-1,1),x*d+Interval(-1,1)
        table.append(((c,d),(-d,c),(-c,-d),(d,-c))[quadrant])
    return table

def verify(points,epsilon,reserve,program):
    """Replay without NumPy or trusting the optimizer. Raise on failure."""
    if not __debug__:
        raise RuntimeError("The verifier requires enabled assertions")
    check()
    n,steps,K = schedule(points,epsilon,reserve)
    r = rational(reserve)
    z = program['z']
    assert program==dict(format="snell-balanced-8mm-v1",per_turn=n,reserve_mm=str(r),z=z)
    assert type(program['per_turn']) is int and type(z) is list and len(z)==K
    assert all(type(pair) is list and len(pair)==2 and
               all(type(v) is int and 10*abs(v)<=DEN for v in pair) for pair in z)
    assert K%n==0 and K>0 and n*n*r>=256
    tab = angle_table(n)
    peak = err = 0
    for j,(x,y) in enumerate(targets(steps)):
        a,b = z[j]
        da,db = a-z[j-1][0],b-z[j-1][1]
        peak = max(peak,abs(da),abs(db),abs(da+db))
        c,d = tab[j%n]
        u,v = spot(I(F(a,DEN)),I(F(b,DEN)),Interval.sqrt,I,lambda *_:None)
        err = max(err,norm(u-c*I(x)-d*I(y),v-c*I(y)+d*I(x)))
    # <=0.1 per radian in each z. Use a lower bound on 2pi in the denominator.
    assert 10*peak*n*1000 <= 6280*DEN
    assert 8*err<=r*S
    interp = F(38,8)*(F(6284,1000)/n)**2
    smooth = 27*min(F(3,n),r/216)
    assert interp<=3*r/4 and smooth<=r/8
    bound = F(err,S)+interp+smooth
    assert bound<=r
    return dict(turns=K//n,knots=K,geometric_allowance_mm=str(rational(epsilon)),
                added_error_mm=str(bound),total_upper_mm=str(rational(epsilon)+bound),
                max_fractional_speed_change=str(F(2*peak*n*1000,6280*DEN)))

def angles(program,time_s):
    """Numerical evaluation of the C² interpolant, unwrapped angles in radians."""
    import numpy as np
    if program["format"]!="snell-balanced-8mm-v1":
        raise ValueError("unexpected optical design")
    z = np.array(program['z'],dtype=float)/DEN
    n = program['per_turn']
    w = min(3/n,float(rational(program['reserve_mm']))/216)
    t = np.asarray(time_s,dtype=float)
    s = 2*np.pi*t
    h = 2*np.pi/n
    j = np.floor(n*t+.5).astype(np.int64)
    u = (n*t-j)*h
    k = j%len(z)
    left,right = (z[k]-z[k-1])/h,(z[(k+1)%len(z)]-z[k])/h
    # Replace the positive part locally by its convolution with 15(1-x²)²/16.
    v = np.minimum(np.abs(u)/w,1.)
    correction = w*(1-v)**4*(5+4*v+v*v)/32
    hinge = np.maximum(u,0)+correction
    dev = z[k]+u[...,None]*left+hinge[...,None]*(right-left)
    base = 2*np.arctan(np.asarray(BASE,dtype=float))
    return np.concatenate((s[...,None]+base+2*np.arctan(dev),s[...,None]-2*np.arctan(dev.sum(axis=-1,keepdims=True))),axis=-1)

if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input",type=Path,help="JSON with points_mm, epsilon_mm, reserve_mm")
    cli.add_argument("drive",type=Path)
    cli.add_argument("--replay",action="store_true")
    cli.add_argument("--limit",type=int,default=200000)
    a = cli.parse_args()
    f = json.loads(a.input.read_text(),parse_float=str)
    args = (f["points_mm"],f["epsilon_mm"],f["reserve_mm"])
    if a.replay:
        data = json.loads(a.drive.read_text())
    else:
        data = compile_drive(*args,limit=a.limit)
        a.drive.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(json.dumps(verify(*args,data),indent=2))
