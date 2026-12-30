"""General registered drawing input, with certified minimum or honest bounds.

Input JSON: {"points_mm":[[x,y],...], "epsilon_mm":"0.1"}.
Decimals and fractions are accepted. The optical model permits stationary
witnesses and individually programmed signed motion bounded by 20% of mean.
"""
import json
import sys
import argparse
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import numpy as np
from certify import HERE,require,exclude,upper
from program import plan_points
from boundary import diameter
from research.full18.window_inverse_2026_12_22 import extent, hull
from research.full18.robust_replication_2026_12_23 import planner

def cloud(points,t):
    P=sorted({(F(str(a)),F(str(b))) for a,b in points})
    e=F(str(t))
    if not P or e<0:raise ValueError('need nonempty cloud and nonnegative error')
    D=lcm(*(x.denominator for pair in P for x in pair))
    grid=[(int(a*D),int(b*D)) for a,b in P]
    return P,e,dict(pitch=str(F(1,D)),origin=[0,0],grid=grid)

def lower(P,e,item):
    # The depth bound and hull inequalities apply to every motion law.
    if planner.tour(P,e) is None:return 4,'disconnected'
    k=exclude(item['grid'],item['pitch'],e)
    kind='moments' if k>1 else 'positive count convention'
    if k<3 and diameter.exclude(P,e):
        k,kind=3,'diameter'
    if k==1 and hull.exclude(P,e):
        k,kind=2,'convexity'
    return k,kind

def evaluate(P,e,item,witness):
    k,kind=lower(P,e,item)
    bound=dict(lower=k,reason=kind,tolerance_mm=str(e),witness=witness)
    high=4
    if witness is not None:
        if witness['kind']=='stationary':
            require(extent.check_stationary(P,e,witness['proof']),'stationary mismatch')
            high=1
        elif witness['kind']=='pair':
            a,b,pad=upper(item,witness['drive'])
            require(max(a,b)<=e,'scan exceeds allowance')
            bound['upper_mm']=str(max(a,b))
            high=2
        elif witness['kind']=='triple':
            sys.path.insert(0,str(HERE.parent/'robust_replication_2026_12_23'))
            import drive
            audit=drive.verify(P,e*2/3,e/3,witness['drive'])
            cap=F(audit['total_upper_mm'])
            require(cap<=e,'triple exceeds allowance')
            bound['upper_mm']=str(cap)
            high=3
        else:raise ValueError('unknown witness')
    require(k<=high,'conflicting proofs')
    bound.update(upper=high,status='NO' if k==4 else 'MINIMUM' if k==high else 'UNRESOLVED')
    return bound

def decide(points,t,*,ticks=(2048,4096),triple_limit=40000):
    P,e,item=cloud(points,t)
    k,_=lower(P,e,item)
    def answer(w=None):return evaluate(P,e,item,w)
    if k==4:return answer()
    if k==1:
        w=extent.stationary(P,e)
        if w:return answer(dict(kind='stationary',proof=w))
    if k<=2:
        for n in ticks:
            if type(n) is not int or n<=0:raise ValueError('invalid grid')
            if 98.304/n>=float(e):continue
            pitch=max(float(e)/10,max(float(abs(x)) for p in P for x in p)/1200)
            try:
                control=plan_points(P,pitch,e,n)
            except ValueError:
                continue
            a,b,_=upper(item,control)
            if max(a,b)<=e:
                return answer(dict(kind='pair',drive=control))
    if triple_limit and e and all(a*a+b*b<=64 for a,b in P) and planner.tour(P,2*e/3):
        sys.path.insert(0,str(HERE.parent/'robust_replication_2026_12_23'))
        import drive
        try:
            z=drive.compile_drive(P,2*e/3,e/3,limit=triple_limit)
        except ValueError:
            return answer()
        return answer(dict(kind='triple',drive=z))
    return answer()

def verify(points,t,receipt):
    try:
        P,e,item=cloud(points,t)
        result=evaluate(P,e,item,receipt['witness'])
        return json.dumps(result,sort_keys=True)==json.dumps(receipt,sort_keys=True)
    except (AssertionError,ArithmeticError,KeyError,ValueError,IndexError,TypeError):
        return False

def motor_turns(cmd,carrier_turns,width=.5):
    """Two unwrapped reference angles in turns, smoothed on a periodic lift."""
    require(0<width<=.5,'kernel radius')
    t=np.asarray(carrier_turns,dtype=float)
    n=cmd['N']
    z=np.asarray(cmd['offsets'],dtype=float)
    raw=np.floor(n*t+.5).astype(np.int64)
    x=n*t-raw
    i=raw%len(z)
    m=z[i]-z[i-1]
    jump=z[(i+1)%len(z)]-z[i]-m
    v=np.minimum(1,np.abs(x)/width)
    hinge=np.maximum(0,x)+width*(1-v)**4*(5+4*v+v*v)/32
    u=(z[i]+m*x+jump*hinge)/(5*n)
    return np.stack((t-.25+u,t+.25-u),axis=-1)

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('input',type=Path)
    args.add_argument('result',type=Path)
    args.add_argument('--verify',action='store_true')
    opt=args.parse_args()
    f=json.loads(opt.input.read_text(),parse_float=str)
    P,t=f['points_mm'],f['epsilon_mm']
    r=json.loads(opt.result.read_text()) if opt.verify else decide(P,t)
    require(verify(P,t,r),'invalid result')
    if not opt.verify:opt.result.write_text(json.dumps(r,separators=(',',':'))+'\n')
    print({k:v for k,v in r.items() if k!='witness'})
