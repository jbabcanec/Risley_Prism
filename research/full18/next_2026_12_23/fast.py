"""Original exact certificate with a common integer denominator for grid points."""
from math import lcm
import numpy as np
import certify as c

def lattice(item):
    h=c.F(item['pitch'])
    a,b=map(c.F,item['origin'])
    d=lcm(a.denominator,b.denominator,h.denominator)
    i,j,k=int(a*d),int(b*d),int(h*d)
    return [(i+k*x,j+k*y) for x,y in item['grid']],d

def verify(tag,item,cmd):
    p,d=lattice(item)
    h=c.F(item['pitch'])
    r2=c.F(item['original_radius_squared'])
    c.require(max(x*x+y*y for x,y in p)*r2.denominator==d*d*r2.numerator,'radius')
    lo,hi=c.sqrt_bound(r2,False),c.sqrt_bound(r2,True)
    k=c.exclude(item['grid'],h,hi/20)
    c.require(k==2,'one wedge')
    depth=c.moments(item['grid'])['depth_lower']*h
    c.require(depth>hi/10,'margin')
    u=cmd['anchor']
    c.require(type(u) is int and -1<=u<len(p),'registration')
    a,b=p[u] if u>=0 else (0,0)
    def trunc(v):
        return (v*c.S//d if v>=0 else -((-v)*c.S//d))
    pixels=[(trunc(x-a),trunc(y-b)) for x,y in p]
    spot,pad=c.enclose(cmd)
    pq=c.F(c.cover(pixels,spot)+pad+2,c.S)
    qp=c.F(c.cover(spot,pixels)+pad+2,c.S)
    e=max(pq,qp)
    c.require(400*e*e<=r2,'scan exceeds 5%')
    def pct(x):
        return f'{-(-x*1000000//lo)/10000:.4f}'
    return dict(panel=tag,points=len(p),minimum=k,mean_turns=len(cmd['offsets'])//cmd['N'],
                shift_anchor=u,knots=len(cmd['offsets']),depth_pct_lower=f'{(depth*1000000//hi)/10000:.4f}',
                target_to_scan_pct_upper=pct(pq),scan_to_target_pct_upper=pct(qp),
                total_pct_upper=pct(e),upper_mm=str(e),pad_mm=str(c.F(pad,c.S)))

def proposal(item):
    p,d=lattice(item)
    return np.array(p,float)/d
