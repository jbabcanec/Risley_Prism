"""Two active wedge count verifier. Independent of the angular grid planner.

Floating nearest-neighbor indices are witnesses only. Every score decision uses
integer distances and outward bounds. No observed point can be dropped.
"""
import csv
import gzip
import hashlib
import json
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from research.full18.realizability_2026_12_22.engine.bounds import Rays,arithmetic,in_prior
from rank.field_svd import moments,exclude,sqrt_bound,ARCHIVE,require

C=arithmetic(80)
S=C.S
X=list(map(F,[0,1,1,0,'.30','.32222',0,'-.25','.25',1,'1.55','1.55',200,4,0,0,0,0]))
require(in_prior(X,'december',C),'hardware')
RAY=Rays([(v,v) for v in X],'december',C)

def upnorm(a,b):
    return isqrt(a*a+b*b)+1

@lru_cache(65536)
def frame(N,i):
    c,s=C.rotation(F(i,N))
    return (c.l+c.h)//2,(s.l+s.h)//2,c.h-c.l+s.h-s.l

@lru_cache(65536)
def local(N,j):
    # At most 1/2 tick to the nearest knot and 1/64 tick of convolution.
    t=F(j,5*N)
    w=F(33,64*5*N)
    rays=iter([C.rotation(0),C.rotation(t-F(1,4),w),C.rotation(F(1,4)-t,w)])
    a,b=RAY.trace(rays,strict=True)
    x,y=(a.l+a.h)//2,(b.l+b.h)//2
    local_pad=upnorm(a.h-x,b.h-y)
    return x,y,local_pad,upnorm(x,y)

def enclose(cmd):
    require(cmd.get('version')=='co-rotation-1','drive version')
    n=cmd['N']
    z=cmd['offsets']
    require(type(n) is int and n>0 and type(z) is list and len(z)>0 and len(z)%n==0,'period')
    require(all(type(j) is int for j in z) and all(abs(j-z[k-1])<=1 for k,j in enumerate(z)),'speed')
    require(z[0]==0,'initial phase convention')
    pad=0
    # Equal (phase,offset) pairs share a certified enclosure, even when
    # their adjacent commands differ. Include the period seam.
    disk=[]
    slope=F(C.pi.h,n*S)
    for i,j in sorted(set((i%n,j) for i,j in enumerate(z))):
        x,y,err,rad=local(n,j)
        c,s,d=frame(n,i)
        a,b=(x*c-y*s)//S,(x*s+y*c)//S
        # Rotation is an isometry. Common-phase chord <= pi/n. Add
        # enclosure widths of cos and sin, then two units for truncation.
        pad=max(pad,err+(rad*(slope+F(d,S))).__ceil__()+2)
        disk.append((a,b))
    return disk,pad

def cover(A,B):
    # For each a in A find some b in B. A bad proposal may make the
    # check too conservative but cannot falsely certify the bound.
    ids=cKDTree(np.asarray(B,float)).query(np.asarray(A,float))[1]
    return max(upnorm(a-B[int(i)][0],b-B[int(i)][1]) for (a,b),i in zip(A,ids))

def points(item):
    h=F(item['pitch'])
    a,b=map(F,item['origin'])
    return [(a+x*h,b+y*h) for x,y in item['grid']]

def upper(item,cmd):
    P=points(item)
    u=cmd['anchor']
    require(type(u) is int and -1<=u<len(P),'registration')
    A,B=P[u] if u>=0 else (F(0),F(0))
    pix=[(int((a-A)*S),int((b-B)*S)) for a,b in P]
    poly,pad=enclose(cmd)
    pq=cover(pix,poly)
    qp=cover(poly,pix)
    # Every pair has a nonempty block of actual continuous scan times.
    return F(pq+pad+2,S),F(qp+pad+2,S),F(pad,S)

def audit(tag,item,cmd):
    p=points(item)
    h=F(item['pitch'])
    R2=F(item['original_radius_squared'])
    require(max(x*x+y*y for x,y in p)==R2,'radius mismatch')
    lo=sqrt_bound(R2,False)
    hi=sqrt_bound(R2,True)
    k=exclude(item['grid'],h,hi/20)
    require(k==2,'one-wedge exclusion')
    d=moments(item['grid'])['depth_lower']*h
    require(d>hi/10,'strict margin')
    pq,qp,pad=upper(item,cmd)
    e=max(pq,qp)
    require(400*e*e<=R2,'scan exceeds 5% on '+tag+' at '+str(float(e/lo*100))+'%')
    def percent(x):
        return f'{-(-x*1000000//lo)/10000:.4f}'
    return dict(panel=tag,points=len(p),minimum=k,mean_turns=len(cmd['offsets'])//cmd['N'],
                shift_anchor=cmd['anchor'],knots=len(cmd['offsets']),
                depth_pct_lower=f'{(d*1000000//hi)/10000:.4f}',
                target_to_scan_pct_upper=percent(pq),scan_to_target_pct_upper=percent(qp),
                total_pct_upper=percent(e),upper_mm=str(e),pad_mm=str(pad))

def run(write=False):
    data=json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    rows=[]
    for t,item in sorted(data.items()):
        if '_' in t: continue
        raw=gzip.decompress((HERE/'controls'/(t+'.json.gz')).read_bytes())
        row=audit(t,item,json.loads(raw))
        row['drive_sha256']=hashlib.sha256(raw).hexdigest()
        rows.append(row)
        print(t,row['points'],'minimum',row['minimum'],'turns',row['mean_turns'],'error <=',row['total_pct_upper'],'%',flush=True)
    require(len(rows)==12 and sum(x['points'] for x in rows)==141897,'archive inventory')
    out=HERE/'Minimum.csv'
    if write:
        with out.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    else:
        with out.open() as stream:
            require(list(csv.DictReader(stream))==[{k:str(v) for k,v in row.items()} for row in rows],'receipt mismatch')
    print('All original panels passed.')

if __name__=='__main__':
    run('--write' in sys.argv)
