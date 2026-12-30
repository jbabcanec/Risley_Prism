"""Choose integer contact indices for the Lean checker. All candidate indices
and every approximation used here are checked again in Lean."""
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
from math import sin,cos,pi,sqrt
import json,gzip,sys
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'next_2026_12_23'
MASKS=HERE.parent/'direct_inverse_2026_12_22'/'field_replay'/'coordinates.json.gz'
class Ball:
    def __init__(self,x,y=None):
        self.l,self.h=(x,x if y is None else y)
    def __add__(self,o):
        o=ball(o)
        return Ball(self.l+o.l,self.h+o.h)
    __radd__=__add__
    def __neg__(self):return Ball(-self.h,-self.l)
    def __sub__(self,o):return self+(-o)
    def __rsub__(self,o):return (-self)+o
    def __mul__(self,o):
        o=ball(o)
        p=np.stack([self.l*o.l,self.h*o.l,self.l*o.h,self.h*o.h])
        return Ball(p.min(axis=0),p.max(axis=0))
    __rmul__=__mul__
    def __truediv__(self,o):
        o=ball(o)
        return self*Ball(1/o.h,1/o.l)
    def __rtruediv__(self,o):return ball(o)/self
    def sqrt(self):return Ball(np.sqrt(self.l),np.sqrt(self.h))
    def mid(self):return (self.l+self.h)/2
    def rad(self):return (self.h-self.l)/2

def ball(a):return a if isinstance(a,Ball) else Ball(a)
def wide(x,w):return Ball(x-w,x+w)

def evalxy(n,i,j,half=.5):
    t=i%n*2*pi/n
    u=j*2*pi/(5*n)
    w=(half+1/64)*2*pi/(5*n)
    s=wide(np.sin(u),w+1e-7)
    c=(1-s*s).sqrt()
    d=s*s-c*c
    v=.32222
    q=1.55**2-1
    k=q/(1.55+sqrt(1.55**2-1.09*q))
    B=.3*k
    A=4*B/(1.55-k)
    h=sqrt(1.55**2-B**2)
    I=h-v*B*d
    K=q/(I+(I*I-(1+v**2)*q).sqrt())
    L=h*(3+v*A*d)/I
    R=(203-L)/(h-K)
    U=A+L*B/h
    X=s*(U+R*(v*K+B))
    Y=c*(R*(v*K-B)-U)
    C=wide(np.cos(t),2*pi*half/n+1e-7)
    S=wide(np.sin(t),2*pi*half/n+1e-7)
    a,b=C*X-S*Y,S*X+C*Y
    return np.stack([a.mid(),b.mid()],axis=1),np.stack([a.rad(),b.rad()],axis=1)

def contacts(p,z,w,k=32):
    tree=cKDTree(p)
    idx=tree.query(z,k=min(len(p),k))[1]
    err=np.linalg.norm(abs(p[idx]-z[:,None,:])+w[:,None,:],axis=2)
    return idx[np.arange(len(z)),err.argmin(axis=1)],err.min(axis=1)
def assign(tag,item):
    cmd=json.loads(gzip.decompress((PREV/'controls'/(tag+'.json.gz')).read_bytes()))
    i=np.arange(len(cmd['offsets']))
    j=np.array(cmd['offsets'])
    n=cmd['N']
    a,b=map(Q,item['origin'])
    h=Q(item['pitch'])
    points=[(a+h*x,b+h*y) for x,y in item['grid']]
    anchor=points[cmd['anchor']] if cmd['anchor']>=0 else (0,0)
    p=np.array(points,float)-np.array(anchor,float)
    r2=Q(item['original_radius_squared'])
    tol=float(r2)**.5/20
    z,w=evalxy(n,i,j)
    back,err=contacts(p,z,w)
    hit=cKDTree(z).query(p)[1]
    f=np.linalg.norm(abs(z[hit]-p)+w[hit],axis=1)
    print(tag,len(z),'upper ratio',round(max(err)/tol,5),round(max(f)/tol,5),
          'over',sum(err>tol),sum(f>tol),'max pad',round(np.max(np.linalg.norm(w,axis=1)),6),flush=True)
    return n,j,points,anchor,hit,back,r2

def encode(a):
    return '"'+','.join(map(str,a))+'"'

def scaled(x):
    t=Q(x)*10**15
    if t.denominator!=1: raise ValueError(x)
    return int(t)

def point(xy):return '('+','.join(str(scaled(t)) for t in xy)+')'

def four(choices):
    return ('(fun i => if i=0 then '+choices[0]+' else if i=1 then '+choices[1]+
              ' else if i=2 then '+choices[2]+' else '+choices[3]+')')

def embed(tag,item):
    n,j,pts,anchor,hit,back,r2=assign(tag,item)
    a,b=map(Q,item['origin'])
    assert len(j)%n==0 and len(pts)==len(hit) and len(back)==len(j)
    R=r2*10**30
    if R.denominator!=1:raise ValueError('radius lattice')
    outer=next(i for i,(x,y) in enumerate(pts) if x*x+y*y==r2)
    ids=json.loads((PREV/'Rows.json').read_bytes())[tag]
    key=four([point(pts[k]) for k in ids])
    index=four(list(map(str,ids)))
    return f"""def run{tag} : RunData :=
  runFrom {n} {len(j)//n} {len(pts)} {int(R)} {outer}
    {point((a,b))} {scaled(item['pitch'])} {point(anchor)}
    {encode(v for p in item['grid'] for v in p)}
    {encode(j)}
    {encode(hit)}
    {encode(back)}
    {index}
    {key}
"""

def generate():
    data=json.loads(gzip.decompress(MASKS.read_bytes()))
    docs={tag:embed(tag,item) for tag,item in sorted(data.items()) if '_' not in tag}
    if len(docs)!=12:raise ValueError('inventory')
    head='import Input\n\nnamespace PhaseScan\n\n'
    out=head+'\n'.join(docs.values())+'\nend PhaseScan\n'
    if '--write' in sys.argv: (HERE/'Panels.lean').write_bytes(out.encode())
    if '--pilot' in sys.argv:
        tmp=Path.home()/'AppData/Local/Temp/WedgeE2E'
        test=head+docs['D1']+"""
#eval runD1.audit
theorem testD1 : runD1.audit = true := by native_decide
end PhaseScan
#print axioms PhaseScan.testD1
"""
        (tmp/'Pilot.lean').write_bytes(test.encode())
    if (HERE/'Panels.lean').read_bytes()!=out.encode():raise ValueError('embedded literals mismatch')
    print('PASS byte-identical regeneration of 12 panel definitions')

if __name__=='__main__':generate()
