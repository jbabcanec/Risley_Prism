"""Independent optical replay of the embedded Lean data and both assignment maps.
Uses the older dyadic ray tracer on four quarters of each tick and exact coordinates.
"""
import gzip,json,sys,re
from functools import lru_cache
from fractions import Fraction as Q
from pathlib import Path
from math import isqrt
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'next_2026_12_23'
sys.path.insert(0,str(HERE.parent/'count_frontier_2026_12_23'))
from certify import C,S,RAY,ARCHIVE,require

@lru_cache(None)
def local(n,tick8):
    u=Q(tick8,40*n)
    w=Q(9,64*5*n)
    return RAY.trace(iter([C.rotation(0),C.rotation(u-Q(1,4),w),
                           C.rotation(Q(1,4)-u,w)]),strict=True)

@lru_cache(None)
def frame(n,tick8):
    return C.rotation(Q(tick8,8*n),Q(1,8*n))

def cell(n,z,i,step):
    neighbor=(i+(1 if step>0 else -1))%len(z)
    a,b=local(n,(8-abs(step))*z[i]+abs(step)*z[neighbor])
    c,s=frame(n,(8*i+step)%(8*n))
    x,y=a*c-b*s,a*s+b*c
    return x.l,x.h,y.l,y.h

def worst(pt,box,d):
    x,y=pt
    l,h,b,t=box
    return max(x*S-d*l,d*h-x*S)**2 + max(y*S-d*b,d*t-y*S)**2

def decode(s):
    payload=s.strip()
    if re.fullmatch(r'"-?\d+(?:,-?\d+)*"',payload) is None: raise ValueError('syntax')
    return list(map(int,payload[1:-1].split(',')))

def run():
    raw=json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    tags=set(k for k in raw if '_' not in k)
    total=count=0
    peak=0
    d=10**15
    for block in (HERE/'Panels.lean').read_text(encoding='utf8').split('def run')[1:]:
        lines=block.splitlines()
        tag=lines[0].split()[0]
        tags.remove(tag)
        n,k,m,R,outer=map(int,lines[1].split()[1:])
        ax,ay,step,dx,dy=map(int,re.findall(r'-?\d+',lines[2]))
        cells,z,f,b=map(decode,lines[3:7])
        item=raw[tag]
        cmd=json.loads(gzip.decompress((PREV/'controls'/(tag+'.json.gz')).read_bytes()))
        require([n,z]==[cmd['N'],cmd['offsets']] and len(z)==n*k==len(b),'controls')
        require(len(f)==len(item['grid'])==m and 2*m==len(cells),'length')
        require([[x,y] for x,y in zip(cells[::2],cells[1::2])]==item['grid'],'raw pixels')
        require([Q(ax,d),Q(ay,d),Q(step,d)]==list(map(Q,item['origin']+[item['pitch']])),'calibration')
        require(Q(R,d*d)==Q(item['original_radius_squared']),'budget')
        pts=[(ax+x*step,ay+y*step) for x,y in item['grid']]
        require(sum(v*v for v in pts[outer])==R==max(x*x+y*y for x,y in pts),'radius')
        require((dx,dy)==((0,0) if cmd['anchor']==-1 else pts[cmd['anchor']]),'registration')
        pts=[(x-dx,y-dy) for x,y in pts]
        require(all(0<=i<len(z) for i in f) and all(0<=i<m for i in b),'index')
        require(all(abs(t-z[i-1])<=1 for i,t in enumerate(z)),'seam')
        boxes=[[cell(n,z,i,j) for j in (-3,-1,1,3)] for i in range(n*k)]
        # Every quarter is nonempty, so using any one for the forward
        # assignment is sound. The reverse check includes all four quarters.
        forward=max(min(worst(p,u,d) for u in boxes[t]) for p,t in zip(pts,f))
        reverse=max(worst(pts[p],u,d) for p,row in zip(b,boxes) for u in row)
        error=max(forward,reverse)
        upper=isqrt(error*10**12//(R*S*S))+1
        print(tag,m,len(z),f'{upper/10000:.4f}%',flush=True)
        require(40000*error<=81*R*S*S,'exceeded 4.5%')
        peak=max(peak,upper)
        total+=m
        count+=len(z)
    require(not tags and total==141897 and count==99328,'inventory')
    print(f'PASS {total} points, {count} ticks, {4*count} quarter-ticks, worst <= {peak/10000:.4f}%')
if __name__=='__main__':run()
