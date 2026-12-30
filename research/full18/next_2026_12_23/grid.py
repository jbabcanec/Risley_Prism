"""Complete closed-route decision on a specified conservative command grid.
All acceptance and rejection tests for the chosen integer contact radius are exact.
"""
from pathlib import Path
from math import isqrt
from fractions import Fraction as Q
from itertools import product
import csv,sys,gzip,json
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,breadth_first_order
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'count_frontier_2026_12_23'))
import certify as c

def candidates(a,b,r,complete):
    """Index of a point in b within r of each point of a. -1 for misses.
    The optional complete pass uses a spatial hash and integer comparisons
    for every unresolved query. Inputs have coordinate magnitudes <= 10^9.
    """
    if len(b)==0 or r<0: return np.full(len(a),-1,dtype=np.int64)
    # With at most 2*10^9 along either axis this sum fits signed int64.
    ids=cKDTree(b).query(a)[1].astype(np.int64)
    u=a-b[ids]
    bad=np.sum(u*u,axis=1)>r*r
    ids[bad]=-1
    if not complete or not bad.any(): return ids
    side=max(1,r)
    cells={}
    for i,(x,y) in enumerate(b//side):
        cells.setdefault((int(x),int(y)),[]).append(i)
    for i in np.flatnonzero(bad):
        x,y=map(int,a[i])
        u,v=x//side,y//side
        for p,q in product(range(u-1,u+2),range(v-1,v+2)):
            key=(p,q)
            if key not in cells: continue
            low=max(0,p*side-x,x-(p+1)*side+1)**2+max(0,q*side-y,y-(q+1)*side+1)**2
            if low>r*r: continue
            ref=cells[key]
            delta=b[ref]-a[i]
            possible=np.flatnonzero(np.sum(delta*delta,axis=1)<=r*r)
            if len(possible):
                ids[i]=ref[possible[0]]
                break
    return ids

def graph(safe):
    n,w=safe.shape
    source=np.flatnonzero(safe)
    base=(source+w)%(n*w)
    row=[]; col=[]
    for step in (-1,0,1):
        j=source%w+step
        ok=(j>=0)&(j<w)
        a,b=source[ok],base[ok]+step
        ok=safe.flat[b]
        row.append(a[ok]);col.append(b[ok])
    a,b=np.concatenate(row),np.concatenate(col)
    return csr_matrix((np.ones(len(a),dtype=np.int8),(a,b)),shape=(n*w,n*w))

def result(safe,positions,points,r,complete):
    g=graph(safe)
    _,lab=connected_components(g,connection='strong')
    reachable=np.flatnonzero(safe)
    if not len(reachable): return None
    nodes=reachable[np.argsort(lab[reachable],kind='stable')]
    groups=np.split(nodes,1+np.flatnonzero(np.diff(lab[nodes])))
    for ids in sorted(groups,key=len,reverse=True):
        if len(ids)<len(safe): continue
        if len(ids)==1 and not g[ids[0],ids[0]]: continue
        z=positions[ids]
        if np.any(z.min(axis=0)>points.min(axis=0)+r) or np.any(z.max(axis=0)<points.max(axis=0)-r):
            continue
        near=candidates(points,z,r,complete)
        if (near>=0).all(): return g,ids,ids[near]
    return None

def decide(positions,points,r):
    """Exact on this grid, with arbitrary cycles and any starting height.
    positions.shape = (ticks,offsets,2). Returns a graph, one good component
    and one contact per target, or None. Rejected grids do not exclude optics.
    """
    if (type(r) is not int or not 0<=r<=3*10**9 or positions.ndim!=3 or
        points.ndim!=2 or positions.shape[-1]!=2 or points.shape[-1]!=2):
        raise ValueError('invalid grid or radius')
    for a in (positions,points):
        if a.dtype!=np.int64 or not a.size or a.min() < -10**9 or a.max()>10**9:
            raise ValueError('integer grid coordinate range')
    z=positions.reshape(-1,2)
    for complete in (False,True):
        safe=(candidates(z,points,r,complete)>=0).reshape(positions.shape[:2])
        success=result(safe,z,points,r,complete)
        if success is not None: return success
    return None

def route(witness,start=None):
    """Optional explicit expansion. Total walk length can be quadratic."""
    g,comp,hits=witness
    start=int(comp[0]) if start is None else int(start)
    if start not in comp: raise ValueError('start outside selected component')
    _,to=breadth_first_order(g,start,return_predecessors=True)
    _,back=breadth_first_order(g.T.tocsr(),start,return_predecessors=True)
    def steps(x,links):
        while x!=start:
            yield x
            x=int(links[x])
    walk=[start]
    for x in sorted(set(map(int,hits))):
        if x==start: continue
        walk.extend(reversed(list(steps(x,to))))
        walk.extend(list(steps(x,back))[1:])
        walk.append(start)
    if len(walk)==1:
        x=next(i for i in g[start].indices if i in comp)
        walk.extend(steps(x,back))
        walk.append(start)
    return walk

def optics(item,n,jmax,anchor,units=100000):
    """A disk at every possible tick/offset, all using one worst-case pad.
    units counts integer coordinates per mm. Each coordinate is rounded down.
    """
    if not (type(n)==type(jmax)==type(units)==type(anchor)==int and n>0 and jmax>=0 and units>0):
        raise ValueError('grid parameters')
    pixels=c.points(item)
    if not -1<=anchor<len(pixels): raise ValueError('anchor')
    a,b=pixels[anchor] if anchor>=0 else (Q(0),Q(0))
    p=np.array([((x-a)*units//1,(y-b)*units//1) for x,y in pixels],dtype=np.int64)
    frames=[c.frame(n,i) for i in range(n)]
    rays=[c.local(n,j) for j in range(-jmax,jmax+1)]
    slope=Q(c.C.pi.h,n*c.S)+Q(max(d for _,_,d in frames),c.S)
    pad=max(err+(rad*slope).__ceil__() for _,_,err,rad in rays)
    scale=c.S**2
    z=np.array([[((x*u-y*v)*units//scale,(x*v+y*u)*units//scale)
                  for x,y,_,_ in rays] for u,v,_ in frames],dtype=np.int64)
    r2=Q(item['original_radius_squared'])
    c.require(max(x*x+y*y for x,y in pixels)==r2,'original radius mismatch')
    allowed=isqrt(r2.numerator*units**2//(400*r2.denominator))
    # Two floorings each cost < sqrt(2) units. No dyadic intermediate
    # truncation of rotated coordinates occurs here.
    reserve=(pad*units+c.S-1)//c.S
    r=allowed-reserve-3
    if r<0: raise ValueError('grid allowance exhausted')
    return z,p,r

def field(record=False):
    data=json.loads(gzip.decompress(c.ARCHIVE.read_bytes()))
    with (HERE/'fast1.csv').open() as f:
        configs=list(csv.DictReader(f))
    rows=[]
    for cfg in configs:
        t=cfg['panel']
        n=int(cfg['N'])
        anchor=int(cfg['shift_anchor'])
        # Common physical grid policy, no stored drive is read.
        radius=Q(data[t]['original_radius_squared'])
        jmax=int(c.sqrt_bound(radius,True)*n*11/800)+1
        z,p,r=optics(data[t],n,jmax,anchor)
        witness=decide(z,p,r)
        if witness is None: raise ValueError('infeasible grid '+t)
        g,comp,hits=witness
        c.require(jmax in comp,'no zero-offset start in selected component')
        rows.append(dict(panel=t,N=n,offset_limit=jmax,anchor=anchor,radius_units=r,
                         vertices=z.size//2,component=len(comp),contacts=len(hits)))
        print(t,n,jmax,r,len(comp),len(hits),flush=True)
    c.require(len(rows)==12 and sum(row['contacts'] for row in rows)==141897,'inventory')
    path=HERE/'Grid.csv'
    if record:
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open() as f:
            c.require(list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in rows],'grid results')
    print('PASS',sum(row['vertices'] for row in rows),'vertices on 12 grids')

if __name__=='__main__': field('--record' in sys.argv)
