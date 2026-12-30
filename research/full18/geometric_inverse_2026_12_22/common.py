"""Estimate one scanner for several distinct drawings without input clocks.

Inputs to the shared fit consist of unordered clouds and the independently
discovered full-cycle two-wedge candidates. No prescribed motor order,
known home, tabulated ratio or publication name enters the fit.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import json,argparse
from fractions import Fraction as Q
from itertools import permutations
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.spatial import cKDTree
from . import comparison, field,shape,free,scorecard
from .landmarks import xy,zz,TAU,snell
HERE=Path(__file__).resolve().parent
FILE=HERE/"common.json"


def fundamentals(a):
    # Extract the dominant complex terms of the proposed scanner, never
    # interpreting the diagram as uniformly timed samples.
    t=np.arange(1024)/1024
    z=zz(snell.forward(a["x"],t))+complex(*a["shift"])
    n=np.array(a["x"][:2],float)
    if np.any(n!=np.rint(n)) or n[0]*n[1]==0 or n[0]==n[1]:
        raise ValueError("distinct nonzero integer frequency proposals required")
    co=np.exp(-1j*TAU*n[:,None]*t)@z/len(t)
    idx=np.argsort(-abs(co))
    return n[idx],co[idx],z.mean()


def home(n,co,resolution=384):
    """Phase lines preserve n_perp dot phase mod 1. Solve on a common torus."""
    m=np.c_[n[:,1],-n[:,0]]
    m=m/np.gcd.reduce(abs(m).astype(int),axis=1)[:,None]
    target=(m*np.angle(co)/TAU).sum(axis=1)
    vals=np.arange(resolution)/resolution-.5
    def delta(ph):
        return (ph@m.T-target+.5)%1-.5
    w=1/(np.sum((m/np.maximum(abs(co),1.e-7))**2,axis=1))
    best=(np.inf,None)
    for y in vals:
        p=np.column_stack((vals,np.full(len(vals),y)))
        obj=delta(p)**2@w
        j=np.argmin(obj)
        if obj[j]<best[0]:
            best=obj[j],p[j]
    a=best[1]
    for _ in range(3):
        a=a-np.linalg.lstsq(m*w[:,None]**.5,delta(a)*w**.5,rcond=None)[0]
    return (a+.5)%1-.5


def _refine(x,offset,signatures,steps):
    idx=[12,13,16,17,3,4,6,7,9,10,14,15]
    trust=np.array([.12,.12,15,3,1,1,.04,.04,.05,.05,.04,.04,.01,.01])
    best=(np.inf,None,None)
    for it in range(steps):
        stack=[]
        for rates,obs,tree,t in signatures:
            y=x.copy()
            y[:2]=rates
            r,ok,J,*_=snell._rays(y,t,True)
            if not ok.all():
                return best
            z=zz(r)+offset
            vel=zz(J[:,:,6:8]@rates)
            A=J[:,0,idx]+1j*J[:,1,idx]
            # Orthogonal projection onto a model edge, including last->first.
            i,j,u,delta,vt=shape._nearest(z,vel,obs)
            vr=1j*vt/np.maximum(abs(vt),1.e-12)
            vf=1j*vel/np.maximum(abs(vel),1.e-12)
            Af=vf.conj()
            Ar=vr.conj()
            D=A[i]+u[:,None]*(A[j]-A[i])
            fd=z-zz(tree.data[tree.query(r+[offset.real,offset.imag])[1]])
            stack.append((A,D,Af,Ar,fd,delta))
        dc=np.mean([A.mean(axis=0) for A,*_ in stack],axis=0)
        lhs=[]; rhs=[]; wt=[]
        merit=0.
        for A,D,Af,Ar,fd,delta in stack:
            merit+=np.mean(abs(delta)**2)+.035*np.mean(abs(fd)**2)
            for mat,proj,dis,weight in ((A,Af,fd,.035),(D,Ar,delta,1.)):
                lhs.append(np.column_stack((proj,1j*proj,(mat-dc)*proj[:,None])).real)
                rhs.append((proj*dis).real)
                wt.append(np.full(len(dis),weight/len(dis)))
        if merit<best[0]:
            best=merit,x,offset
        h=shape._ls(np.vstack(lhs),np.concatenate(rhs),np.concatenate(wt),trust)
        u=x.copy()
        u[idx]-=h[2:]
        u[3:5]=np.clip(u[3:5],1.e-6,.324)
        u[9:11]=np.clip(u[9:11],1.001,1.55)
        u[12:]=np.clip(u[12:],[20,.5,-.034,-.034,-5,-5],[200,15,.034,.034,5,5])
        offset-=complex(*h[:2])+dc@(u[idx]-x[idx])
        u[6:8]=(u[6:8]+.5)%1-.5
        x=u
    return best


def fit(clouds,candidates,steps=35):
    if not len(clouds)==len(candidates)>0:
        raise ValueError("one candidate per drawing")
    rates,terms,centers=zip(*(fundamentals(s) for s in candidates))
    n=np.array(rates)
    co=np.array(terms)
    phi=home(n,co)
    c=np.median(abs(co),axis=0)*np.exp(1j*TAU*phi)
    sets=[np.unique(np.asarray(p,float),axis=0) for p in clouds]
    trees=[cKDTree(y) for y in sets]
    best=(np.inf,None,None,None)
    for order in permutations(range(2)):
        turns=n[:,list(order)]
        x=free.design(2,n[0],c,order)
        xs=[]
        for v,y,tree in zip(turns,sets,trees):
            m=max(1201,int(max(abs(v)))*310+1)
            xs.append((v,zz(y),tree,np.arange(m)/m))
        merit,trial,offset=_refine(x,np.mean(centers),xs,steps)
        if merit<best[0]:
            best=merit,trial,offset,turns
    _,trial,offset,turns=best
    if trial is None:
        raise ValueError("no valid common fit")
    return [dict(x=list(v)+trial[2:].tolist(),shift=[offset.real,offset.imag]) for v in turns]


def run(create=False):
    paths=[Path(__file__),comparison.SCORES,HERE/"measured.json"]
    digest={p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}
    targets={tag:p for tag,p,_ in field.targets()}
    tags=[tag for tag in targets if tag.endswith("cloud")]
    if create:
        if FILE.exists():
            raise FileExistsError(FILE)
        initial=comparison.selected()
        proposals=fit([targets[tag] for tag in tags],[initial[tag][0]["2"] for tag in tags])
        rows=dict(zip(tags,proposals))
    else:
        data=json.loads(FILE.read_text(encoding="utf-8"))
        if digest!=data["hashes"]:
            raise ValueError("changed input")
        rows=data["rows"]
    a=rows[tags[0]]
    for tag in tags:
        z=rows[tag]
        if a["shift"]!=z["shift"] or a["x"][2:]!=z["x"][2:]:
            raise ValueError("unshared parameters")
        for key in ("cloud","image"):
            p=targets[tag[:3]+key]
            if create:
                z[key]=field.measure(p,z["x"],z["shift"],tol=".0003")
            elif not field.verify(p,z["x"],z["shift"],z[key]):
                raise ArithmeticError("bad measurement")
            if key=="cloud":
                band=scorecard.bound(p,{"2":dict(z,proof=z[key])})
                if create:
                    z["minimum"]=band
                elif z["minimum"]!=band:
                    raise ArithmeticError("bad count")
            print(tag,key,z["x"][:2],*[round(z[key][f][1]*1000,4) for f in
                ("rms_points_mm","points_to_curve_mm","curve_to_points_mm")],flush=True)
    if create:
        with FILE.open("x",encoding="utf-8") as f:
            json.dump(dict(hashes=digest,rows=rows),f,indent=1,allow_nan=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
