"""Exact interval kernel for the first-face output partial (work in progress).

For an inherited face perturbation put H=(dP/dx)*v**3. Across a fixed
later prism H'=K*H+J*(P+3*x/B)+R+distance, where
K=B**2*E**2*v/(D**2*vin**3), J=s*(n**2*E**2*v/D**3-B/D),
R=3*n**2*E**2*v/(B*D**2). All angular sensitivities are positive.
At the first perturbed face H1=gap-C1*Q0, Q0=source+6*T0+3*glass1.
The two later substitutions retain the SAME gap and source throughout.

No complete cover or temporal-order theorem is claimed by this kernel.
"""
from fractions import Fraction as F
from math import prod
from pathlib import Path
import argparse,json,time,sys,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'.codex-deps'))
from native_direction_caps import derive as direction,plain
from last_face_monotonicity import square
from risley_lattice.validated_arithmetic import DyadicContext


class Nonphysical(Exception):pass


def intersect(a,b):
    lo,hi=max(a.lower,b.lower),min(a.upper,b.upper)
    if lo>hi:raise Nonphysical('disjoint necessary enclosures')
    return a.context.interval(lo,hi)


def stage(x,s,n,cap):
    I=x.context.interval;B=(square(n)-square(x)).sqrt();c=(1-square(s)).sqrt()
    q=intersect(c*x+s*B,I(-1,1));E=(1-square(q)).sqrt()
    # D=c*B-s*x>0 on the enlarged native cube. Its invariant removes
    # a dependency that otherwise defeats the sign enclosure.
    D=(square(n)-square(q)).sqrt()
    u=intersect(c*q-s*E,x+s*(D-E));u=intersect(u,I(-cap,cap))
    v=intersect(s*q+c*E,(1-square(u)).sqrt());v=intersect(v,I(0,1))
    if v.upper<=0:raise Nonphysical('nonforward ray')
    vin=(1-square(x)).sqrt();D2=square(D);E2=square(E)
    K=square(B)*E2*v/(D2*vin*vin*vin)
    J=s*(square(n)*E2*v/(D2*D)-B/D)
    R=3*square(n)*E2*v/(B*D2)
    C=B*(s*D+q*E*v)/D2
    return dict(B=B,u=u,v=v,K=K,J=J,R=R,C=C,glass=x/B,
        A=B*E/(v*D) if cap<1 else None,T=u/v if cap<1 else None)


def domain(bits):
    proof=direction(bits=bits);prior=proof['original_prior'];ctx=DyadicContext(bits)
    X=ctx.sincos_turns(F(25,360))[0].upper;S=ctx.sincos_turns(F(18,360))[0].upper
    return ((F(0),X),(-S,S),prior[9],(-S,S),prior[10],(-S,S),prior[11])


def enclosure(cell,bits=96):
    I=DyadicContext(bits).interval;x,s1,n1,s2,n2,s3,n3=[I(*p) for p in cell]
    try:
        r1=stage(x,s1,n1,F(4,5));r2=stage(r1['u'],s2,n2,F(124,125));r3=stage(r2['u'],s3,n3,F(1))
    except Nonphysical as error:return dict(kind='nonphysical',reason=str(error))
    M2=r2['J']*r1['A']-r2['K']*r1['C']
    L2=r2['K']+r2['J']*r1['T']+1
    M=r3['K']*M2+r3['J']*r2['A']*r1['A']
    L=r3['K']*L2+r3['J']*(r2['A']*r1['T']+r2['T'])
    constant=3*(r3['K']*r2['J']+r3['J']*r2['A'])*r2['glass']+r3['K']*r2['R']+3*r3['J']*r3['glass']+r3['R']
    offset=6*x/(1-square(x)).sqrt()+3*r1['glass']
    lower=50-5*max(abs(M.lower),abs(M.upper))+(M*offset).lower+(2 if L.lower>=0 else 15)*L.lower+constant.lower
    return dict(kind='positive_derivative' if lower>0 else 'unresolved',scaled_derivative_lower=lower)


def probe(*,bits=96,node_limit=20000):
    root=domain(bits);stack=[('',root)];counts=dict(positive_derivative=0,nonphysical=0,split=0)
    root_volume=prod(b-a for a,b in root);closed=F(0);worst=None;start=time.perf_counter()
    while stack and sum(counts.values())<node_limit:
        path,cell=stack.pop();bound=enclosure(cell,bits)
        if bound['kind']!='unresolved':
            counts[bound['kind']]+=1;closed+=prod(b-a for a,b in cell)
            if bound['kind']=='positive_derivative':
                value=bound['scaled_derivative_lower'];worst=value if worst is None else min(worst,value)
            continue
        j=max(range(7),key=lambda i:(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
        mid=(cell[j][0]+cell[j][1])/2;left,right=list(cell),list(cell)
        left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1]);counts['split']+=1
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    return dict(status='kernel_probe_only',bits=bits,node_limit=node_limit,counts=counts,
        pending_cells=len(stack),remaining_domain_volume_fraction=str(1-closed/root_volume),
        minimum_positive_leaf_lower=None if worst is None else str(worst),seconds=time.perf_counter()-start,
        traversal_closed=not stack,complete_certificate_emitted=False,temporal_order_disjunction_proved=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--nodes',type=int,default=20000);ap.add_argument('--bits',type=int,default=96)
    args=ap.parse_args();report=probe(bits=args.bits,node_limit=args.nodes)
    Path(__file__).with_suffix('.probe.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
