"""Seven-variable air-component chart for actual-X order derivatives.

Coordinates are (x0,x1,x2,x3,n1,n2,n3), with xj the horizontal unit
ray after j prisms. For one transition x->u, write B=sqrt(n²-x²),
v=sqrt(1-u²), L=sqrt((B-v)²+(u-x)²)=D-E. Then

 c=(B-v)/L, s=(u-x)/L, q=(B*u-x*v)/L,
 E=(B*v+x*u-1)/L, D=(n²-B*v-x*u)/L.

Every physical native ray embeds in this chart; all native face branches
are retained by interval intersections. L>=n-1>0 removes coordinate
singularities. The data-derived caps apply only to order boxes between
comparable compatible actual X-record endpoints, not general native rays.
"""
from fractions import Fraction as F
from math import prod
from pathlib import Path
from functools import lru_cache
import argparse,hashlib,json,time
import first_face_x_capped_probe as capped
from risley_lattice.validated_arithmetic import DyadicContext

HERE=Path(__file__).resolve().parent;ROOT=capped.ROOT
normal=capped.normal;base=capped.base;square=normal.square;intersect=normal.intersect


@lru_cache(maxsize=8)
def face_bounds(bits):
    s,c=DyadicContext(bits).sincos_turns(F(18,360))
    return s.upper,c.lower


def stage(x,u,n,normal_floor,gain,vertical_floor):
    I=x.context.interval
    B=(square(n)-square(x)).sqrt()
    vin=(1-square(x)).sqrt()
    v=intersect((1-square(u)).sqrt(),I(vertical_floor,1))
    S,C=face_bounds(x.context.bits)
    lupper=(square(n)-1+normal_floor*normal_floor).sqrt().upper-normal_floor
    L=intersect((square(B-v)+square(u-x)).sqrt(),I(n.lower-1,lupper))
    c=intersect((B-v)/L,I(C,1));s=intersect((u-x)/L,I(-S,S))
    c=intersect(c,(1-square(s)).sqrt())
    qcap=I(1-normal_floor*normal_floor).sqrt().upper
    q=intersect((B*u-x*v)/L,I(-qcap,qcap))
    q=intersect(q,c*x+s*B)
    E=intersect((B*v+x*u-1)/L,I(normal_floor,1))
    E=intersect(E,(1-square(q)).sqrt());E=intersect(E,c*v-s*u)
    D=intersect((square(n)-B*v-x*u)/L,(square(n)-square(q)).sqrt())
    D=intersect(D,E+L);D=intersect(D,c*B-s*x)
    # Unit circle and forward equations are necessary and can only shrink.
    intersect(c*q-s*E,u);intersect(s*q+c*E,v)
    qq,nn=square(q),square(n)
    ratio=I((1-qq.upper)/(nn.upper-qq.upper),(1-qq.lower)/(nn.lower-qq.lower))
    ratio=intersect(ratio,square(E)/square(D))
    W=square(B)*v*ratio
    K=intersect(W/(vin*vin*vin),I(0,gain*gain)*v*v*v/(vin*vin*vin))
    curvature=(square(n)-1)*(square(q)*v/(D*D*D)+c/(D*(D+E)))
    curvature=intersect(curvature,I(0,(B/D).upper))
    J=-s*curvature;R=3*square(n)*v*ratio/B
    Cgain=B*(s*D+q*E*v)/square(D)
    A=intersect(B*E/(v*D),I(0,gain))
    return dict(B=B,u=u,v=v,K=K,J=J,R=R,C=Cgain,glass=x/B,A=A,T=u/v,W=W,s=s,c=c,E=E,q=q,D=D)


def domain(bits=96):
    native=base.domain(bits)
    return (native[0],(-F(4,5),F(4,5)),(-F(24,25),F(24,25)),
        (-F(15,16),F(15,16)),native[2],native[4],native[6])


def enclosure(cell,bits=96):
    I=DyadicContext(bits).interval;x,u1,u2,u3,n1,n2,n3=[I(*p) for p in cell]
    try:
        r1=stage(x,u1,n1,F(0),F(41,40),F(3,5))
        r2=stage(u1,u2,n2,F(1,6),F(16,15),F(7,25))
        r3=stage(u2,u3,n3,F(2,5),F(6,5),F(7,20))
        K32=intersect(r3['K']*r2['K'],square(r2['A'])*r3['W']/(r1['v']*r1['v']*r1['v']))
        KR=intersect(r3['K']*r2['R'],3*square(n2)*square(r2['A'])*r3['W']/(r2['B']*r2['B']*r2['B']))
        J32=r3['K']*r2['J']+r3['J']*r2['A']
        M2=r2['J']*r1['A']-r2['K']*r1['C'];L2=r2['K']+r2['J']*r1['T']+1
        M=intersect(r3['K']*M2+r3['J']*r2['A']*r1['A'],r1['A']*J32-K32*r1['C'])
        L=intersect(r3['K']*L2+r3['J']*(r2['A']*r1['T']+r2['T']),K32+J32*r1['T']+r3['K']+r3['J']*r2['T'])
        constant=3*J32*r2['glass']+KR+3*r3['J']*r3['glass']+r3['R']
        offset=6*x/(1-square(x)).sqrt()+3*r1['glass']
        lower=50-5*max(abs(M.lower),abs(M.upper))+(M*offset).lower+(2 if L.lower>=0 else 15)*L.lower+constant.lower
        return dict(kind='positive_derivative' if lower>0 else 'unresolved',scaled_derivative_lower=lower)
    except base.Nonphysical as error:return dict(kind='nonphysical',reason=str(error))


def probe(bits=96,node_limit=20000):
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
    return dict(bits=bits,node_limit=node_limit,counts=counts,pending_cells=len(stack),
        remaining_auxiliary_domain_volume_fraction=str(1-closed/root_volume),
        minimum_positive_leaf_lower=None if worst is None else str(worst),seconds=time.perf_counter()-start,
        traversal_closed=not stack,complete_certificate_emitted=False,
        volume_scope='Auxiliary ray-component chart only; not native prior coverage')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--nodes',type=int,default=20000);args=ap.parse_args()
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    binding=capped.foundations(record)
    binding['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report=probe(node_limit=args.nodes)
    for name,digest in binding['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed probe source')
    result=dict(status='conditional_X_order_air_chart_probe',**binding,probe=report,
        chart_variables=['x0','x1','x2','x3','n1','n2','n3'],
        complete_certificate_emitted=False,temporal_order_disjunction_proved=False,global_recovery_proved=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],probe=report)))


if __name__=='__main__':main()
