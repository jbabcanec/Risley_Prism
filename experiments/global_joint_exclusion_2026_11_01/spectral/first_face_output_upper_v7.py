"""Versioned first-face upper kernel using Q0=source+first-ray-offset.

The v3 positive gain-lower foundation is retained. Two necessary interval
Gauss-Seidel passes use Y=a*source+b*gap+c*screen+offsetY in [-R,R]. Each
coordinate is divided only by a coefficient interval excluding zero. This
preserves every physical scalar state in the output strip before evaluating
the unchanged arbitrary-multiplier output-dual upper bound.
"""
from fractions import Fraction as F
from pathlib import Path
from types import FunctionType
from math import prod
import argparse,hashlib,json,time
import first_face_output_upper_v3 as old
import upstream_position_correlation_v2 as upstream
from native_direction_caps import digest

HERE=old.HERE;ROOT=old.ROOT;rays=old.rays
DyadicContext=old.DyadicContext;square=old.square;intersect=old.intersect;plain=old.plain


def foundations(record,bits=128):
    proof=old.foundations(record,bits)
    proof['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proof['geometry_contraction_passes']=2
    proof['ray_dependent_screen_elimination']=True
    correlated=upstream.derive(record)
    if correlated['original_prior']!=proof['original_prior'] or correlated['output_strip_abs_upper']!=proof['output_radius']:
        raise ValueError('Inverse first-ray proof uses another prior/output strip')
    proof['source_hashes'].update(correlated['source_hashes'])
    proof['inverse_first_ray_binding']=digest(correlated)
    proof['inverse_first_ray_contracted_before_stage_enclosures']=True
    proof['affine_geometry_coordinate']='Q0=source+6*T0+3*glass1; original source interval retained in Q0 enclosure'

    return proof


def enclosure(cell,radius,bits=96,cap=F(512),proposal_lambdas=()):
    I=DyadicContext(bits).interval;x,u1,u2,u3,n1,n2,n3=[I(*p) for p in cell]
    cube=lambda v:v*v*v
    try:
        first=upstream.details(u1)
        x=intersect(x,first['incoming_beam_sine'])
        u1=intersect(u1,first['outgoing_first_ray'])
        r1=old.stage(x,u1,n1,F(3,10),F(41,40),F(3,5))
        r2=old.stage(u1,u2,n2,F(1,6),F(16,15),F(7,25))
        r3=old.stage(u2,u3,n3,F(2,5),F(6,5),F(7,20))
        offset=6*x/(1-square(x)).sqrt()+3*r1['glass']
        a=r1['A']*r2['A']*r3['A']
        b=r3['A']*(r2['A']*r1['T']+r2['T']);c=r3['T']
        offsetY=3*r3['A']*r2['A']*r2['glass']+3*r3['A']*r3['glass']
        geometry=[I(-5,5)+offset,I(2,15),I(50,200)]
        coefficients=(a,b,c)
        output=a*geometry[0]+b*geometry[1]+c*geometry[2]+offsetY
        if output.lower>radius or output.upper<-radius:
            return dict(kind='output_infeasible',output_enclosure=(output.lower,output.upper))
        target_output=I(-radius,radius)
        for _ in range(2):
            for j,coefficient in enumerate(coefficients):
                if coefficient.lower<=0<=coefficient.upper:continue
                other=offsetY+sum((coefficients[k]*geometry[k] for k in range(3) if k!=j),I(0))
                geometry[j]=intersect(geometry[j],(target_output-other)/coefficient)
        gap1=intersect(r1['D']-r1['E'],I(n1.lower-1,(square(n1)-1).sqrt().upper))
        F0=r1['v']*gap1/(r1['c']*r1['E'])
        factor=F0/(r2['A']*r3['A']*cube(r3['v']))
        fK32=F0*r2['A']*r3['A']/cube(r1['v'])
        fK3=F0*r3['A']/(r2['A']*cube(r2['v']))
        def JA(r,n):
            direct=r['J']/(r['A']*cube(r['v']))
            reduced=-r['s']*(square(n)-1)*(square(r['q'])/(r['B']*r['E']*r['v']*square(r['D']))
                +r['c']/(r['B']*r['E']*square(r['v'])*(r['D']+r['E'])))
            return intersect(direct,reduced)
        JA2=JA(r2,n2);JA3=JA(r3,n3)
        fJ32=F0*(r3['A']*JA2+JA3)
        fJ3=F0*JA3/r2['A']
        fKR=intersect(fK3*r2['R'],F0*r3['A']*3*square(n2)*r2['E']/(square(r2['B'])*r2['D']*r2['v']))
        fR3=intersect(factor*r3['R'],F0*3*square(n3)*r3['E']/(r2['A']*square(r3['B'])*r3['D']*r3['v']))
        fM=r1['A']*fJ32-fK32*r1['C']
        fL=fK32+fJ32*r1['T']+fK3+fJ3*r2['T']
        mid=lambda z:(z.lower+z.upper)/2
        proposals={F(0),*(F(value) for value in proposal_lambdas)}
        for numerator,denominator in ((fM,a),(fL,b),(factor,c)):
            if mid(denominator):proposals.add(mid(numerator)/mid(denominator))
        best=None;chosen=None;plain_upper=None
        for lam in proposals:
            CQ=fM-lam*a;CJ=fJ32-lam*r3['A']*r2['A'];C3=fJ3-lam*r3['A']
            gap_coeff=intersect(fL-lam*b,fK32+CJ*r1['T']+fK3+C3*r2['T'])
            remainder=3*CJ*r2['glass']+3*C3*r3['glass']+fKR+fR3
            upper=(CQ*geometry[0]+gap_coeff*geometry[1]+(factor-lam*c)*geometry[2]+remainder).upper+abs(lam)*radius
            if lam==0:plain_upper=upper
            if best is None or upper<best:best,chosen=upper,lam
        route='constant_affine_output_dual'
        if c.lower>0 or c.upper<0:
            rho=factor/c
            CQ=fM-rho*a;CJ=fJ32-rho*r3['A']*r2['A'];C3=fJ3-rho*r3['A']
            gap_coeff=fK32+CJ*r1['T']+fK3+C3*r2['T']
            remainder=3*CJ*r2['glass']+3*C3*r3['glass']+fKR+fR3
            eliminated=(CQ*geometry[0]+gap_coeff*geometry[1]+remainder+rho*target_output).upper
            if eliminated<best:best,chosen,route=eliminated,None,'ray_dependent_screen_elimination'
        return dict(kind='proved_upper' if best<=cap else 'unresolved',derivative_upper=best,
            unconditioned_support_upper=plain_upper,dual_lambda=chosen,cap=cap,bound_route=route,geometry_coordinates=('Q0','gap','screen'),contracted_geometry=tuple((z.lower,z.upper) for z in geometry))
    except rays.base.Nonphysical as error:return dict(kind='nonphysical',reason=str(error))


def cover_probe(record,bits=96,node_limit=4095,seconds=20):
    foundation=foundations(record);radius=foundation['output_radius'];root=rays.domain(bits)
    stack=[('',root)];counts=dict(proved_upper=0,nonphysical=0,output_infeasible=0,split=0)
    volume=prod(b-a for a,b in root);closed=F(0);start=time.perf_counter();max_upper=None
    weights=(F(1),F(1),F(3),F(3),F(1,4),F(1,2),F(1));pending=[]
    while stack and sum(counts.values())<node_limit and time.perf_counter()-start<seconds:
        path,cell=stack.pop();result=enclosure(cell,radius,bits)
        if result['kind']!='unresolved':
            counts[result['kind']]+=1;closed+=prod(b-a for a,b in cell)
            if result['kind']=='proved_upper':max_upper=result['derivative_upper'] if max_upper is None else max(max_upper,result['derivative_upper'])
            continue
        j=max(range(7),key=lambda i:weights[i]*(cell[i][1]-cell[i][0])/(root[i][1]-root[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        counts['split']+=1;stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    for name,value in foundation['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Changed derivative source')
    return dict(schema='first_face_output_upper_bounded_cover_probe.v7',status='BOUNDED_DIAGNOSTIC',
        foundations=foundation,bits=bits,node_limit=node_limit,time_budget_seconds=seconds,counts=counts,
        pending_cells=len(stack),remaining_auxiliary_domain_fraction=1-closed/volume,maximum_proved_upper=max_upper,
        seconds=time.perf_counter()-start,partition_log_saved=False,complete_certificate_emitted=False,
        global_recovery_proved=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--nodes',type=int,default=4095);ap.add_argument('--seconds',type=float,default=20);a=ap.parse_args()
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    result=cover_probe(record,node_limit=a.nodes,seconds=a.seconds);out=HERE/'first_face_output_upper_v7_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps(plain({k:result[k] for k in ('counts','pending_cells','remaining_auxiliary_domain_fraction','maximum_proved_upper','seconds')})),flush=True)
