"""Exact second/third partial upper bounds in an output-conditioned strip.

Scope is ANY physical scalar optical state on the original native prior
with |Y|<=R. Pointwise contradiction thresholds establish E2>1/6,E3>2/5;
the same algebraic outgoing direction bounds then follow. This does not
assume that an interpolation between arbitrary observations is physical.

Geometry elimination: if W=w(z) and Y=y(z) are affine in the remaining
source/gap/screen variables z, any EXACT chosen lambda gives
 W <= |lambda|*R + sup_box (W-lambda*Y).
We evaluate this outer support with exact interval arithmetic and preserve
shared optical factors before taking intervals. Numerical optimization is
not used as a proof. Lambda selection affects tightness only.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib,json,sys,time,argparse
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'spectral'))
import first_face_air_chart_probe as air
import native_direction_caps as native
import native_stage_gain_caps as gains
import terminal_exit_margin as terminal
import comparison_direction_caps as comparison
import critical_second_margin as critical
from native_direction_caps import plain,digest
from risley_lattice.validated_arithmetic import DyadicContext


def foundations(record,face,*,bits=80,target=F(1024)):
    if type(face) is not int or face not in (1,2):raise ValueError('Zero-based second/third face required')
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('Exact precision64..256 required')
    target=F(target)
    if target<=0:raise ValueError('Positive derivative target required')
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong record model/clock')
    gp=gains.derive(bits=128);np=native.derive(bits=128);prior=gp['original_prior'];G=gp['gain_closed_uppers']
    if tuple(map(F,record['prior_lower']))!=tuple(p[0] for p in prior) or tuple(map(F,record['prior_upper']))!=tuple(p[1] for p in prior):
        raise ValueError('Changed original native prior')
    eta=F(record['eta']);R=max(abs(F(row[0]))+eta for row in record['positions'])
    sp=critical.certify_record(record,axis=0,epsilon=F(1,6),bits=128);st=sp['theorem']
    tp=terminal.output_lower(F(2,5),prior,G,bits=128)
    if not R<st['absolute_output_lower_if_unit_second_root_at_most_threshold'] or not R<tp['reflected_output_lower']:
        raise ValueError('Output strip does not imply required normal-root margins')
    r2=comparison.endpoint(F(4,5),F(1,6),prior[10][1],128)
    r3=comparison.endpoint(F(24,25),F(2,5),prior[11][0],128)
    if not r2['normal_tangential_interval'][0]>F(4,5) or not r3['normal_tangential_interval'][1]<F(24,25):
        raise ValueError('Wrong direction endpoint index signs')
    if not r2['outgoing_horizontal_interval'][1]<F(24,25) or not r2['outgoing_vertical_interval'][0]>F(7,25):raise ValueError('Second direction comparison failed')
    if not r3['outgoing_horizontal_interval'][1]<F(15,16) or not r3['outgoing_vertical_interval'][0]>F(7,20):raise ValueError('Third direction comparison failed')
    ctx=DyadicContext(128);I=ctx.interval;sn,cs=ctx.sincos_turns(F(25,360))
    Q1=G[0]*(5+6*(sn/cs).upper+3*(sn/(I(prior[9][0]**2)-sn*sn).sqrt()).upper)
    Q2=G[1]*(Q1+20+3*F(4,5)/I(prior[10][0]**2-F(16,25)).sqrt().lower)
    if not Q1<F(181,20) or not Q2<F(67,2):raise ValueError('Upstream affine source bound failed')
    domain=((F(0),F(4,5)),(-F(24,25),F(24,25)),(-F(15,16),F(15,16)),prior[10],prior[11]) if face==1 else ((F(0),F(24,25)),(-F(15,16),F(15,16)),prior[11])
    hashes=dict(gp['source_hashes']);hashes.update(np['source_hashes']);hashes.update(sp['source_hashes'])
    for path in (Path(__file__),Path(terminal.__file__),Path(comparison.__file__),Path(air.__file__),Path(air.capped.__file__),Path(air.normal.__file__),Path(air.base.__file__)):
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(schema='pointwise_scalar_partial_upper_foundation.v1',record_binding=digest(record),source_hashes=hashes,
        original_prior=prior,face_index=face,bits=bits,uniform_partial_upper=target,
        derivative_coordinate='projected_face_sine',output_strip_abs_upper=R,
        scope='every physical scalar state on original native priors with abs(output)<=R',
        second_root_contradiction_threshold=st['absolute_output_lower_if_unit_second_root_at_most_threshold'],
        third_root_contradiction_threshold=tp['reflected_output_lower'],root_closed_lowers=(F(1,6),F(2,5)),
        outgoing_abs_caps=(F(4,5),F(24,25),F(15,16)),outgoing_vertical_lowers=(F(3,5),F(7,25),F(7,20)),
        source_argument_bounds=(Q1,Q2),rounded_source_argument_bounds=(F(181,20),F(67,2)),
        auxiliary_domain=domain,geometry_bounds=((-F(181,20),F(181,20)),prior[13],prior[12]) if face==1 else ((-F(67,2),F(67,2)),prior[13],prior[12]),
        conditional_on_actual_output_strip=True,only_actual_record_points_claimed=False,
        candidate_read=False,truth_read=False,global_recovery_proved=False)


def enclosure(cell,face,R,*,bits=80):
    I=DyadicContext(bits).interval;square=air.square;meet=air.intersect
    try:
        if face==1:
            x,y,z,n,N=[I(*p) for p in cell]
            a=air.stage(x,y,n,F(1,6),F(16,15),F(7,25));b=air.stage(y,z,N,F(2,5),F(6,5),F(7,20))
            v1=(1-square(x)).sqrt();T1=x/v1;T2=a['T'];A2=a['A'];A3=b['A'];T3=b['T']
            kap=square(n)-1
            K=a['v']*kap*b['D']/(a['c']*a['E']*(a['D']+a['E'])*b['B']*b['E']*square(b['v']))
            KK=meet(K*b['K'],kap*b['B']*b['E']/(a['c']*a['E']*(a['D']+a['E'])*b['D']*square(a['v'])*b['v']))
            KR=meet(K*b['R'],3*a['v']*kap*square(N)*b['E']/(a['c']*a['E']*(a['D']+a['E'])*square(b['B'])*b['D']*b['v']))
            KJ=K*b['J'];Qcap=F(181,20)
            yc=(A3*A2,A3*(A2*T1+T2),T3);y0=3*A3*(A2*a['glass']+b['glass'])
            def objective(lam):
                CJ=KJ-lam*A3;CQ=A2*CJ-KK*a['C']
                CG=KK+CQ*T1+CJ*T2;CD=K-lam*T3
                constant=3*CQ*a['glass']+3*CJ*b['glass']+KR
                return (CQ,CG,CD),constant
        elif face==2:
            x,z,N=[I(*p) for p in cell];b=air.stage(x,z,N,F(2,5),F(6,5),F(7,20))
            T2=x/(1-square(x)).sqrt();A3=b['A'];T3=b['T'];Qcap=F(67,2)
            K=(square(N)-1)/(b['c']*b['E']*(b['D']+b['E'])*square(b['v']))
            yc=(A3,A3*T2,T3);y0=3*A3*b['glass']
            def objective(lam):
                CQ=-K*b['C']-lam*A3;CD=K-lam*T3
                return (CQ,CQ*T2,CD),3*CQ*b['glass']
        else:raise ValueError('Wrong face')
        boxes=(I(-Qcap,Qcap),I(2,15),I(50,200))
        Y=y0+sum((c*z for c,z in zip(yc,boxes)),I(0))
        if Y.lower>R or Y.upper<-R:return dict(kind='output_strip_impossible',output_interval=(Y.lower,Y.upper))
        wc,_=objective(F(0));lambdas={F(0)}
        for w,y in zip(wc,yc):
            if y.midpoint:
                lam=w.midpoint/y.midpoint
                if abs(lam)<=1000000:lambdas.add(F(round(16*lam),16))
        best=None;chosen=None
        for lam in sorted(lambdas):
            coefficients,constant=objective(lam)
            upper=abs(lam)*R+(constant+sum((c*z for c,z in zip(coefficients,boxes)),I(0))).upper
            if best is None or upper<best:best,chosen=upper,lam
        return dict(kind='bounded',partial_upper=best,dual_lambda=chosen)
    except air.base.Nonphysical as exc:return dict(kind='nonphysical',reason=str(exc))


def probe(record,face,*,limit=20000,seconds=30,bits=80):
    foundation=foundations(record,face,bits=bits);domain=foundation['auxiliary_domain'];R=foundation['output_strip_abs_upper'];target=foundation['uniform_partial_upper']
    stack=[domain];visited=proved=invalid=0;volume=F(0);worst=None;start=time.perf_counter();weights=(1,3,3,F(1,2),1) if face==1 else (1,3,1)
    while stack and visited<limit and time.perf_counter()-start<seconds:
        cell=stack.pop();row=enclosure(cell,face,R,bits=bits);visited+=1
        if row['kind']!='bounded' or row['partial_upper']<=target:
            invalid+=row['kind']!='bounded';proved+=row['kind']=='bounded';volume+=prod(b-a for a,b in cell)
            if row['kind']=='bounded':worst=row['partial_upper'] if worst is None else max(worst,row['partial_upper'])
            continue
        j=max(range(len(domain)),key=lambda i:weights[i]*(cell[i][1]-cell[i][0])/(domain[i][1]-domain[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1]);stack.extend((tuple(right),tuple(left)))
    return dict(foundation=foundation,visited=visited,proved=proved,nonphysical_or_output_impossible=invalid,pending=len(stack),
        closed_auxiliary_fraction=volume/prod(b-a for a,b in domain),largest_closed_upper=worst,complete=not stack,
        seconds=time.perf_counter()-start,recorded_complete_certificate=False,global_recovery_proved=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--face',type=int,choices=(1,2),required=True);p.add_argument('--nodes',type=int,default=20000)
    p.add_argument('--seconds',type=float,default=30);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    report=probe(record,a.face,limit=a.nodes,seconds=a.seconds)
    a.output.write_text(json.dumps(plain(report),indent=2)+'\n');print(json.dumps({k:plain(v) for k,v in report.items() if k!='foundation'}),flush=True)
