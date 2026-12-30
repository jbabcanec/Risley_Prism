"""Bounded diagnostic for an output-conditioned first-face derivative cap.

Every actual scalar physical state with |Y|<=R inherits the critical-second
and terminal root floors by their output-contradiction theorems. Geometry is
still unknown. Y and its first-face derivative are affine in source, gap,
and screen distance. For any exact lambda, derivative = lambda*Y + residual;
supporting the residual over the original geometry box gives a rigorous
upper enclosure. Choosing lambda from midpoint ratios is only a proposal.

This module does not assert a complete derivative cover or a native exclusion.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse, hashlib, json, time
import first_face_air_chart_probe as rays
from risley_lattice.validated_arithmetic import DyadicContext

HERE=Path(__file__).resolve().parent;ROOT=rays.ROOT
square=rays.square;intersect=rays.intersect


def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def foundations(record,bits=128):
    comparison=rays.capped.comparison
    proof=comparison.derive(record,bits=bits)
    second=comparison.second.certify_record(record,axis=0,epsilon=F(1,6),bits=bits)
    terminal=comparison.terminal.derive(record,bits=bits)
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    second_threshold=second['theorem']['absolute_output_lower_if_unit_second_root_at_most_threshold']
    terminal_threshold=terminal['axes'][0]['proof']['reflected_output_lower']
    if min(second_threshold,terminal_threshold)<=radius:raise ValueError('Output cap does not imply root floors')
    prior=proof['original_prior'];I=DyadicContext(bits).interval
    S,C=DyadicContext(bits).sincos_turns(F(1,20))
    X=DyadicContext(bits).sincos_turns(F(25,360))[0]
    nlo=min(a for a,b in prior[9:12]);nhi=max(b for a,b in prior[9:12])
    Dlower=C.lower*I(nlo*nlo-1).sqrt().lower-S.upper
    q1=C*I(X.upper)+S*I(nhi*nhi-X.upper*X.upper).sqrt()
    if Dlower<=0 or q1.upper*q1.upper>=1-F(3,10)**2:raise ValueError('Universal first-root floor failed')
    sources=dict(proof['source_hashes'])
    for p in (Path(__file__),Path(rays.__file__),Path(rays.capped.__file__),Path(rays.normal.__file__),Path(rays.base.__file__)):
        sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(record_binding=comparison.digest(record),source_hashes=sources,original_prior=prior,
        output_radius=radius,second_contradiction_threshold=second_threshold,
        terminal_contradiction_threshold=terminal_threshold,universal_first_normal_root_lower=F(3,10),
        first_root_squared_gap=1-q1.upper*q1.upper-F(9,100),positive_native_D_lower=Dlower,
        normal_root_closed_lowers=(F(3,10),F(1,6),F(2,5)),
        outgoing_abs_caps=proof['outgoing_abs_caps'],outgoing_vertical_lowers=proof['outgoing_vertical_lowers'],
        scope='Any physical scalar native-prior state with |Y|<=output_radius, by the output-contradiction theorems',
        reflection='Reflect x and all face sines when x0<0; dY/ds1 is unchanged',
        no_physical_connecting_path_assumed=True,global_recovery_proved=False)


def enclosure(cell,radius,bits=96,cap=F(1024)):
    I=DyadicContext(bits).interval;x,u1,u2,u3,n1,n2,n3=[I(*p) for p in cell]
    try:
        r1=rays.stage(x,u1,n1,F(3,10),F(41,40),F(3,5))
        r2=rays.stage(u1,u2,n2,F(1,6),F(16,15),F(7,25))
        r3=rays.stage(u2,u3,n3,F(2,5),F(6,5),F(7,20))
        K32=intersect(r3['K']*r2['K'],square(r2['A'])*r3['W']/(r1['v']*r1['v']*r1['v']))
        KR=intersect(r3['K']*r2['R'],3*square(n2)*square(r2['A'])*r3['W']/(r2['B']*r2['B']*r2['B']))
        J32=r3['K']*r2['J']+r3['J']*r2['A']
        M=intersect(r3['K']*(r2['J']*r1['A']-r2['K']*r1['C'])+r3['J']*r2['A']*r1['A'],
                    r1['A']*J32-K32*r1['C'])
        L=intersect(r3['K']*(r2['K']+r2['J']*r1['T']+1)+r3['J']*(r2['A']*r1['T']+r2['T']),
                    K32+J32*r1['T']+r3['K']+r3['J']*r2['T'])
        constant=3*J32*r2['glass']+KR+3*r3['J']*r3['glass']+r3['R']
        offset=6*x/(1-square(x)).sqrt()+3*r1['glass']
        gap1=intersect(r1['D']-r1['E'],I(n1.lower-1,(square(n1)-1).sqrt().upper))
        factor=r1['v']*gap1/(r1['c']*r1['E']*r2['A']*r3['A']*r3['v']*r3['v']*r3['v'])
        a=r1['A']*r2['A']*r3['A']
        b=r3['A']*(r2['A']*r1['T']+r2['T']);c=r3['T']
        offsetY=a*offset+3*r3['A']*r2['A']*r2['glass']+3*r3['A']*r3['glass']
        mid=lambda z:(z.lower+z.upper)/2
        proposals={F(0)}
        for numerator,denominator in ((factor*M,a),(factor*L,b),(factor,c)):
            if mid(denominator):proposals.add(mid(numerator)/mid(denominator))
        best=None;chosen=None;plain_upper=None
        for lam in proposals:
            CQ=factor*M-lam*a;CJ=factor*J32-lam*r3['A']*r2['A'];C3=factor*r3['J']-lam*r3['A']
            source_coeff=CQ
            gap_coeff=intersect(factor*L-lam*b,factor*K32+CJ*r1['T']+factor*r3['K']+C3*r2['T'])
            distance_coeff=factor-lam*c
            remainder=intersect(factor*(M*offset+constant)-lam*offsetY,
                CQ*offset+3*CJ*r2['glass']+3*C3*r3['glass']+factor*(KR+r3['R']))
            upper=(source_coeff*I(-5,5)+gap_coeff*I(2,15)+distance_coeff*I(50,200)+remainder).upper+abs(lam)*radius
            if lam==0:plain_upper=upper
            if best is None or upper<best:best,chosen=upper,lam
        return dict(kind='proved_upper' if best<=cap else 'unresolved',derivative_upper=best,
            unconditioned_support_upper=plain_upper,dual_lambda=chosen,cap=cap)
    except rays.base.Nonphysical as error:return dict(kind='nonphysical',reason=str(error))


def probe(record,sample_count=512,bits=96):
    foundation=foundations(record);path=HERE.parent/'ibex/first_face/replay.tsv'
    started=time.perf_counter();counts=dict(proved_upper=0,nonphysical=0,unresolved=0);rows=[]
    with path.open() as stream:
        total=int(next(stream));selected={j*(total-1)//(sample_count-1) for j in range(sample_count)} if sample_count>1 else {0}
        for index,line in enumerate(stream):
            if index not in selected:continue
            values=[F(float.fromhex(v)) for v in line.split()]
            if len(values)!=14:raise ValueError('Invalid existing leaf')
            cell=tuple((values[2*j],values[2*j+1]) for j in range(7))
            result=enclosure(cell,foundation['output_radius'],bits);counts[result['kind']]+=1
            rows.append(dict(index=index,cell=cell,**result))
    for name,value in foundation['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Changed derivative source')
    uppers=[row['derivative_upper'] for row in rows if 'derivative_upper' in row]
    return dict(schema='first_face_output_conditioned_upper_diagnostic.v1',status='BOUNDED_DIAGNOSTIC',
        foundations=foundation,bits=bits,original_leaf_count=total,selected_leaf_count=len(rows),
        original_leaf_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),counts=counts,rows=rows,
        maximum_computed_upper=None if not uppers else max(uppers),seconds=time.perf_counter()-started,
        complete_cover_proved=False,sampled_selection_is_not_a_global_bound=True,global_recovery_proved=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--samples',type=int,default=512);ap.add_argument('--bits',type=int,default=96);a=ap.parse_args()
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    result=probe(record,a.samples,a.bits);out=HERE/'first_face_output_upper_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps(plain({k:result[k] for k in ('status','counts','maximum_computed_upper','seconds')})),flush=True)
