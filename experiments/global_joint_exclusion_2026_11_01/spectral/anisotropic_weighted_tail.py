"""Finite exact homotopy partition with Taylor integral-kernel weights."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import anisotropic_torus_probe as probe
from risley_lattice.global_hardware_tail import _axis_with_margins
from risley_lattice.validated_arithmetic import DyadicContext,_FormalSeries
from check_sampled_sign_cones import encode


def bound(caps,beam,degree,segments=8,bits=96):
    ctx=DyadicContext(bits);I=ctx.interval;order=degree+1
    sines=tuple(ctx.sincos_turns(a/360)[0].upper for a in caps)
    shape=[I(-a,a) for a in sines]+[I(F(1.3),F(1.8))]*3+[I(50,200),I(2,15)]+[I(-5,5)]*2+[I(*beam)]*2
    zero=_FormalSeries([I(0)]*(order+1));s=[zero.constant(x) for x in shape];r=[zero.constant(I(-1,1)) for _ in range(3)]
    rows=[];total=F(0)
    for j in range(segments):
        a,b=F(j,segments),F(j+1,segments)
        tau=_FormalSeries([I(a,b),I(1)]+[I(0)]*(order-1));margins={}
        value=_axis_with_margins(s,r,tau,0,margins)
        cap=max(abs(value.coefficients[order].lower),abs(value.coefficients[order].upper))
        weight=(1-a)**order-(1-b)**order
        total+=weight*cap
        rows.append(dict(tau_interval=(a,b),derivative_over_factorial_upper=cap,integral_kernel_mass=weight,
            contribution_upper=weight*cap,physical_margins=margins))
    assert sum(row['integral_kernel_mass'] for row in rows)==1
    return dict(native_wedge_caps=caps,beam_sine_interval=beam,degree=degree,segments=segments,bits=bits,
        whole_torus_weighted_remainder_upper=total,rows=rows,
        theorem='(d+1)*integral_0^1(1-t)^d*c_(d+1)(t)dt; each segment uses an exact upper and exact kernel mass')


def main():
    start=time.perf_counter();results=[]
    cases=(((F(18),F(1),F(1)),(F(-7,500),F(0))),
           ((F(1),F(1),F(18)),(F(-7,500),F(0))),
           ((F(14,5),F(14,5),F(18)),(F(-7,500),F(0))),
           ((F(6),)*3,(F(-1,10),F(1,10))))
    for caps,beam in cases:
        for degree in (4,8):
            value=bound(caps,beam,degree);results.append(value)
            print(json.dumps(dict(caps=list(map(float,caps)),beam=list(map(float,beam)),degree=degree,
                remainder=float(value['whole_torus_weighted_remainder_upper']))),flush=True)
            if degree==4 and value['whole_torus_weighted_remainder_upper']>=50:break
    paths=(Path(__file__),Path(probe.__file__),probe.fc.ROOT/'risley_lattice/global_hardware_tail.py',probe.fc.ROOT/'risley_lattice/validated_arithmetic.py')
    report=dict(format='weighted_anisotropic_torus_tail_probe.v1',results=results,
        source_hashes={str(p.relative_to(probe.fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        runtime_seconds=time.perf_counter()-start,only_declared_optical_cells=True,all_complements_retained=True,
        no_exclusions_claimed=True,global_recovery_proved=False)
    path=HERE/'anisotropic_weighted_tail.json';path.write_text(json.dumps(report,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(path),runtime_seconds=report['runtime_seconds'])),flush=True)


if __name__=='__main__':main()
