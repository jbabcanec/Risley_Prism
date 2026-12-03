"""Bounded feasibility probe for anisotropic whole-torus Taylor envelopes.

Each case is a conditional optical cell, with all complementary native ranges
retained. Failure to prove a physical homotopy is UNRESOLVED. Large bounds are
recorded rather than interpreted as properties of the actual forward map.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import fourier_cell as fc
from risley_lattice.global_hardware_tail import uniform_hardware_tail,_axis_with_margins
from risley_lattice.validated_arithmetic import DyadicContext,_FormalSeries
from check_sampled_sign_cones import encode,decode


def envelope(caps,beam,degree,bits=96):
    ctx=DyadicContext(bits);I=ctx.interval
    sines=tuple(ctx.sincos_turns(a/360)[0].upper for a in caps)
    shape=[I(-a,a) for a in sines]+[I(F(1.3),F(1.8))]*3+[I(50,200),I(2,15)]+[I(-5,5)]*2+[I(*beam)]*2
    tail=uniform_hardware_tail(shape,polynomial_degree=degree)
    zero=_FormalSeries([I(0)]*(degree+1));tau=_FormalSeries([I(0),I(1)]+[I(0)]*(degree-1));margins={}
    value=_axis_with_margins([zero.constant(x) for x in shape],[zero.constant(I(-1,1)) for _ in range(3)],tau,0,margins)
    return dict(native_wedge_caps=caps,wedge_sine_caps=sines,beam_sine_interval=beam,degree=degree,
        coefficient_sup_caps=tuple(max(abs(c.lower),abs(c.upper)) for c in value.coefficients),
        remainder_upper=tail['maximum_remainder_upper'],physical_margins=tail['physical_margins'],
        shape_box=tuple((x.lower,x.upper) for x in shape),bits=bits)


def main():
    start=time.perf_counter();rows=[]
    cases=[]
    for big in range(3):
        for small in (F(1),F(14,5)):
            caps=[small]*3;caps[big]=F(18)
            cases.append((tuple(caps),(F(-7,500),F(0))))
    cases.extend((((F(10),F(4),F(4)),(F(0),F(1,5))),
        ((F(4),F(10),F(4)),(F(0),F(1,5))),
        ((F(4),F(4),F(10)),(F(0),F(1,5))),
        ((F(6),)*3,(F(-1,10),F(1,10))),
        ((F(18),F(14,5),F(14,5)),(F(0),F(1,5))),
        ((F(14,5),F(14,5),F(18)),(F(0),F(1,5)))))
    for caps,beam in cases:
        previous=None
        for degree in (4,8):
            if degree==8 and (previous is None or previous['remainder_upper']>=50):break
            t=time.perf_counter()
            try:
                result=envelope(caps,beam,degree);previous=result
                row=dict(status='proved_uniform_envelope',result=result,seconds=time.perf_counter()-t)
                print(json.dumps(dict(caps=list(map(float,caps)),beam=list(map(float,beam)),degree=degree,
                    remainder=float(result['remainder_upper']),min_margin=float(min(result['physical_margins'].values())))),flush=True)
            except (ValueError,ArithmeticError) as exc:
                row=dict(status='unresolved_physical_homotopy',caps=caps,beam=beam,degree=degree,reason=str(exc),seconds=time.perf_counter()-t)
                print(json.dumps(dict(caps=list(map(float,caps)),beam=list(map(float,beam)),degree=degree,reason=str(exc))),flush=True)
                rows.append(row);break
            rows.append(row)
    sources=(Path(__file__),Path(fc.__file__),fc.ROOT/'risley_lattice/global_hardware_tail.py',fc.ROOT/'risley_lattice/validated_arithmetic.py')
    output=dict(format='anisotropic_whole_torus_probe.v1',rows=rows,
        source_hashes={str(p.relative_to(fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        runtime_seconds=time.perf_counter()-start,all_other_native_parameters_full_prior=True,
        applies_only_to_declared_wedge_and_beam_cells=True,all_complements_retained=True,
        no_exclusion_claimed=True,global_recovery_proved=False)
    path=HERE/'anisotropic_torus_probe.json';path.write_text(json.dumps(output,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(path),rows=len(rows),runtime_seconds=output['runtime_seconds'])),flush=True)


if __name__=='__main__':main()
