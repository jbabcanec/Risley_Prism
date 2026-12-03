"""Bounded actual-record reverse-prism Taylor probe; no fit/truth input."""
from fractions import Fraction as F
import argparse
import hashlib
import json
from math import factorial
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ordered_taylor as ot
import fourier_cell as fc


def encode(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator)
    raise TypeError(type(x).__name__)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--enhanced',action='store_true');args=parser.parse_args()
    started=time.perf_counter()
    ctx=ot.DyadicContext(96);I=ctx.interval;order=3
    vars=[]
    for i in range(3):
        a=tuple(int(i==j) for j in range(3))
        vars.append(ot.Jet(ctx,order,{ot.ZERO:I(0),a:I(1)}))
    linear=2*vars[0]+3*vars[1]+5*vars[2]
    reciprocal=1/(1-linear);sqrt=(1+linear).sqrt(1,1,'generic_square_root',[])
    checks=0
    for a in ot.indices(order):
        n=sum(a);multi=F(factorial(n),factorial(a[0])*factorial(a[1])*factorial(a[2]))
        power=F(2**a[0]*3**a[1]*5**a[2]);expected=multi*power
        assert reciprocal.c[a].lower<=expected<=reciprocal.c[a].upper;checks+=1
        binomial=F(1)
        for j in range(n):binomial*=F(1,2)-j;binomial/=j+1
        expected*=binomial
        assert sqrt.c[a].lower<=expected<=sqrt.c[a].upper;checks+=1
    assert checks==40

    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());y,eta=fc.record_contract(record)
    source_paths=[Path(__file__),HERE/'ordered_taylor.py',HERE/'fourier_cell.py']+[
        fc.ROOT/'risley_lattice'/name for name in (
            'validated_arithmetic.py','global_hardware_tail.py',
            'optical_margin_sharpening_2026_09_27.py',
            'output_transmission_refinement_2026_09_27.py',
            'output_transmission_margins_2026_09_27.py')]
    if args.enhanced:
        source_paths.extend((HERE/'critical_second_margin.py',
            fc.ROOT/'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
            fc.ROOT/'experiments/composed_optical_modulus_algebra_2026_09_27.py'))
    hashes=lambda:{str(p.relative_to(fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    at_start=hashes()
    uniform=[ot.record_remainder(record,axis=0,polynomial_degree=d,enhanced_second=args.enhanced) for d in (0,1,2)]
    rows=[];weighted=I(0)
    for k,row in enumerate(y):
        radius=abs(row[0])+eta
        parts=[ot.trace_path(radius,j,2,enhanced_second=args.enhanced) for j in (0,1,2)]
        rho=sum((p['contribution_upper'] for p in parts),F(0))
        weight=(1-ctx.sincos_turns(F(k,len(y)))[1])/len(y)
        weighted+=weight*I(rho)
        rows.append(dict(sample_index=k,model_output_abs_upper=radius,
            path_contributions=tuple(p['contribution_upper'] for p in parts),
            remainder_upper=rho))
    observed=fc.observed_bin(y,0,2,96,'hann')
    assert weighted.lower>observed['modulus_lower']
    # A missing actual-root premise must stop this route, never silently be
    # replaced by a positive margin chosen for computational convenience.
    refused=False
    try:ot.record_remainder(record,axis=1,polynomial_degree=1,enhanced_second=args.enhanced)
    except ValueError as e:
        assert 'No positive' in str(e);refused=True
    assert refused and hashes()==at_start
    out=dict(schema='ordered_prism_taylor_probe.v1',status='unresolved',
        enhanced_second_margin=args.enhanced,
        elapsed_seconds=time.perf_counter()-started,python=sys.version,
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        source_hashes_at_execution=at_start,arithmetic_exact_series_controls=checks,
        all_total_degree_remainder_multiindices_partitioned=True,
        uniform_x_axis_remainders=uniform,
        degree1_sample_dependent_remainders=rows,
        degree1_hann_weighted_remainder_upper=weighted.upper,
        observed_hann_bin2_modulus_lower=observed['modulus_lower'],
        missing_y_axis_root_margin_refused=True,
        conclusion='Finite all-native18-degree finite-record remainder obtained; bounds are much too large for exclusion',
        full_native_parameter_prior_retained=True,whole_torus_physicality_assumed=False,
        candidate_or_generator_read=False,global_recovery_proved=False,
        successful_hann_dc_exclusion_sources_unchanged=True)
    path=HERE/('ordered_probe_enhanced.json' if args.enhanced else 'ordered_probe.json')
    path.write_text(json.dumps(out,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='unresolved',output=str(path),elapsed_seconds=out['elapsed_seconds'],
        arithmetic_controls=checks,uniform_remainders=[float(v['remainder_upper']) for v in uniform],
        hann_weighted_degree1_remainder=float(weighted.upper),
        observed_modulus_lower=float(observed['modulus_lower']),
        global_recovery_proved=False),indent=2))


if __name__=='__main__':main()
