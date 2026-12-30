"""Validate a noise-redesigned projection on the unchanged original box.

Only projection design is numerical optimization. This verifier recomputes
all interval-projected derivatives, then makes exact rational decisions for
the same-box clipped corrector. It does NOT assert a raw cube self-map.
"""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent.parent/'continuation_2026_10_12'/'curvature_certificate'
sys.path.insert(0,str(OLD))
from taylor_certificate import evaluate,jsonable


def dyadic(value):
    return Q.from_float(float(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve_exact(A,b):
    n=len(b); rows=[row[:]+[x] for row,x in zip(A,b)]
    for j in range(n):
        p=next(i for i in range(j,n) if rows[i][j])
        rows[j],rows[p]=rows[p],rows[j]
        divisor=rows[j][j];rows[j]=[x/divisor for x in rows[j]]
        for i in range(n):
            if i!=j:
                multiplier=rows[i][j]
                rows[i]=[x-multiplier*y for x,y in zip(rows[i],rows[j])]
    answer=[row[-1] for row in rows]
    assert all(sum(A[i][j]*answer[j] for j in range(n))==b[i] for i in range(n))
    return answer


def decimal_bound(x,digits=22,upper=False):
    scale=10**digits
    n=x.numerator*scale//x.denominator
    if upper and Q(n,scale)<x:n+=1
    return f'{n//scale}.{n%scale:0{digits}d}'


def derive():
    original=json.loads((OLD/'passed_certificate.json').read_text())
    for name,expected in original['input_sha256'].items():
        assert digest(OLD/name)==expected,name
    projection=HERE/'projection_noise_blend_1.npz'
    C=np.load(projection)['C']
    assert C.shape==(18,400) and np.isfinite(C).all()
    enclosed=evaluate(C,3)
    assert enclosed['scale_exact']=='1/1000'
    assert enclosed['contraction_weights_change_domain'] is False
    K=[[dyadic(x) for x in row] for row in enclosed['derivative_majorant']]
    L=[sum(abs(dyadic(x)) for x in row) for row in C]
    w=[dyadic(x) for x in enclosed['weights']]
    q=dyadic(enclosed['q_upper'])
    assert all(x>0 for x in w) and 0<=q<1
    for i in range(18):
        assert all(x>=0 for x in K[i])
        assert sum(K[i][j]*w[j] for j in range(18))<=q*w[i]
        assert L[i]<=dyadic(enclosed['L'][i])
    A=[[Q(i==j)-K[i][j] for j in range(18)] for i in range(18)]
    M=solve_exact(A,L)
    assert all(x>0 for x in M)
    limiting=max(range(18),key=M.__getitem__)
    threshold=1/M[limiting]
    eta=Q(49,50000000)
    e=[eta*x for x in M]
    assert eta<threshold and all(0<x<1 for x in e)
    assert all(e[i]==eta*L[i]+sum(K[i][j]*e[j] for j in range(18)) for i in range(18))
    optical_inputs={name:expected for name,expected in original['input_sha256'].items()
                    if name!='projection_fixed_box.npz'}
    return {
        'schema':'same-box-clipped-projection-noise-certificate-v1',
        'clipped_certificate_passed':True,
        'raw_selfmap_passed':enclosed['passes'],
        'scope':'LOCAL projected correction and full-data compatible-set enclosure; global exclusion is not established.',
        'box':'theta0+(1/1000)*[-1,1]^18; original box, no shrinkage or subdivision',
        'record':'Same exact coupled nominal y0=F(theta0), 200 ideal k/20 samples and 400 coordinates',
        'noise':'Hard per-coordinate infinity allowance about the exact nominal record, not a statistical standard deviation',
        'eta_exact':str(eta),
        'eta_decimal':decimal_bound(eta),
        'coordinate_order':enclosed['coordinate_order'],
        'q_exact_upper':str(q),
        'q_decimal_upper':decimal_bound(q,upper=True),
        'threshold_exact_for_saved_resolvent':str(threshold),
        'threshold_decimal_down':decimal_bound(threshold),
        'threshold_decimal_up':decimal_bound(threshold,upper=True),
        'threshold_is_global_optimum':False,
        'limiting_coordinate':enclosed['coordinate_order'][limiting],
        'endpoint_included_by_continuity':True,
        'L_exact':list(map(str,L)),
        'M_exact':list(map(str,M)),
        'M_decimal_upper':[decimal_bound(x,12,True) for x in M],
        'normalized_uncertainty_exact':list(map(str,e)),
        'native_uncertainty_decimal_upper':[decimal_bound(x/1000,18,True) for x in e],
        'maximum_native_uncertainty_decimal_upper':decimal_bound(max(e)/1000,18,True),
        'proof':'Let Phi_h(x)=x+C[y0+h-f(x)] and T_h=clip(Phi_h,-1,1) on the ORIGINAL B. Coordinate clipping is nonexpansive in every positive weighted infinity norm. K w<=q w with q<1 makes T_h a contraction of B for every h. Its fixed point satisfies |x|<=eta L+K|x| because |clip(z)|<=|z| and |Phi_h(x)|<=eta L+K|x|. The nonnegative resolvent implies |x|<=eta M with M=(I-K)^-1L. At the safe eta all coordinates are strictly interior, so clipping is inactive at the fixed point; this is the unique raw projected fixed point in B. The exact threshold endpoint follows by continuous dependence applied to t*h as t increases to one.',
        'compatibility':'Every full-data solution in B of f(x)=y0+h is this projected fixed point. Arbitrary h can be incompatible with all 400 equations. Any x in B with ||f(x)-y0||inf<=eta obeys the uncertainty bound. For slabs around another record, include its offset from y0 explicitly.',
        'units':'Native model length units. No hardware length conversion specified.',
        'outward_interval_recomputation':jsonable(enclosed),
        'projection_file':projection.name,
        'projection_sha256':digest(projection),
        'original_certificate_sha256':digest(OLD/'passed_certificate.json'),
        'original_inputs_replayed':original['input_sha256'],
        'optical_inputs_used':optical_inputs,
        'code_sha256':{Path(__file__).name:digest(Path(__file__)),
                       'projection_noise_only.py':digest(HERE/'projection_noise_only.py'),
                       'proposal.py':digest(OLD/'proposal.py')},
        'arithmetic_scope':'Exact rational final inequalities after outward interval optical projections. All center derivatives through order four and full-original-box radial fifth-derivative tail included; center inverse defect charged. No new Lean formalization.',
    }


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true')
    args=ap.parse_args();data=derive();path=HERE/'projection_certificate.json'
    if args.verify:assert data==json.loads(path.read_text())
    else:path.write_text(json.dumps(data,indent=2)+'\n')
    print('PASS: same ORIGINAL box, clipped corrector, exact rational noise response.')
    for name in ['eta_decimal','q_decimal_upper','threshold_decimal_down','maximum_native_uncertainty_decimal_upper']:
        print(name,data[name])
    print('Raw cube self-map passed:',data['raw_selfmap_passed'])


if __name__=='__main__':main()
