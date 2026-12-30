"""Reproducible synthetic coupled-vector round trip with separate input/truth.

generate: creates hidden truth and a six-decimal scan with independent iv optics.
solve: reads scan_input.json, original supplied box and frozen C; never truth.
compare: uses truth only AFTER recovery to measure actual parameter errors.
Floating recovery is followed by separate validated audit, not self-certified.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import csv
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys
import time

import mpmath as mp
import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
FULL=HERE.parent.parent
NOISE=HERE.parent/'noise_tolerance'
OLD=FULL/'continuation_2026_10_12'/'curvature_certificate'
sys.path.insert(0,str(HERE.parent/'global_exclusion'))
sys.path.insert(0,str(NOISE))
from structural_rivals import forward,center,COORDS
from ambiguity_unit_ray_audit import forward as iv_forward, nominal, iv


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def endpoint(raw):
    sign,mantissa,exponent,bits=raw
    assert bits>=0
    value=Q(mantissa)*Q(2)**exponent
    return -value if sign else value


def rounded_decimal(q, places):
    scale=10**places
    n=(q*scale+Q(1,2)).numerator//(q*scale+Q(1,2)).denominator
    sign='-' if n<0 else ''
    n=abs(n)
    return f'{sign}{n//scale}.{n%scale:0{places}d}'


def generate():
    # Every coordinate is deliberately different from the saved box center.
    offsets=[17,-23,31,-28,19,-11,21,-16,27,13,-18,9,-22,14,26,-29,32,-24]
    base=nominal()
    truth=[]
    for v,offset in zip(base,offsets):
        mid=(endpoint(v._mpi_[0])+endpoint(v._mpi_[1]))/2
        truth.append(rounded_decimal(mid+Q(offset,100000),14))
    values=[iv.mpf(v) for v in truth]
    records=[]
    for k in range(200):
        out=iv_forward(values,k)
        row={'sample':k,'time_exact':str(Q(k,20))}
        for axis,v in zip(['x','y'],out):
            low,high=map(endpoint,v._mpi_)
            text=rounded_decimal((low+high)/2,6)
            assert max(abs(Q(text)-low),abs(Q(text)-high))<=Q(1,2000000)
            row[axis]=text
        records.append(row)
    write_json(HERE/'truth.json',{
        'purpose':'Held-out synthetic generator parameters; not read by solve()',
        'coordinate_order':COORDS,'theta_decimal':truth,
        'nominal_normalized_offsets_approximately':[x/100 for x in offsets],
        'source_distance':'6','prism_thickness':'3',
        'units':'Hz, degrees, refractive indices, native model length units',
    })
    write_json(HERE/'scan_input.json',{
        'model':'Exact coupled full-vector Snell, three ordered prisms',
        'time_contract':'exact sample/20, 200 samples; time_exact strings are authoritative',
        'observation_error_per_coordinate_exact':'1/2000000',
        'position_decimal_places':6,'samples':records,
        'additional_solver_input':'Original supplied +/- .001 box and its frozen observation projection; full-prior box discovery is not implemented',
    })
    with (HERE/'scan_input.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['sample','time_exact_seconds','x_observed','y_observed'])
        for row in records:w.writerow([row['sample'],row['time_exact'],row['x'],row['y']])
    print('Generated 200 six-decimal positions; generator truth saved separately.')


def solve():
    started=time.perf_counter()
    data=json.loads((HERE/'scan_input.json').read_text())
    assert len(data['samples'])==200
    assert all(Q(v['time_exact'])==Q(k,20) for k,v in enumerate(data['samples']))
    y=np.array([float(row[a]) for row in data['samples'] for a in ['x','y']])
    eta=float(Q(data['observation_error_per_coordinate_exact']))
    cpath=NOISE/'projection_noise_blend_1.npz'
    C=np.load(cpath)['C']
    theta0=center()
    # Deterministic start, independent of held-out truth and of observations.
    x=np.array([.8 if j%2==0 else -.8 for j in range(18)])
    initial=theta0+x/1000
    history=[];best=None
    for iteration in range(80):
        theta=theta0+x/1000
        f,_,_=forward(theta)
        step=C@(y-f)
        measure=float(max(abs(step)))
        if best is None or measure<best[0]:best=(measure,x.copy(),theta.copy())
        history.append({'iteration':iteration,'projected_step_inf':measure,
                        'full_residual_inf':float(max(abs(f-y)))})
        if measure<2e-9:break
        x=np.clip(x+step,-1,1)
    projected=best[2]
    candidate=projected.copy()
    refinements=[]
    # Full residual constraints are separate from the projection equations.
    # A few local minimax LP corrections can satisfy every observation slab.
    for iteration in range(12):
        f,J,_=forward(candidate)
        before=float(max(abs(f-y)))
        if before<=.9999*eta:break
        normalized=(candidate-theta0)*1000
        A=J*1e4
        rows=np.r_[np.c_[A,-np.ones(400)],np.c_[-A,-np.ones(400)]]
        residual=(f-y)*1e7
        bounds=[(max(-.05,-1-v),min(.05,1-v)) for v in normalized]+[(0,None)]
        fit=linprog(np.r_[np.zeros(18),1],A_ub=rows,b_ub=np.r_[-residual,residual],
                    bounds=bounds,method='highs',options={
                        'primal_feasibility_tolerance':1e-9,
                        'dual_feasibility_tolerance':1e-9})
        assert fit.success,fit.message
        proposed=candidate+fit.x[:18]/1000
        fn,_,_=forward(proposed)
        after=float(max(abs(fn-y)))
        refinements.append({'iteration':iteration,'old_residual_inf':before,'new_residual_inf':after})
        if after>=before:break
        candidate=proposed
    final,_,guards=forward(candidate)
    write_json(HERE/'solver_result.json',{
        'scope':'Numerical local recovery; separate interval audit decides certified claims',
        'coordinate_order':COORDS,
        'initial_theta':initial.tolist(),
        'initial_normalized_vector':[.8 if j%2==0 else -.8 for j in range(18)],
        'projected_candidate':projected.tolist(),
        'recovered_theta':candidate.tolist(),
        'iteration_history':history,
        'minimax_polish_history':refinements,
        'full_residual_inf_float':float(max(abs(final-y))),
        'full_slab_fit_float':bool(max(abs(final-y))<=eta),
        'guard_minima_float':guards,
        'supplied_box':'Original exact witness center +/- .001 in each native coordinate',
        'truth_used_by_solver':False,
        'solver_data_files_read':['scan_input.json',str(cpath.relative_to(FULL))],
        'model_prior_information':'Original box center/formula, exact coupled physics, original sample clock; no blind box discovery',
        'finite_iteration_claim':'Floating iterations are proposals; final point is audited independently',
        'input_sha256':digest(HERE/'scan_input.json'),
        'projection_sha256':digest(cpath),
        'source_sha256':digest(Path(__file__)),
        'elapsed_seconds':time.perf_counter()-started,
    })
    print('Recovered from scan only within supplied box.')
    print('Residual',max(abs(final-y)),'allowance',eta,'steps',len(history),'LPs',len(refinements))


def compare():
    truth=json.loads((HERE/'truth.json').read_text())
    result=json.loads((HERE/'solver_result.json').read_text())
    recovered=result['recovered_theta']
    rows=[]
    for name,a,b in zip(COORDS,truth['theta_decimal'],recovered):
        error=abs(Q.from_float(b)-Q(a))
        rows.append({'coordinate':name,'true_decimal':a,'recovered_binary64':b,
                     'absolute_error_exact':str(error),'absolute_error_float':float(error),
                     'within_0_001':error<=Q(1,1000)})
    write_json(HERE/'comparison.json',{
        'scope':'Held-out truth is inspected only after solve() returns',
        'all_18_within_target':all(row['within_0_001'] for row in rows),
        'max_actual_native_error':max(row['absolute_error_float'] for row in rows),
        'limiting_coordinate':max(rows,key=lambda row:row['absolute_error_float'])['coordinate'],
        'rows':rows,'truth_sha256':digest(HERE/'truth.json'),
        'solver_result_sha256':digest(HERE/'solver_result.json'),
    })
    with (HERE/'parameter_comparison.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['parameter','true','recovered','absolute_error','within_0.001'])
        for row in rows:w.writerow([row['coordinate'],row['true_decimal'],row['recovered_binary64'],row['absolute_error_float'],row['within_0_001']])
    print('All 18 within .001:',all(row['within_0_001'] for row in rows))
    print('Maximum actual native error:',max(row['absolute_error_float'] for row in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['generate','solve','compare'])
    args=p.parse_args()
    {'generate':generate,'solve':solve,'compare':compare}[args.stage]()
