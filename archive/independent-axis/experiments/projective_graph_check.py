"""Three fixed cases, four samples: bounded projective encoding diagnostics.

No inverse solve or population experiment. A 60-second watchdog bounds this
check. Exact bound inequalities and floating parity are distinguished below.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import sys
import json
import time
import hashlib
import threading
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
from risley_lattice.projective_graph import build_projective_graph
from risley_lattice.fmodel import forward_point
from risley_lattice.model import LO,HI,vec2pat


def main():
    start=time.perf_counter()
    graph=build_projective_graph(4)
    angular=[]
    for name,multiple,bound in [('h',F(7,40),F(2,3)),('a',F(1,10),F(1,3)),
                                ('p',F(1,20),F(1,6)),('beam',F(5,36),F(1,2))]:
        x=F(22,7)*multiple
        upper=x/(1-x*x/2)
        assert x*x<2 and upper<=bound
        angular.append(dict(coordinate=name,angle_upper_rational=str(x),
                            proved_tangent_upper=str(upper),chosen_outer_bound=str(bound)))
    assert F(17,16)**2>=1+F(1,3)**2
    assert F(9,8)**2>=1+F(1,2)**2
    assert all(graph.rational_bounds[j]==(F.from_float(float(LO[j])),F.from_float(float(HI[j])))
               for j in range(9,12))
    assert len(graph.rational_bounds)==len(graph.variable_names)
    assert all(lo<=hi for lo,hi in graph.rational_bounds.values())
    assert graph.statistics()['maximum_degree']==2
    assert not any(name.endswith('_lambda') for name in graph.variable_names)
    base=np.array([2.7,-1.2,.45,8.,-6.,10.,3.,-5.,7.,1.47,1.58,1.66,
                   120.,6.,1.,-2.,.5,-.4])
    zero=base.copy();zero[3]=0
    collision=base.copy();collision[:3]=[2.7,.45,.45]
    cases=[]
    witnesses=[]
    for name,theta in [('fixed_regular',base),('zero_first_wedge',zero),('exact_collision',collision)]:
        witness=graph.witness_from_theta(theta)
        diagnostic=graph.evaluate(witness)
        output=graph.output(witness)
        midpoint,radius,margins=forward_point(theta,n_points=4,time_limit=.2)
        canonical=vec2pat(theta,n_points=4,time_limit=.2)
        difference=float(np.max(abs(output.ravel()-midpoint)))
        assert diagnostic['max_scaled_equality_residual']<1e-12
        assert diagnostic['max_numeric_bound_violation']<1e-12
        assert not diagnostic['failed_closed_guards']
        assert difference<1e-9*max(1.,float(np.max(abs(midpoint))))
        eta=F(1,1000000)
        data=graph.observation_constraints(output,eta)
        tighter=graph.tightened_bounds(output,eta)
        assert all(c.polynomial.evaluate(witness)>=0 for c in data)
        assert all(float(lo)-1e-12<=witness[i]<=float(hi)+1e-12 for i,(lo,hi) in tighter.items())
        cases.append(dict(case=name,theta_native=theta.tolist(),diagnostic=diagnostic,
                          model_midpoint_sup_difference=difference,
                          canonical_sup_difference=float(np.max(abs(output-canonical))),
                          interval_model_radius_max=float(np.max(radius)),
                          reference_physical_margins=margins,
                          derived_endpoint_scale_lower_min=float(min(tighter[i][0] for row in graph.output_scale_indices for i in row)),
                          data_allowance=str(eta),
                          data_scope='Floating projective outputs for diagnostic band checks; no exact compatibility proof'))
        witnesses.append(witness)
    # A normalized point at infinity on the flat workpiece cannot meet any
    # finite observation band. This checks both possible signs explicitly.
    finite_output=graph.output(witnesses[0])
    data=graph.observation_constraints(finite_output,F(1,1000000))
    infinity=[]
    for sign in (-1,1):
        w=witnesses[0].copy()
        w[graph.output_indices[0][0]]=sign
        w[graph.output_height_indices[0][0]]=0
        w[graph.output_scale_indices[0][0]]=0
        values=[data[j].polynomial.evaluate(w) for j in (0,1)]
        assert min(values)<0
        infinity.append(dict(p=sign,h=0,s=0,first_coordinate_band_values=values,
                             rejected_by_finite_data=True))
    sources=['risley_lattice/projective_graph.py','risley_lattice/algebraic_graph.py',
             'experiments/projective_graph_check.py','risley_lattice/fmodel.py','risley_lattice/ivx.py']
    result=dict(passed=True,seconds=time.perf_counter()-start,hard_wall_seconds=60,
                graph_statistics=graph.statistics(),angular_bound_proofs=angular,
                normal_bounds_verified_by_exact_squares=True,
                original_binary64_glass_endpoints_preserved=True,
                cases=cases,infinite_endpoint_controls=infinity,
                source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
                scope='Bounded outer encoding and parity checks only; no physical existence, inverse, global accuracy or recovery certificate')
    path=ROOT/'experiments/results/algebraic_2026_09_16/projective_graph_check.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,seconds=result['seconds'],statistics=graph.statistics(),output=str(path)),indent=2))


if __name__=='__main__':
    timer=threading.Timer(60.,lambda:os._exit(124));timer.daemon=True;timer.start()
    try:
        main()
    finally:
        timer.cancel()
