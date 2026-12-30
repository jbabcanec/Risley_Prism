"""Symbolic root-envelope and exact LP-relaxation controls; no optical states."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint as C
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_cone_envelopes_2026_09_27 import (
    optical_ports,checked_port,support_cut,glass_corner_cuts,corner_cuts_for_cell,build_envelopes,
)
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def linear_value(row, point):
    return sum((a*point[i] for i,a in row.items()),F(0))


def main():
    checks=[]
    def check(name,condition):
        checks.append(dict(name=name,passed=bool(condition)))
        if not condition:
            raise AssertionError(name)

    structures=[]
    for samples in (1,3,200):
        graph=build_reduced_transfer_graph(samples)
        original=len(graph.equalities),len(graph.inequalities),len(graph.variable_names)
        out=build_envelopes(graph,port_limit=None if samples<200 else 8)
        check(f'{samples}:canonical source identities checked',not out['rejected_ports'])
        check(f'{samples}:all scalar cone ports found',out['recognized_ports']==18*samples+2)
        check(f'{samples}:source graph unchanged',(len(graph.equalities),len(graph.inequalities),len(graph.variable_names))==original)
        check(f'{samples}:full eighteen-coordinate prefix retained',len(graph.physical_names)==18)
        check(f'{samples}:all added cuts linear',all(c.polynomial.degree<=1 for c in out['constraints']))
        check(f'{samples}:no existence verdict',not out['physical_existence_claimed'])
        structures.append(dict(samples=samples,source_variables=original[2],
            recognized_ports=out['recognized_ports'],checked_ports=out['selected_ports'],
            linear_cuts=len(out['constraints']),optical_evaluations=0))
    graph=build_reduced_transfer_graph(1)
    glass=next(p for p in optical_ports(graph) if p['kind']=='glass')
    circle=next(p for p in optical_ports(graph) if p['kind']=='air')
    check('nonunit support direction rejected',support_cut(graph,circle,(1,1)) is None)
    check('zero and rational-unit directions accepted',all(support_cut(graph,circle,d) is not None for d in ((0,0),(F(3,5),F(4,5)),(F(-3,5),F(4,5)))))
    corrupt=deepcopy(graph)
    changed=next(i for i,c in enumerate(corrupt.equalities) if c.label==glass['label'])
    old=corrupt.equalities[changed]
    corrupt.equalities[changed]=C(old.label,old.polynomial+1,'eq')
    check('altered source polynomial rejected',checked_port(corrupt,glass) is None)
    negative=deepcopy(graph);negative.rational_bounds[glass['w']]=(-1,2)
    check('wrong Lorentz branch rejected',support_cut(negative,glass,(F(3,5),F(4,5))) is None)
    negative_root=deepcopy(graph);negative_root.rational_bounds[glass['y']]=(-2,2)
    check('negative glass square-root branch rejected',glass_corner_cuts(negative_root,glass,negative_root.rational_bounds) is None)
    full=glass_corner_cuts(graph,glass,graph.rational_bounds)
    check('full source rectangle rechecks',corner_cuts_for_cell(graph,graph.rational_bounds,full) is not None)
    source=dict(graph.rational_bounds);ni,xi=glass['w'],glass['x']
    nlo,nhi=source[ni];xlo,xhi=source[xi]
    source[ni]=(nlo,(nlo+nhi)/2);source[xi]=(xlo,(xlo+xhi)/2)
    local=glass_corner_cuts(graph,glass,source)
    check('sibling or broadened rectangle cannot inherit local planes',corner_cuts_for_cell(graph,graph.rational_bounds,local) is None)
    forged=deepcopy(local);forged['planes']=((0,0,999),);forged['constraints']=()
    restored=corner_cuts_for_cell(graph,source,forged)
    check('reported plane values are not trusted',restored is not None and tuple(c.polynomial.terms for c in restored)==tuple(c.polynomial.terms for c in local['constraints']))
    for singleton_n,singleton_x in ((True,False),(False,True),(True,True)):
        cell=dict(source)
        for idx,flag in ((ni,singleton_n),(xi,singleton_x)):
            if flag:
                lo,hi=cell[idx];cell[idx]=((lo+hi)/2,)*2
        result=glass_corner_cuts(graph,glass,cell)
        check(f'singleton coordinates {singleton_n}:{singleton_x} retained',result is not None and len(result['constraints'])==1)

    # This is the abstract concave root function on rectangles. None of its
    # scalar points is substituted into a ray, rotor, record or optical state.
    n,x,B,q=(P.variable(i) for i in range(4))
    root_graph=SimpleNamespace(variable_names=['n','x','B','q'],
        rational_bounds={0:(F(13,10),F(9,5)),1:(F(-1),F(1)),2:(F(4,5),F(181,100)),3:(F(-3),F(3))},
        equalities=[C('abstract_glass_root',B*B+x*x-n*n,'eq')],inequalities=[])
    port=dict(kind='glass',label='abstract_glass_root',w=0,x=1,y=2,identity_sign=-1)
    rng=random.Random(92726)
    comparisons=0
    for trial in range(100):
        nl,nh=sorted((F(rng.randrange(130,181),100),F(rng.randrange(130,181),100)))
        xl,xh=sorted((F(rng.randrange(-100,101),100),F(rng.randrange(-100,101),100)))
        cell=dict(root_graph.rational_bounds);cell[0]=(nl,nh);cell[1]=(xl,xh)
        out=glass_corner_cuts(root_graph,port,cell)
        check(f'concave rectangle {trial} built',out is not None)
        for a,b,c in out['planes']:
            for i in range(3):
                for j in range(3):
                    nv=nl+(nh-nl)*F(i,2);xv=xl+(xh-xl)*F(j,2)
                    line=a*nv+b*xv+c
                    check(f'concave lower plane {trial}:{i}:{j}:{comparisons}',line<=0 or line*line<=nv*nv-xv*xv)
                    comparisons+=1

    # Exact pseudo-point in the old McCormick lift, not a physical state.
    # It violates the new lower plane. This proves strict relaxation gain
    # without interpreting a numerical optimizer's solution as evidence.
    envelope=glass_corner_cuts(root_graph,port,root_graph.rational_bounds)
    alpha,zero,beta=envelope['planes'][0]
    check('symmetric full-box lower hull has no x coefficient',zero==0)
    root_graph.equalities.append(C('correlated_objective',q-B+alpha*n,'eq'))
    old_lp=build_relaxation(root_graph,root_graph.rational_bounds)
    nv,bv=F(31,20),F(23,20);qv=bv-alpha*nv
    raw=(nv,F(0),bv,qv)
    witness=[(raw[i]-old_lp.centers[i])/old_lp.scales[i] for i in range(4)]+[F(0)]*len(old_lp.products)
    for (i,j),idx in old_lp.products.items():
        witness[idx]=witness[i]*witness[j]
    witness[old_lp.products[(0,0)]]=1
    witness[old_lp.products[(1,1)]]=1
    cb,sb=old_lp.centers[2],old_lp.scales[2]
    lifted_n2=nv*nv+old_lp.scales[0]**2
    witness[old_lp.products[(2,2)]]=(lifted_n2-1-cb*cb-2*cb*(bv-cb))/(sb*sb)
    check('pseudo-point obeys every exact lifted bound',all(lo<=v<=hi for v,(lo,hi) in zip(witness,old_lp.bounds)))
    check('pseudo-point obeys every exact old LP equality',all(linear_value(row,witness)==rhs for row,rhs in zip(old_lp.eq_rows,old_lp.eq_rhs)))
    check('pseudo-point obeys every exact old LP inequality',all(linear_value(row,witness)<=rhs for row,rhs in zip(old_lp.ub_rows,old_lp.ub_rhs)))
    check('new global root envelope strictly removes old pseudo-point',qv<beta-F(1,100))
    check('pseudo-point is explicitly not on the root graph',bv*bv!=nv*nv)
    contractor=VerifiedLPContractor(root_graph.variable_names,root_graph.equalities)
    base=contractor.contract(root_graph.rational_bounds,coordinates=(3,),include_events=True)
    strong=contractor.contract(root_graph.rational_bounds,coordinates=(3,),extra_constraints=envelope['constraints'],include_events=True)
    check('verified LP carries new correlation to objective coordinate',strong['box'][3][0]>base['box'][3][0]+F(8,100))
    check('new exact bound respects valid outward corner rounding',strong['box'][3][0]<=beta and beta-strong['box'][3][0]<F(1,10**12))

    sources=[Path(__file__),ROOT/'risley_lattice/optical_cone_envelopes_2026_09_27.py',
        ROOT/'risley_lattice/reduced_transfer_graph.py',ROOT/'risley_lattice/polynomial_lp.py',
        ROOT/'risley_lattice/poly_dual.py',ROOT/'risley_lattice/verified_lp_contractor_2026_09_27.py']
    report=dict(status='PASS',checks=checks,scalar_plane_comparisons=comparisons,structural_sweeps=structures,
        strict_relaxation_witness=dict(normalized_lift=witness,original_algebraic_coordinates=raw,
            violated_plane_constant=beta,not_a_physical_state=True),
        verified_lp_baseline=base,verified_lp_with_envelope=strong,
        optical_records_evaluated=0,physical_states_evaluated=0,optical_inverse_trials=0,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/optical_cone_envelopes_control.json'
    output.write_text(json.dumps(report,default=str,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),scalar_plane_comparisons=comparisons,
        old_correlated_lower=float(base['box'][3][0]),new_correlated_lower=float(strong['box'][3][0]),optical_evaluations=0)))


if __name__=='__main__':
    main()
