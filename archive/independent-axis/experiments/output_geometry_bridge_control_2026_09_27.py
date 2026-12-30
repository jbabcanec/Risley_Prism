"""Exact all-domain output identities and a nonphysical LP separation proof.

No optical observations, native states, graph witness evaluators, contractors
on actual optical equations, or forward calls are used.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.output_geometry_bridge_2026_09_27 import (
    build_output_geometry_bridge,verify_output_geometry_bridge,bridge_for_cell,_fingerprint)
from risley_lattice.polynomial_lp import build_relaxation


def main():
    checks=[]
    def check(name,value):
        if not value:
            raise AssertionError(name)
        checks.append(name)
    graph=build_reduced_transfer_graph(3)
    before=_fingerprint(graph)
    selection=((0,0,1),(1,0,1),(0,1,2),(1,1,2))
    bridge=build_output_geometry_bridge(graph,pairs=selection,pivots=((0,1),(2,3)))
    extended=bridge['graph']
    check('actual symbolic output graph accepted',bridge['status']=='ready')
    check('source remains unchanged',_fingerprint(graph)==before)
    check('fresh exact reconstruction accepts',verify_output_geometry_bridge(graph,None,bridge))
    check('all18 physical coordinates and their bounds retained',extended.physical_names==graph.physical_names and
          all(extended.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
    check('every source equation and guard retained',
          [c.polynomial.terms for c in extended.equalities[:len(graph.equalities)]]==[c.polynomial.terms for c in graph.equalities] and
          [(c.relation,c.polynomial.terms) for c in extended.inequalities[:len(graph.inequalities)]]==
          [(c.relation,c.polynomial.terms) for c in graph.inequalities])
    check('all lifted equations remain quadratic',max(c.polynomial.degree for c in extended.equalities+extended.inequalities)<=2)
    check('selected cross-axis bridge has bounded size',bridge['added_variables']==18 and bridge['added_equalities']==30 and
          bridge['added_inequalities']==4)
    equations={c.label:c for c in extended.equalities}
    for proof in bridge['identities']:
        residual=equations[proof['label']].polynomial
        for parent,multiplier in proof['terms']:
            residual=residual-multiplier*equations[parent].polynomial
        check('identity replay:'+proof['label'],not residual.terms)
    for proof in bridge['cones']:
        c=next(c for c in extended.inequalities if c.label==proof['label'])
        lo,hi=proof['interval'];v=P.variable(proof['coordinate']);D=proof['determinant'];N=proof['numerator']
        e=equations[proof['relation']].polynomial
        residual=c.polynomial-D*D*(v-lo)*(hi-v)-e*((lo+hi-2*v)*D-e)
        check('rank-free cone replay:'+proof['label'],not residual.terms and c.relation=='ge')
    check('no determinant nonzero guard added',all(c.relation=='ge' for c in extended.inequalities[len(graph.inequalities):]))

    # The same algebra covers negative/reversed pairs and identically rank-zero pivots.
    rank_zero=build_output_geometry_bridge(graph,pairs=((0,0,1),(0,1,0)),pivots=((0,1),))
    check('opposite pair rank degeneracy retained',rank_zero['status']=='ready' and
          verify_output_geometry_bridge(graph,None,rank_zero) and not rank_zero['requires_nonzero_determinant'])
    singleton=dict(graph.rational_bounds);singleton[12]=(F(75),F(75));singleton[13]=(F(4),F(4))
    fixed_cell=build_output_geometry_bridge(graph,singleton,pairs=selection,pivots=((0,1),))
    check('zero-width geometry cells handled algebraically',verify_output_geometry_bridge(graph,singleton,fixed_cell))
    check('subset source-cell attachment accepts',bridge_for_cell(graph,singleton,bridge)['status']=='ready')
    check('broader cell cannot reuse local geometry cones',bridge_for_cell(graph,None,fixed_cell)['status']=='unresolved')
    for cap in ({'max_pairs':3},{'max_pivots':1},{'max_syzygies':3},{'max_rational_bits':4}):
        answer=build_output_geometry_bridge(graph,pairs=selection,pivots=((0,1),(2,3)),**cap)
        check('resource limit preserves unresolved:'+str(cap),answer['status']=='unresolved' and answer['graph'] is None)
    broken=deepcopy(bridge)
    broken['graph'].equalities[-1]=Constraint(broken['graph'].equalities[-1].label,P.constant(1),'eq')
    check('corrupt derived equation rejected',not verify_output_geometry_bridge(graph,None,broken))
    broken=deepcopy(bridge)
    broken['graph'].inequalities[-1]=Constraint(broken['graph'].inequalities[-1].label,
        -broken['graph'].inequalities[-1].polynomial,'ge')
    check('reversed cone sign rejected',not verify_output_geometry_bridge(graph,None,broken))
    broken=deepcopy(bridge);last=len(broken['graph'].variable_names)-1
    broken['graph'].rational_bounds[last]=(F(0),F(0))
    check('unjustified auxiliary bound rejected',not verify_output_geometry_bridge(graph,None,broken))
    broken=deepcopy(graph);label='output_0_0_y:value'
    j=next(j for j,c in enumerate(broken.equalities) if c.label==label)
    broken.equalities[j]=Constraint(label,broken.equalities[j].polynomial+P.variable(14),'eq')
    try:
        build_output_geometry_bridge(broken,pairs=selection)
        refused=False
    except ValueError:
        refused=True
    check('modified shared-beam output equation refused',refused)
    check('source modification invalidates prior extension',not verify_output_geometry_bridge(broken,None,bridge))
    invalid_axes=build_reduced_transfer_graph(3);invalid_axes.output_indices[0].reverse()
    try:
        build_output_geometry_bridge(invalid_axes,pairs=selection)
        refused=False
    except ValueError:
        refused=True
    check('axis/index mismatch refused',refused)

    # Strictness proof for the output equation's McCormick relaxation. These
    # are free algebra symbols, not values assigned to an optical trace.
    # Specialize the output block to Z=q*S=K*S, K=2*q, with positive free Z.
    q,K,S,Z=[P.variable(i) for i in range(4)]
    abstract=SimpleNamespace(variable_names=['q','K','S','Z'],
        equalities=[Constraint('proportional_gain',K-2*q,'eq'),
                    Constraint('output_1',Z-q*S,'eq'),Constraint('output_2',Z-K*S,'eq')],inequalities=[])
    box=((F(1),F(2)),(F(2),F(4)),(F(0),F(1)),(F(1),F(2)))
    lp=build_relaxation(abstract,box)
    # q=3/2,K=3,S=1/2,Z=1, but the two formal product slots are
    # q*S=1 and K*S=1. It is deliberately NOT a nonlinear witness.
    pseudo=[F(0),F(0),F(0),F(-1)]+[F(0)]*len(lp.products)
    pseudo[lp.products[(0,2)]]=F(1)
    pseudo[lp.products[(1,2)]]=F(-1)
    check('base output McCormick pseudo-point satisfies every exact row',
          all(sum((a*pseudo[j] for j,a in row.items()),F(0))==rhs for row,rhs in zip(lp.eq_rows,lp.eq_rhs)) and
          all(sum((a*pseudo[j] for j,a in row.items()),F(0))<=rhs for row,rhs in zip(lp.ub_rows,lp.ub_rhs)) and
          all(lo<=v<=hi for v,(lo,hi) in zip(pseudo,lp.bounds)))
    # Pair cancellation adds A-B=0 for A=K*Z,B=q*Z. Their native
    # McCormick inequalities imply A-B >= K-q=q>=1, a contradiction.
    A,B=P.variable(4),P.variable(5)
    gain_equation=K-2*q;pair_equation=A-B
    lower_A=A-K-2*Z+2
    upper_B=q+2*Z-2-B
    lower_q=q-1
    check('new pair lift has exact Farkas contradiction',not
          (lower_A+upper_B+lower_q-pair_equation+gain_equation+1).terms)
    check('two used McCormick rows are valid box products',not
          ((K*Z-K-2*Z+2)-(K-2)*(Z-1)).terms and not
          ((q+2*Z-2-q*Z)-(2-q)*(Z-1)).terms)

    source_files=['risley_lattice/output_geometry_bridge_2026_09_27.py',
                  'risley_lattice/reduced_transfer_graph.py','risley_lattice/polynomial_lp.py',
                  'experiments/output_geometry_bridge_control_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        original_variables=len(graph.variable_names),original_equalities=len(graph.equalities),
        added_variables=bridge['added_variables'],added_equalities=bridge['added_equalities'],
        added_inequalities=bridge['added_inequalities'],all_domain_identity_count=len(bridge['identities']),
        cone_identity_count=len(bridge['cones']),source_graph_fingerprint=before,
        extended_graph_fingerprint=bridge['extended_fingerprint'],
        exact_lp_strictness_certificate='sum of three valid inequalities = pair equality - gain equality - 1',
        algebraic_pseudo_point_is_not_physical=True,free_output_symbol_not_an_observation=True,
        optical_records_instantiated=0,optical_forward_calls=0,optical_states_evaluated=0,
        actual_optical_graph_contracted=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_files})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/output_geometry_bridge_control.json'
    output.write_text(json.dumps(report,default=str,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'checks;',len(bridge['identities']),'all-domain identities;',len(bridge['cones']),'rank-free cone proofs')


if __name__=='__main__':
    main()
