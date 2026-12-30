"""All-domain shared-energy graph controls; no optical record or state values."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint as C
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_shared_energy_graph_2026_09_27 import (
    build_shared_energy_graph as build,verify_shared_energy_graph as verify,energy_graph_for_cell as attach)


def main():
    checks=[]
    def check(label,result):
        assert result,label
        checks.append(label)
    n,aa,kap,eh,el=S.symbols('n aa kap eh el',real=True)
    lower=el*(1+aa)-aa*(kap-2*n+2)
    upper=aa*kap-eh*(1+aa)
    material=(n+1)*el-(n-1)*eh
    check('cross-sample cut has exact positive-combination identity',S.expand(
        (1+aa)*material-(n+1)*lower-(n-1)*upper-2*aa*(kap-n*n+1))==0)
    z=S.symbols('z',positive=True)
    check('unknown energy-ratio relation yields index factor without frozen energies',S.expand(
        material-(8-6*n)*el+(n-1)*(eh-7*el))==0)
    # Free algebra intervals el=[.01,.1],eh=[.07,.7] give L=.07,U=.1;
    # their constant material cut is strictly positive for all n>1. Yet the
    # relational constraint eh=7el and el>0 forces n<=4/3 via the new cut.
    check('constant endpoint material cut misses this shared energy relation',S.expand(
        F(1,10)*(n+1)-F(7,100)*(n-1)-(3*n+17)/100)==0)
    check('relational index threshold is exactly four thirds',S.expand((8-6*n).subs(n,S.Rational(4,3)))==0)
    check('zero wedge allows all energies zero with unfixed glass',
          S.expand(lower.subs({aa:0,el:0}))==0 and S.expand(upper.subs({aa:0,eh:0}))==0 and
          S.expand(material.subs({eh:0,el:0}))==0)

    graph=build_reduced_transfer_graph(3)
    ports=tuple((p,k) for p in range(3) for k in range(3))
    pairs=tuple((p,k,l) for p in range(3) for k in range(3) for l in range(3) if k!=l)
    extension=build(graph,ports=ports,pairs=pairs)
    check('all three physical prism positions accepted',extension['status']=='ready')
    result=extension['graph']
    check('exact source-bound replay accepts',verify(graph,None,extension))
    check('bounded all-three-prism graph extension size',extension['added_variables']==9 and
          extension['added_equalities']==9 and extension['added_inequalities']==36)
    check('all original physical coordinates retained unknown',result.physical_names==graph.physical_names and
          all(result.rational_bounds[j]==graph.rational_bounds[j] for j in range(18)))
    check('every source equation retained',[(c.label,c.relation,c.polynomial.terms) for c in
          result.equalities[:len(graph.equalities)]]==[(c.label,c.relation,c.polynomial.terms) for c in graph.equalities])
    check('every source inequality retained',[(c.label,c.relation,c.polynomial.terms) for c in
          result.inequalities[:len(graph.inequalities)]]==[(c.label,c.relation,c.polynomial.terms) for c in graph.inequalities])
    check('all added constraints are quadratic',max(c.polynomial.degree for c in
          result.equalities[len(graph.equalities):]+result.inequalities[len(graph.inequalities):])<=2)
    check('no wedge or speed nonzero assumption introduced',all(c.relation=='ge' for c in
          result.inequalities[len(graph.inequalities):]) and extension['zero_wedge_branch_retained'])
    index={name:j for j,name in enumerate(graph.variable_names)}
    equations={c.label:c for c in result.equalities}
    inequalities={c.label:c for c in result.inequalities}
    for prism,k in ports:
        e=extension['energy_ports'][prism,k]
        incoming=[P.variable(index[f'beam_X_{axis}'] if prism==0 else index[f'prism_{axis}_{k}_{prism-1}_u'])
                  for axis in (0,1)]
        outgoing=[P.variable(index[f'prism_{axis}_{k}_{prism}_u']) for axis in (0,1)]
        expected=e['energy']-sum(((outgoing[axis]-incoming[axis])*(outgoing[axis]-incoming[axis])
                                for axis in (0,1)),P.constant(0))
        label=f'seg_{prism}_{k}_energy:value'
        check('exact paired-axis source energy definition '+str((prism,k)),
              equations[label].polynomial.terms==expected.terms and result.rational_bounds[e['index']][0]>=0)
    for proof in extension['cross_proofs']:
        prism=proof['prism'];nn=P.variable(9+prism);a2=P.variable(index[f'a2_{prism}'])
        cross=inequalities[proof['label']].polynomial
        residual=(1+a2)*cross-(nn+1)*inequalities[proof['lower']].polynomial-(nn-1)*inequalities[proof['upper']].polynomial
        residual=residual-2*a2*equations[proof['kappa_identity']].polynomial
        check('source-bound cross identity '+proof['label'],not residual.terms)

    local=dict(graph.rational_bounds)
    j=index['prism_0_0_0_u'];a,b=local[j];local[j]=(a,(a+b)/2)
    scoped=build(graph,local,ports=ports,pairs=pairs)
    check('narrowed direction source cell accepted',verify(graph,local,scoped))
    check('broader direction hull cannot reuse local energy bounds',attach(graph,None,scoped)['status']=='unresolved')
    child=dict(local);a,b=child[j];child[j]=(a,(a+b)/2)
    check('contained child inherits original whole-cell energy bounds',attach(graph,child,scoped)['status']=='ready')
    for kind in ('definition','envelope','cross_sign','energy_bound','source_equation','native_bound','prior'):
        corrupted=deepcopy(extension)
        if kind=='definition':
            c=corrupted['graph'].equalities[-1]
            corrupted['graph'].equalities[-1]=C(c.label,c.polynomial+1,c.relation)
        elif kind in ('envelope','cross_sign'):
            j=len(graph.inequalities) if kind=='envelope' else -1
            c=corrupted['graph'].inequalities[j]
            corrupted['graph'].inequalities[j]=C(c.label,-c.polynomial,c.relation)
        elif kind=='energy_bound':
            corrupted['graph'].rational_bounds[len(graph.variable_names)]=(F(0),F(0))
        elif kind=='source_equation':
            corrupted['graph'].equalities.pop(0)
        elif kind=='native_bound':
            corrupted['graph'].rational_bounds[9]=(F(3,2),F(3,2))
        else:
            corrupted['graph'].priors.pop()
        check('corruption rejected '+kind,not verify(graph,None,corrupted))
    for cap in ({'max_ports':8},{'max_pairs':17},{'max_rational_bits':1}):
        answer=build(graph,ports=ports,pairs=pairs,**cap)
        check('budget exhaustion retains unresolved '+str(cap),answer['status']=='unresolved' and answer['graph'] is None)
    for selected in (((True,0),),((0,0),(0,0)),((3,0),)):
        check('malformed energy ports rejected '+str(selected),build(graph,ports=selected)['status']=='unresolved')
    check('cross-pair without both selected ports refused',build(graph,ports=((0,0),),pairs=((0,0,1),))['status']=='unresolved')
    bad=deepcopy(graph);label='prism_1_1_2:gain_invariant'
    j=next(j for j,c in enumerate(bad.equalities) if c.label==label)
    c=bad.equalities[j];bad.equalities[j]=C(label,c.polynomial+1,'eq')
    check('corrupted required upstream gain identity refused',build(bad,ports=ports,pairs=pairs)['status']=='unresolved')
    check('source mutation invalidates prior graph extension',not verify(bad,None,extension))

    report=dict(status='PASS',check_count=len(checks),checks=checks,
        added_variables=extension['added_variables'],added_equalities=extension['added_equalities'],
        added_inequalities=extension['added_inequalities'],all18_unknown_coordinates_retained=True,
        energy_ratio_example_uses_free_algebra_symbols=True,optical_observations_instantiated=0,
        optical_states_evaluated=0,optical_forward_calls=0,actual_optical_graph_contracted=False,
        full18_recovery_claimed=False,source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('risley_lattice/optical_shared_energy_graph_2026_09_27.py',
             'risley_lattice/optical_shared_cut_2026_09_27.py',
             'risley_lattice/reduced_transfer_graph.py',
             'experiments/optical_shared_energy_graph_2026_09_27_control.py')})
    target=ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_shared_energy_graph_2026_09_27.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'exact symbolic graph checks;',extension['added_variables'],'energy variables')


if __name__=='__main__':
    main()
