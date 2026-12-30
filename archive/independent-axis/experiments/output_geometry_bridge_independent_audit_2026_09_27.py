"""Independent symbolic/source audit; no optical values or graph contraction."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import hashlib
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint as C
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.output_geometry_bridge_2026_09_27 import (
    build_output_geometry_bridge as build, verify_output_geometry_bridge as verify,
    bridge_for_cell as attach)


def independent_range(poly,bounds):
    # Exact monomial extrema; no graph/state polynomial is evaluated.
    lower=upper=F(0)
    for monomial,coefficient in poly.terms.items():
        if not monomial:
            low=high=F(1)
        elif len(monomial)==2 and monomial[0]==monomial[1]:
            a,b=bounds[monomial[0]]
            low=F(0) if a<=0<=b else min(a*a,b*b)
            high=max(a*a,b*b)
        else:
            terms=[S.prod(values) for values in product(*(bounds[j] for j in monomial))]
            low,high=min(terms),max(terms)
        lower+=min(coefficient*low,coefficient*high)
        upper+=max(coefficient*low,coefficient*high)
    return F(lower),F(upper)


def main():
    checks=[]
    def check(label,result):
        assert result,label
        checks.append(label)
    graph=build_reduced_transfer_graph(3)
    pairs=((0,0,2),(1,2,0),(0,1,2))
    proof=build(graph,pairs=pairs,pivots=((0,1),))
    extended=proof['graph']
    check('actual source accepted with opposite cross-axis sample order',verify(graph,None,proof))
    bounds=dict(graph.rational_bounds)
    for definition in proof['definitions']:
        enclosure=independent_range(definition['polynomial'],bounds)
        j=definition['index']
        check('independent whole-cell auxiliary interval '+definition['label'],
              extended.rational_bounds[j]==enclosure)
        bounds[j]=enclosure

    # Recheck all ideal membership identities with a second polynomial engine.
    symbols=S.symbols('z:'+str(len(extended.variable_names)))
    def expr(poly):
        return sum((S.Rational(c.numerator,c.denominator)*S.prod(symbols[j] for j in m)
                    for m,c in poly.terms.items()),S.Integer(0))
    equations={c.label:c.polynomial for c in extended.equalities}
    check('independent Sympy ideal-membership replay',all(
        S.expand(expr(equations[p['label']])-sum(expr(mult)*expr(equations[parent])
                 for parent,mult in p['terms']))==0 for p in proof['identities']))
    d,delta,e,lo,hi=S.symbols('d delta e lo hi',real=True)
    numerator=d*delta+e
    cone=(numerator-lo*delta)*(hi*delta-numerator)
    check('sign-free cone identity independently expanded',S.expand(
        cone-delta**2*(d-lo)*(hi-d)-e*((lo+hi-2*d)*delta-e))==0)
    check('zero determinant retains numerator zero via exact equation',
          S.expand(cone.subs(delta,0))==-e**2)
    check('singleton cone is negative squared equality residual',
          S.expand(cone.subs(hi,lo)+(numerator-lo*delta)**2)==0)

    # Cell scoping must include upstream auxiliaries, not only the native18.
    index=graph.variable_names.index('output_0_0_K')
    narrow=dict(graph.rational_bounds)
    a,b=narrow[index];mid=(a+b)/2
    narrow[index]=(a,mid)
    local=build(graph,narrow,pairs=pairs,pivots=((0,1),))
    check('local coefficient-cell accepted',verify(graph,narrow,local))
    check('auxiliary broadening refused even with unchanged native18',
          attach(graph,graph.rational_bounds,local)['status']=='unresolved')
    child=dict(narrow);child[index]=(a,(a+mid)/2)
    attached=attach(graph,child,local)
    check('contained coefficient-cell inherits sound auxiliary envelopes',
          attached['status']=='ready' and attached['graph'].rational_bounds[index]==child[index] and
          all(attached['graph'].rational_bounds[j]==local['graph'].rational_bounds[j]
              for j in range(len(graph.variable_names),len(extended.variable_names))))

    for kind in ('source_removed','geometry_bound','cone_deleted','prior_deleted'):
        corrupt=deepcopy(proof)
        if kind=='source_removed':
            corrupt['graph'].equalities.pop(0)
        elif kind=='geometry_bound':
            corrupt['graph'].rational_bounds[12]=(F(100),F(100))
        elif kind=='cone_deleted':
            corrupt['graph'].inequalities.pop()
        else:
            corrupt['graph'].priors.pop()
        check('corruption rejected '+kind,not verify(graph,None,corrupt))
    # Explanatory metadata is not authority; reconstruction checks actual rows.
    metadata=deepcopy(proof);metadata['definitions']=();metadata['identities']=();metadata['cones']=()
    check('proof metadata is not trusted as a certificate',verify(graph,None,metadata))
    for suffix in ('source','beam','distance','axis'):
        corrupt=deepcopy(graph)
        label='output_0_0_y:value'
        j=next(j for j,c in enumerate(corrupt.equalities) if c.label==label)
        original=corrupt.equalities[j]
        extra={'source':P.variable(16),'beam':P.variable(14),
               'distance':P.variable(12),'axis':P.variable(17)}[suffix]
        corrupt.equalities[j]=C(label,original.polynomial+extra,'eq')
        try:
            build(corrupt,pairs=pairs,pivots=((0,1),))
            rejected=False
        except ValueError:
            rejected=True
        check('actual output binding rejects changed '+suffix,rejected)

    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('risley_lattice/output_geometry_bridge_2026_09_27.py',
             'experiments/output_geometry_bridge_independent_audit_2026_09_27.py')},
        optical_states_evaluated=0,optical_records_instantiated=0,
        optical_forward_calls=0,actual_optical_graph_contracted=False,
        verdict='Sound necessary symbolic extension; no full18 inverse or useful contraction theorem.')
    path=ROOT/'experiments/results/constructive_turbo_2026_09_27/output_geometry_bridge_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent symbolic/source checks')


if __name__=='__main__':
    main()
