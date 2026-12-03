"""Independent generic derivative and symbolic optical-source audit."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import seven_degree_covariance_source_2026_09_27 as target
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice import source_covariance_certificate_2026_09_27 as cov
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    # An unrelated rational/radical DAG: all three symbolic partials checked
    # against hand-computed exact values, not the author's derivative fixture.
    b=ar.ExpressionBuilder();x,y,z=(b.input(n) for n in ('x','y','z'))
    f=(16+x.square()).sqrt()*(y-z)+x*y/(2+z)+z.square()
    generic=b.freeze({'f':f});copy=target._copy_builder(generic,10000)
    derivatives=target._symbolic_gradients(copy,generic,(f.index,),('x','y','z'))[f.index]
    derivative_dag=copy.freeze(dict(zip(('dx','dy','dz'),derivatives)))
    values=ar.evaluate_dag(derivative_dag,{'x':3,'y':2,'z':1})
    for name,expected in (('dx',F(19,15)),('dy',F(6)),('dz',-F(11,3))):
        pair=values['output_intervals'][name]
        check('independent exact generic partial '+name,pair[0]<=expected<=pair[1])
    check('generic derivative preserves all original source nodes',derivative_dag.nodes[:len(generic.nodes)]==generic.nodes)
    # Independent chain-rule algebra, including the normalized source units.
    aa,dd,cc,zz,pp,flat=sp.symbols('a d c z p flat',real=True,nonzero=True)
    B=sp.Function('B')(aa);G=sp.Function('G')(aa)
    Fphys=B+pp*G;arg=(Fphys-flat)/dd
    S=G/(1+arg**2);ratio=sp.diff(Fphys,aa)*(1+aa**2)**sp.Rational(3,2)/(dd*cc*G)
    wedge_coordinate=cc*aa/sp.sqrt(1+aa**2)
    check('tan-to-sine derivative has the three-halves factor',sp.simplify(1/sp.diff(wedge_coordinate,aa)-(1+aa**2)**sp.Rational(3,2)/cc)==0)
    check('physical source derivative requires multiplication by d',sp.simplify(dd*sp.diff(sp.atan(arg),pp)-S)==0)
    check('normalized source z derivative equals G over atan denominator',sp.simplify(sp.diff(sp.atan(arg.subs(pp,dd*zz)),zz)-S.subs(pp,dd*zz))==0)
    check('fixed-source wedge derivative equals S times full response column',sp.simplify(sp.diff(sp.atan(arg),aa)/sp.diff(wedge_coordinate,aa)-S*ratio)==0)
    # The reduced normal gives the same effective sine, including zero wedges.
    rr=sp.symbols('rotor',real=True);R=sp.sqrt(1+aa**2)
    check('effective face normal normalization keeps only signed sine input',sp.simplify((1+aa**2*(1-rr**2))/(1+aa**2)-(1-(aa*rr/R)**2))==0)

    forbidden=AssertionError('Numerical optical operations forbidden in source audit')
    patches=[patch.object(ReducedTransferGraph,n,side_effect=forbidden)
             for n in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'),(ar,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),
        (smooth,'enclose_taylor'),(cov,'certify_covariance'))]
    for p in patches:p.start()
    try:
        graph=build_reduced_transfer_graph(3);original_fp=target._fingerprint(graph)
        compiled=target.compile_seven_degree_covariance_source(graph,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5))
        check('source-only X sparse program compiles',compiled['status']=='ready')
        check('source-only X program replays exact caller context',target.verify_seven_degree_covariance_source(graph,compiled,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5)))
        c=compiled['declaration'];dag=compiled['dag'];out=dict(dag.outputs)
        check('all14 nonlinear and4 affine inputs retained',len(dag.input_names)==18 and dag.input_names[-4:]==target.AFFINE_NAMES)
        check('full native affine outer box retained',c['input_bounds'][-4:]==target.NATIVE_AFFINE_BOX)
        check('original full canonical domain prefix retained',dag.nodes[:len(compiled['source']['dag'].nodes)]==compiled['source']['dag'].nodes)
        check('unclipped source contains no min or max',all(n.op not in ('minimum','maximum') for n in dag.nodes))
        check('sample association retains actual selected output indices',tuple(b['actual_output_index'] for b in c['sample_bindings'])==tuple(graph.output_indices[k][0] for k in (2,0)))
        check('X gain selects physical source X coefficient',all(b['gain_coefficient']==f"A_{b['sample']}_0_2" for b in c['sample_bindings']))
        # Symbolic rational rotor expressions only: no numerical assignment.
        # A distinct complex-power formula is the independent recurrence oracle.
        def ancestors(index):
            seen=set();stack=[index]
            while stack:
                j=stack.pop()
                if j in seen:continue
                seen.add(j);stack.extend(dag.nodes[j].args)
            return seen
        def rational_expression(index):
            active=ancestors(index);values={}
            for j in sorted(active):
                n=dag.nodes[j];args=[values[k] for k in n.args]
                if n.op=='input':v=sp.Symbol(n.value,real=True)
                elif n.op=='constant':v=sp.Rational(n.value.numerator,n.value.denominator)
                elif n.op=='add':v=args[0]+args[1]
                elif n.op=='neg':v=-args[0]
                elif n.op=='mul':v=args[0]*args[1]
                elif n.op=='square':v=args[0]**2
                elif n.op=='reciprocal':v=1/args[0]
                else:raise AssertionError('Unit rotor unexpectedly depends on a nonrational optical node')
                values[j]=v
            return values[index]
        for j in range(3):
            index=out[f'cov:u:2:{j}'];active=ancestors(index)
            inputs={dag.nodes[i].value for i in active if dag.nodes[i].op=='input'}
            check(f'unit rotor {j} never divides or depends on wedge',inputs=={f'h{j+1}',f'p{j+1}'})
            h,p=sp.symbols(f'h{j+1} p{j+1}',real=True)
            numerator=sp.expand((1+sp.I*h)**4*(1+sp.I*p)**2)
            oracle=sp.re(numerator)/((1+h*h)**2*(1+p*p))
            check(f'unit rotor {j} agrees with independent complex-power formula',sp.cancel(rational_expression(index)-oracle)==0)
        y=target.compile_seven_degree_covariance_source(graph,axis=1,sample_indices=(1,),wedge_scales=(2,3,5))
        check('Y gain selects physical source Y coefficient',y['declaration']['sample_bindings'][0]['gain_coefficient']=='A_1_1_3')
        check('Y binds original actual output and ordered sample',y['declaration']['sample_bindings'][0]['actual_output_index']==graph.output_indices[1][1])
        # A symbolic sign and component check at initial phase, no ray values.
        y0=target.compile_seven_degree_covariance_source(graph,axis=1,sample_indices=(0,))
        x0=target.compile_seven_degree_covariance_source(graph,axis=0,sample_indices=(0,))
        for axis,item in ((0,x0),(1,y0)):
            olddag,oldout=dag,out;dag=item['dag'];out=dict(dag.outputs)
            p=sp.Symbol('p1',real=True);expected=(1-p*p)/(1+p*p) if axis==0 else 2*p/(1+p*p)
            check('initial unit phase axis '+str(axis),sp.cancel(rational_expression(out['cov:u:0:0'])-expected)==0)
            dag,out=olddag,oldout
        narrowed=deepcopy(graph)
        for j in (0,1,2,3,4,5):narrowed.rational_bounds[j]=(F(0),F(0))
        zero=target.compile_seven_degree_covariance_source(narrowed,sample_indices=(0,))
        check('zero wedge and exact speed collisions remain in the declared domain',zero['status']=='ready' and all(zero['declaration']['input_bounds'][j]==(0,0) for j in range(6)))
        extra=deepcopy(graph);extra.inequalities.append(Constraint('extra_source',Polynomial.variable(16),'ge'))
        extra_program=target.compile_seven_degree_covariance_source(extra,sample_indices=(0,))
        check('extra source constraint retained as explicit unresolved obligation',extra_program['status']=='ready' and extra_program['declaration']['source_restrictions_remain_obligations'])
        check('extra source constraint changes actual-source replay',not target.verify_seven_degree_covariance_source(extra,compiled,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5)))
        for label,mutate in (
            ('renamed physical coordinate',lambda g:g.variable_names.__setitem__(3,'foreign_a1')),
            ('swapped output axes',lambda g:g.output_indices[2].reverse()),
            ('removed canonical equality',lambda g:g.equalities.pop()),
            ('changed exact time grid',lambda g:setattr(g,'dt',F(1,21))),
            ('changed native glass prior',lambda g:g.rational_bounds.__setitem__(9,(F(13,10),F(9,5))))):
            changed=deepcopy(graph);mutate(changed)
            check(label+' rejects original source proof',not target.verify_seven_degree_covariance_source(changed,compiled,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5)))
            check(label+' refuses new canonical interpretation',target.compile_seven_degree_covariance_source(changed,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5))['status']=='unresolved')
        for field,value in (('all18_inputs_symbolic',1),('source_derivative_coordinate','p'),
                            ('original_domains_retained',False),('wedge_scales',(1,1,1)),
                            ('sample_outputs',()),('native_angular_membership_proved',True)):
            changed=deepcopy(compiled);changed['declaration'][field]=value
            changed['fingerprint']=target._digest(changed['declaration'])
            check('self-hashed semantic mutation rejected '+field,not target.verify_seven_degree_covariance_source(graph,changed,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5)))
        changed=deepcopy(compiled);nodes=list(changed['dag'].nodes)
        index=dict(changed['dag'].outputs)['cov:r:2:0'];nodes[index]=ar.Node('constant',(),F(0))
        changed['dag']=ar.ExpressionDAG(tuple(nodes),changed['dag'].input_names,changed['dag'].outputs)
        check('mutated actual response expression cannot replay',not target.verify_seven_degree_covariance_source(graph,changed,axis=0,sample_indices=(2,0),wedge_scales=(2,3,5)))
        capped=target.compile_seven_degree_covariance_source(graph,max_nodes=0)
        check('resource cap supplies no usable symbolic program',capped['status']=='unresolved' and capped['dag'] is None)
        check('actual source graph unchanged after audit',target._fingerprint(graph)==original_fp)
        check('source-only compilation makes no covariance or inverse claim',not c['covariance_positive_proved'] and not c['inverse_recovery_proved'] and not c['physical_existence_proved'])
    finally:
        for p in reversed(patches):p.stop()
    paths=('risley_lattice/seven_degree_covariance_source_2026_09_27.py',
        'paper/SEVEN_DEGREE_COVARIANCE_SOURCE_2026_09_27.md',
        'experiments/seven_degree_covariance_source_independent_audit_2026_09_27.py',
        'paper/SEVEN_DEGREE_COVARIANCE_SOURCE_INDEPENDENT_AUDIT_2026_09_27.md',
        'risley_lattice/seven_degree_coefficients_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        generic_derivative_values_evaluated=True,actual_optical_source_construction_only=True,
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_contractor_visits=0,
        actual_covariance_positivity_proved=False,seven_degree_inverse_proved=False,
        remaining_obligations=['whole-domain optical matrix margin and norm bound','validated optical evaluation',
            'complete convex-domain coverage','native/source restrictions and physical acceptance'])
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_covariance_source_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(path))))


if __name__=='__main__':main()
