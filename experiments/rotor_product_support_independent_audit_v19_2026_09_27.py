"""Independent exact product geometry and symbolic source audit, v19.

Only unrelated generic formulas are numerically enclosed. No optical or
physical-rotor expression, observation or state is evaluated.
"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import rotor_product_support_v19_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice import reduced_transfer_graph as reduced
from risley_lattice.algebraic_graph import Polynomial as P,Constraint,BoundValue


def independent_vertices(distance,amplitudes):
    """Enumerate all full-rank active sets of the eight halfspaces in R^4."""
    rows=[(-1,0,0,0),(1,0,0,0)];rhs=[-distance[0],distance[1]]
    for j,(lo,hi) in enumerate(amplitudes,1):
        lower=[F(0)]*4;lower[0]=lo;lower[j]=-1
        upper=[F(0)]*4;upper[0]=-hi;upper[j]=1
        rows.extend((tuple(lower),tuple(upper)));rhs.extend((F(0),F(0)))
    vertices=set();solved=0
    for active in combinations(range(8),4):
        A=sp.Matrix([rows[i] for i in active]);b=sp.Matrix([rhs[i] for i in active])
        if A.det()==0:continue
        point=tuple(F(v) for v in A.inv()*b);solved+=1
        if all(sum(a*x for a,x in zip(row,point))<=bound for row,bound in zip(rows,rhs)):
            vertices.add(point)
    return vertices,solved


def symbolic_node(dag,index,cache,symbols):
    """Free algebra for selected rotor/constant ancestors, never ray nodes."""
    if index in cache:return cache[index]
    node=dag.nodes[index]
    if node.op=='input':
        if node.value not in k.ROTORS:raise AssertionError('Unexpected physical nuisance ancestor')
        value=symbols[node.value]
    elif node.op=='constant':value=sp.Rational(node.value.numerator,node.value.denominator)
    elif node.op=='minimum':
        assert dag.nodes[node.args[1]].op=='constant' and dag.nodes[node.args[1]].value==1
        lower=dag.nodes[node.args[0]]
        assert lower.op=='maximum' and dag.nodes[lower.args[1]].op=='constant' and dag.nodes[lower.args[1]].value==-1
        value=symbolic_node(dag,lower.args[0],cache,symbols)
    else:
        args=tuple(symbolic_node(dag,j,cache,symbols) for j in node.args)
        if node.op=='add':value=sp.cancel(args[0]+args[1])
        elif node.op=='neg':value=-args[0]
        elif node.op=='mul':value=sp.cancel(args[0]*args[1])
        elif node.op=='square':value=sp.cancel(args[0]**2)
        elif node.op=='reciprocal':value=1/args[0]
        elif node.op=='sqrt':value=sp.sqrt(args[0])
        elif node.op=='maximum':value=sp.Max(sp.cancel(args[0]),sp.cancel(args[1]))
        else:raise AssertionError('Unexpected selected operation '+node.op)
    cache[index]=value;return value


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    distance=(F(2),F(5));amplitudes=((F(1),F(2)),(F(2),F(3)),(F(0),F(1)))
    actual=k.product_vertices(distance,amplitudes)
    vertices,active_count=independent_vertices(distance,amplitudes)
    check('independent active-halfspace enumeration matches all16 product vertices',vertices==set(actual) and len(vertices)==16)
    degenerate=((F(0),F(0)),(F(2,3),F(2,3)),(F(1),F(3)))
    dv,da=independent_vertices((F(4),F(4)),degenerate)
    check('singleton distance and two fixed amplitudes retain exact hull',dv==set(k.product_vertices((4,4),degenerate)) and len(dv)==2)
    support_cases=0
    for coefficients in product((F(-5),F(-1),F(0),F(2),F(7)),repeat=3):
        affine=max(sum(c*v for c,v in zip(coefficients,point[1:])) for point in vertices)
        response=sum(c*amps[1 if c>=0 else 0] for c,amps in zip(coefficients,amplitudes))
        direct=max(distance[0]*response,distance[1]*response)
        assert affine==direct;support_cases+=1
    check('125 independent sign-selected exact support formulas',support_cases==125)
    check('strict common distance can defeat independent product intervals',
          max(-7*v[1]+3*v[2]+2*v[3] for v in vertices)==20 and -7*2+3*15+2*5==41)
    check('negative total coefficient chooses lower distance endpoint',
          max(-2*v[1]-v[2] for v in vertices)==-8)
    check('zero amplitudes preserve a sixteen-entry degenerate representation',
          len(k.product_vertices((2,5),((0,0),)*3))==16 and {v[1:] for v in k.product_vertices((2,5),((0,0),)*3)}=={(0,0,0)})
    check('nonpositive distance refused',refuses(lambda:k.product_vertices((-1,2),amplitudes)))
    check('unsigned amplitude premise enforced',refuses(lambda:k.product_vertices(distance,((-1,0),)*3)))

    # Distinct generic constant-coefficient example with both nonzero noise
    # supports, asymmetric amplitude ranges, and exact complete-hull optimum.
    b=arithmetic.ExpressionBuilder();unused=b.input('unused');domain=(1+unused.square()).sqrt()
    dag=b.freeze({'c0':b.constant(-7),'c1':b.constant(3),'c2':b.constant(2),'domain':domain})
    context=dict(coefficient_outputs=('c0','c1','c2'),distance_interval=distance,
        amplitude_intervals=amplitudes,rhs=26,noise_squared=(4,9))
    proof=k.certify_product_corners(dag,{'unused':(-2,3)},**context)
    check('exact product hull excludes with two separately charged noise supports',proof['excluded'] and proof['support_upper']==20 and proof['gap']==6)
    boundary=k.certify_product_corners(dag,{'unused':(-2,3)},**dict(context,rhs=25))
    check('sqrt4 plus sqrt9 equality is retained',not boundary['excluded'] and boundary['gap']==5)
    check('all16 generic corner values match independent vertices',
          tuple(proof['corner_upper_bounds'])==tuple(-7*v[1]+3*v[2]+2*v[3] for v in actual))
    check('generic support remains source-unverified',not proof['source_binding_verified'] and not proof['actual_optical_exclusion_proved'])
    check('actual generic context replay',k.verify_product_corners(dag,{'unused':(-2,3)},proof,**context))
    for mutation in ('corner','sector_product','noise','input','scope','typed'):
        bad=deepcopy(proof);cc=dict(context);box={'unused':(-2,3)}
        if mutation=='corner':bad['program']['corner_bindings']=bad['program']['corner_bindings'][:-1]
        elif mutation=='sector_product':cc['amplitude_intervals']=((0,2),)+amplitudes[1:]
        elif mutation=='noise':cc['noise_squared']=(4,16)
        elif mutation=='input':box={'unused':(-3,3)}
        elif mutation=='scope':bad['actual_optical_exclusion_proved']=True
        else:bad['excluded']=1
        check('fresh generic replay rejects changed '+mutation,not k.verify_product_corners(dag,box,bad,**cc))
    for cap in ('max_nodes','max_operations','max_rational_bits'):
        limited=k.certify_product_corners(dag,{'unused':(-2,3)},**context,**{cap:1 if cap=='max_rational_bits' else 0})
        check(cap+' yields no false exclusion',not limited['excluded'] and limited['status']=='unresolved')
    broken=arithmetic.ExpressionBuilder();q=broken.input('q');bad=q.reciprocal()
    bad_dag=broken.freeze({'c0':0*bad,'c1':broken.constant(3),'c2':broken.constant(2)})
    hidden=k.certify_product_corners(bad_dag,{'q':(-1,1)},**context)
    check('canceled original reciprocal domain still prevents a certificate',not hidden['excluded'] and hidden['evaluation']['status']=='unresolved')
    # Exact free-box coverage, including all sign boundaries, not a rotor run.
    signbox={f'a{j}':(-F(1),F(1)) for j in range(1,4)}
    signcells=tuple(k._sector_box(signbox,signs)[1] for signs in product((-1,1),repeat=3))
    covered=0
    for point in product((F(-1),F(0),F(1)),repeat=3):
        hits=sum(all(cell[f'a{j}'][0]<=v<=cell[f'a{j}'][1] for j,v in enumerate(point,1)) for cell in signcells)
        assert hits==2**point.count(F(0));covered+=1
    check('27 free sign-box probes have exactly the closed-sector boundary multiplicity',covered==27)

    def forbidden(*args,**kwargs):raise AssertionError('Actual optical/rotor evaluation forbidden')
    with ExitStack() as stack:
        for module,name in ((arithmetic,'evaluate_dag'),(arithmetic,'verify_evaluation'),
            (extension,'evaluate_dag'),(extension,'verify_evaluation'),(extension,'enclose_extension_coefficients'),
            (reduced.ReducedTransferGraph,'evaluate'),(reduced.ReducedTransferGraph,'witness_from_theta'),
            (reduced.ReducedTransferGraph,'observation_constraints'),(reduced.ReducedTransferGraph,'tightened_bounds'),
            (P,'evaluate'),(k,'_enclose'),(k,'certify_rotor_product_source'),(k,'verify_rotor_product_certificate')):
            stack.enter_context(patch.object(module,name,forbidden))
        graph=reduced.build_reduced_transfer_graph(3)
        graph.rational_bounds[3]=(-F(1,5),-F(1,10));graph.rational_bounds[4]=(F(0),F(0))
        graph.rational_bounds[5]=(-F(1,4),F(1,8));graph.rational_bounds[12]=(F(70),F(110))
        graph.equalities.append(Constraint('independent_candidate_extra',P.variable(16)-P.variable(17),'eq'))
        keys=((2,1),(0,0),(1,1),(2,0));weights=(2,-3,-2,3);sector=(-1,1,-1)
        source=k.compile_rotor_product_source(graph,weights,sector,row_keys=keys)
        check('sparse both-axis actual source compiles only symbolically',source['status']=='ready')
        decl=source['declaration'];sd=source['dag']
        check('actual independent axis masses vanish',decl['axis_masses']==(0,0))
        check('all18 candidate charts and complete original domain prefix retained',
              sd.input_names==flat.INPUT_NAMES and sd.nodes[:len(source['carrier']['dag'].nodes)]==source['carrier']['dag'].nodes)
        check('selected dependencies are six rotors, not a full model dimension claim',
              all(set(v)<=set(k.ROTORS) for v in decl['corner_dependencies'].values()) and
              set().union(*(set(decl['corner_dependencies'][name]) for name in k.COEFFICIENTS))==set(k.ROTORS))
        check('known-zero amplitude removes only its selected corner dependencies',
              all('h2' not in decl['corner_dependencies'][name] and 'p2' not in decl['corner_dependencies'][name] for name in k.CORNER_OUTPUTS))
        check('closed source sectors orient original signed tangent bounds',
              decl['magnitude_tangent_intervals']==((F(1,10),F(1,5)),(F(0),F(0)),(F(0),F(1,4))))
        check('physical order clock and row selection retained',decl['row_keys']==keys and decl['sample_step']==F(1,20) and decl['sample_count']==3)
        check('source extras and qualification remain explicit obligations',decl['original_candidate_constraints_remain_obligations'] and
              not decl['direct_fifteen_degree_output_qualification_verified'] and not decl['original_whole_candidate_box_excluded'])
        check('source caller replay succeeds',k.verify_rotor_product_source(graph,source,weights,sector,row_keys=keys))
        check('source cannot silently self-select sparse rows',not k.verify_rotor_product_source(graph,source,weights,sector))
        symbols={name:sp.Symbol(name,real=True) for name in k.ROTORS};cache={};outputs=dict(sd.outputs)
        endpoint_probes=0
        for tangent,nodes in zip(decl['magnitude_tangent_intervals'],decl['amplitude_endpoint_nodes']):
            for t,index in zip(tangent,nodes):
                expression=symbolic_node(sd,index,cache,symbols)
                assert sp.simplify(expression**2-sp.Rational(t.numerator**2,t.denominator**2+t.numerator**2))==0
                assert expression.is_nonnegative is True
                endpoint_probes+=1
        check('all six exact radical endpoints use the nonnegative increasing sine branch',endpoint_probes==6)
        # Separate complex Cayley derivation of every selected rotor phase.
        coefficient_probes=0
        def summands(index):
            node=sd.nodes[index]
            if node.op=='add':return summands(node.args[0])+summands(node.args[1])
            if node.op=='constant' and node.value==0:return []
            assert node.op=='maximum'
            return [index]
        for j in range(3):
            h=symbols['h'+str(j+1)];p=symbols['p'+str(j+1)]
            initial=(1+sp.I*p)**2/(1+p*p);step=(1+sp.I*h)**2/(1+h*h)
            assert sp.cancel(sp.expand_complex(initial*sp.conjugate(initial))-1)==0
            assert sp.cancel(sp.expand_complex(step*sp.conjugate(step))-1)==0
            expected=[]
            for (sample,axis),weight in zip(keys,weights):
                rotation=sp.expand_complex(initial*step**sample)
                u=sp.re(rotation) if axis==0 else sp.im(rotation)
                value=sp.cancel(sector[j]*weight*u)
                expected.append((sp.cancel(sp.Rational(k.DIRECT_LOWER[j])*value),sp.cancel(sp.Rational(k.UPPER[j])*value)))
            remaining=list(expected)
            for index in summands(outputs[k.COEFFICIENTS[j]]):
                values=tuple(symbolic_node(sd,i,cache,symbols) for i in sd.nodes[index].args)
                match=next(i for i,pair in enumerate(remaining) if all(sp.cancel(a-b)==0 for a,b in zip(values,pair)))
                remaining.pop(match)
            assert not remaining
            coefficient_probes+=1
        check('three source coefficients match independent complex unit-rotor algebra',coefficient_probes==3)
        for label,dual,signs in (
            ('grand total zero but axis masses nonzero',(1,-1,0,0),sector),
            ('Boolean sign alias',weights,(-1,True,-1))):
            refused=k.compile_rotor_product_source(graph,dual,signs,row_keys=keys)
            check(label+' rejected',refused['status']=='unresolved' and refused['dag'] is None)
        empty=k.compile_rotor_product_source(graph,weights,(1,1,1),row_keys=keys)
        check('empty positive first-wedge intersection returns no usable DAG',empty['status']=='unresolved' and empty['dag'] is None)
        opposite_zero=k.compile_rotor_product_source(graph,weights,(-1,-1,-1),row_keys=keys)
        check('zero second wedge belongs to both closed sectors',opposite_zero['status']=='ready' and opposite_zero['declaration']['covered_sector_box']['a2']==(0,0))
        for changed in ('sector','dual','input'):
            signs=sector;ww=weights;inputs=None
            if changed=='sector':signs=(-1,1,1)
            elif changed=='dual':ww=tuple(-v for v in weights)
            else:inputs=dict(decl['physical_inputs'],d_W=(F(75),F(100)))
            check('source replay binds caller '+changed,not k.verify_rotor_product_source(graph,source,ww,signs,inputs=inputs,row_keys=keys))
        for changed in ('clock','equation','output','glass'):
            foreign=deepcopy(graph)
            if changed=='clock':foreign.dt=F(1,19)
            elif changed=='equation':foreign.equalities=foreign.equalities[1:]
            elif changed=='output':foreign.output_indices[2]=tuple(reversed(foreign.output_indices[2]))
            else:foreign.priors[11]=replace(foreign.priors[11],lower=BoundValue('rational',F(13,10)))
            result=k.compile_rotor_product_source(foreign,weights,sector,row_keys=keys)
            check('source authentication binds '+changed,result['status']=='unresolved' and result['dag'] is None)
        for changed in ('corner','endpoint','typed','scope','DAG'):
            bad=deepcopy(source)
            if changed=='corner':bad['corner_bindings']=bad['corner_bindings'][:-1]
            elif changed=='endpoint':bad['declaration']['amplitude_endpoint_nodes']=tuple(reversed(bad['declaration']['amplitude_endpoint_nodes']))
            elif changed=='typed':bad['declaration']['all18_candidate_inputs_retained']=1
            elif changed=='scope':bad['declaration']['original_whole_candidate_box_excluded']=True
            else:
                nodes=list(sd.nodes);index=decl['amplitude_endpoint_nodes'][0][0]
                nodes[index]=arithmetic.Node('constant',value=F(0))
                bad['dag']=arithmetic.ExpressionDAG(tuple(nodes),sd.input_names,sd.outputs)
            check('source replay rejects forged '+changed,not k.verify_rotor_product_source(graph,bad,weights,sector,row_keys=keys))
        limited=k.compile_rotor_product_source(graph,weights,sector,row_keys=keys,max_nodes=0)
        check('source cap retains unresolved without a partial program',limited['status']=='unresolved' and limited['dag'] is None)

    paths=(
        'risley_lattice/rotor_product_support_v19_2026_09_27.py','paper/ROTOR_PRODUCT_SUPPORT_V19_2026_09_27.md',
        'experiments/rotor_product_support_v19_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/rotor_product_support_v19.json',
        'paper/ROTOR_PRODUCT_SUPPORT_INDEPENDENT_AUDIT_V19_2026_09_27.md',
        'experiments/rotor_product_support_independent_audit_v19_2026_09_27.py',
        'paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
        independent_active_sets_solved=active_count+da,independent_linear_support_cases=support_cases,
        generic_closed_sign_coverage_probes=covered,independent_symbolic_endpoint_checks=endpoint_probes,
        independent_symbolic_rotor_coefficient_checks=coefficient_probes,
        exact_common_product_hull_verified=True,source_binds_all18_candidates=True,
        selected_six_rotor_dependencies_verified=True,full_model_six_dimensional_reduction_proved=False,
        actual_source_numeric_API_reviewed_only=True,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_evaluations=0,observations_instantiated=0)
    path=ROOT/'experiments/results/universal_attack_2026_09_27/rotor_product_support_independent_audit_v19.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({n:report[n] for n in ('status','check_count','independent_active_sets_solved','independent_linear_support_cases')}))


if __name__=='__main__':main()
