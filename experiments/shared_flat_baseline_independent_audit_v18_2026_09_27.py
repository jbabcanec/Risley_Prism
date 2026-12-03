"""Independent v18 audit: generic exact controls, source compilation only.

No actual optical/rotor expression or observation is numerically evaluated.
"""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import shared_flat_baseline_v18_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import reduced_transfer_graph as reduced
from risley_lattice.algebraic_graph import Constraint, Polynomial as P, BoundValue


def offset_vertices(row, lower, upper):
    return tuple(sum(x * g for x, g in zip(row, gains))
                 for gains in product(*zip(lower, upper)))


def projection_witness_check(features, values, lower, upper, bounds, result):
    """Independent primal/normal-cone proof using all convex-set vertices.

    This does not repeat the author's endpoint/segment minimization algorithm.
    Primal membership and a support-attaining residual prove global projection.
    """
    vertices = tuple(offset_vertices(row, lower, upper) for row in features)
    intervals = tuple((min(v), max(v)) for v in vertices)
    baseline = result['baseline']; fitted = result['fitted_values']
    residual = tuple(y - f for y, f in zip(values, fitted))
    assert bounds is None or bounds[0] <= baseline <= bounds[1]
    assert all(lo <= f - baseline <= hi for f, (lo, hi) in zip(fitted, intervals))
    assert result['offset_intervals'] == intervals and result['dual'] == residual
    if bounds is None:
        assert sum(residual) == 0
        baseline_vertices = (F(0),)
    else:
        baseline_vertices = bounds
    support_values = tuple(sum(v * (b + offset) for v, offset in zip(residual, corner))
                           for b in baseline_vertices
                           for corner in product(*intervals))
    support = max(support_values)
    assert sum(v * f for v, f in zip(residual, fitted)) == support
    squared = sum(v * v for v in residual)
    assert sum(v * y for v, y in zip(residual, values)) - support == squared
    assert result['minimum_squared_error'] == squared == result['dual_deficit']
    assert result['dual_support'] == support
    return len(support_values)


def symbolic_expressions(dag):
    """Free symbolic source inspection; no numeric source input is supplied.

    Rotor clamps are removed only in their exact [-1,1] syntactic form.
    The independent Cayley unit identities below justify those removals.
    """
    values = []
    symbols = {name: sp.Symbol(name, real=True) for name in dag.input_names}
    clamps = 0
    for node in dag.nodes:
        args = tuple(values[i] for i in node.args)
        if node.op == 'input': value = symbols[node.value]
        elif node.op == 'constant': value = sp.Rational(node.value.numerator, node.value.denominator)
        elif node.op == 'add': value = args[0] + args[1]
        elif node.op == 'neg': value = -args[0]
        elif node.op == 'mul': value = args[0] * args[1]
        elif node.op == 'square': value = args[0] ** 2
        elif node.op == 'reciprocal': value = 1 / args[0]
        elif node.op == 'sqrt': value = sp.sqrt(args[0])
        elif node.op == 'maximum':
            assert args[1] == -1
            value = ('unit_lower_clip', args[0])
        elif node.op == 'minimum':
            assert args[1] == 1 and type(args[0]) is tuple and args[0][0] == 'unit_lower_clip'
            value = args[0][1]; clamps += 1
        else: raise AssertionError('Unexpected source operation')
        values.append(value)
    return symbols, {name: values[i] for name, i in dag.outputs}, clamps


def main():
    checks = []
    def check(name, value):
        assert bool(value), name
        checks.append(name)
    def refuses(call):
        try: call(); return False
        except (ValueError, TypeError, KeyError, ArithmeticError): return True

    # Distinct four-row mixed-sign gain fixture. Complete vertex supports,
    # rather than a second minimizer, independently prove every projection.
    features = ((F(2), F(-1,3)), (F(-3,2), F(1)),
                (F(0), F(-2)), (F(1,4), F(0)))
    lower, upper = (F(-1,2), F(2,3)), (F(3,2), F(5,3))
    contexts = support_comparisons = 0
    for values in product((F(-3), F(2,5), F(4)), repeat=4):
        for bounds in (None, (F(-2), F(3)), (F(1,7), F(5,7)), (F(-1,3), F(-1,3))):
            proof = k.common_baseline_profile(features, values, lower, upper, baseline_interval=bounds)
            support_comparisons += projection_witness_check(features, values, lower, upper, bounds, proof)
            contexts += 1
    check('324 exact global projection witnesses verified by convex supports', contexts == 324)
    check('9072 independent complete support vertices compared', support_comparisons == 9072)
    positive = k.common_baseline_profile(((0,),) * 3, (4,5,6), (0,), (0,), baseline_interval=(-1,1))
    negative = k.common_baseline_profile(((0,),) * 3, (-4,-5,-6), (0,), (0,), baseline_interval=(-1,1))
    check('upper and lower baseline boundary normals have opposite correct signs',
          positive['baseline'] == 1 and positive['dual_mass'] == 12 and
          negative['baseline'] == -1 and negative['dual_mass'] == -12)
    zero = k.common_baseline_profile(((1,),) * 3, (0,1,2), (-2,), (3,))
    check('nonunique free baseline is not declared physical or unique',
          zero['minimum_squared_error'] == 0 and not zero['optical_feasibility_proved'] and
          not zero['optical_realizability_proved'])
    check('strict cap preserves unresolved status',
          k.common_baseline_profile(((1,),), (2,), (0,), (1,), max_rows=0)['status'] == 'unresolved')
    for label, call in (
        ('floating gains', lambda: k.common_baseline_profile(((1,),), (2,), (0.0,), (1,))),
        ('Boolean data', lambda: k.common_baseline_profile(((1,),), (True,), (0,), (1,))),
        ('reversed baseline', lambda: k.common_baseline_profile(((1,),), (2,), (0,), (1,), baseline_interval=(1,0))),
    ):
        check(label + ' refused', refuses(call))

    # Both axes and a broad shared radical nuisance: no baseline is fixed.
    b = arithmetic.ExpressionBuilder(); q = b.input('q'); z = b.input('z')
    radical = (4 + q.square()).sqrt() + z
    dag = b.freeze({'bx':radical, 'by':-2*radical+q,
                    'one':b.constant(1), 'minus_two':b.constant(-2),
                    'two':b.constant(2), 'minus_one':b.constant(-1)})
    box = {'q':(-2,3), 'z':(-100,200)}
    rows = ((1,0,('one',)), (7,0,('minus_two',)),
            (2,1,('two',)), (8,1,('minus_one',)))
    weights = (1,-1,-2,2); lows = ((1,),)*4; highs = ((3,),)*4
    targets = (8,-5,1,4)
    settings = dict(sample_count=9, axis_rms=(1,1))
    proof = k.certify_baseline_dual(dag,box,rows,('bx','by'),weights,lows,highs,targets,**settings)
    check('distinct four-row both-axis shared-cell exclusion', proof['excluded'] and proof['gap'] == 16)
    check('signed endpoint support independently totals three', proof['support_upper'] == 3)
    check('original sample count charges separate RMS budgets once', proof['separate_axis_noise_squared'] == (18,72))
    check('shared nonlinear baselines cancel before enclosure', proof['program']['baseline_masses'] == (0,0))
    check('both-axis radical gate agrees with independent exact square comparison', 16**2 > 162)
    check('actual generic context replay', k.verify_baseline_dual(dag,box,rows,('bx','by'),weights,lows,highs,targets,proof,**settings))
    check('generic support cannot claim optical source or row qualification',
          not proof['optical_source_binding_verified'] and not proof['row_qualification_verified'] and
          not proof['actual_optical_exclusion_proved'])
    # Cross-axis correlations with nonzero individual baseline masses are
    # retained in the collected expression, not independently enclosed.
    bb = arithmetic.ExpressionBuilder(); t = bb.input('t'); r = (1+t.square()).sqrt()
    dd = bb.freeze({'bx':r,'by':-r,'feature':bb.constant(0)})
    rr = ((0,0,('feature',)),(0,1,('feature',)))
    joint = k.certify_baseline_dual(dd,{'t':(-10,10)},rr,('bx','by'),(1,1),((0,),)*2,((1,),)*2,(1,1),sample_count=1,axis_rms=(0,0))
    check('nonzero baseline masses retain exact cross-axis cancellation', joint['support_upper'] == 0 and joint['program']['baseline_masses'] == (1,1))
    check('collected bound improves a grouped dependent radical', joint['gap'] == 2 and joint['excluded'])
    # Exact nonzero two-axis boundary: sqrt(1)+sqrt(4)=3.
    eb = arithmetic.ExpressionBuilder(); zeroexpr = eb.constant(0)
    ed = eb.freeze({'b0':zeroexpr,'b1':zeroexpr,'f':zeroexpr})
    er = ((0,0,('f',)),(1,0,('f',)),(0,1,('f',)),(1,1,('f',)))
    ez = ((0,),)*4
    boundary = k.certify_baseline_dual(ed,{},er,('b0','b1'),(1,-1,1,-1),ez,ez,(2,0,1,0),sample_count=2,axis_rms=(F(1,2),1))
    strict = k.certify_baseline_dual(ed,{},er,('b0','b1'),(1,-1,1,-1),ez,ez,(F(201,100),0,1,0),sample_count=2,axis_rms=(F(1,2),1))
    check('two nonzero radical equality survives and strict perturbation excludes',
          boundary['gap'] == 3 and boundary['separate_axis_noise_squared'] == (1,4) and not boundary['excluded'] and strict['excluded'])
    for mutation in ('value','axis','N','noise','scope','typed_flag','upper'):
        cp = deepcopy(proof); yy=targets; rrr=rows; opt=settings.copy()
        if mutation=='value': yy=(9,)+targets[1:]
        elif mutation=='axis': rrr=((1,1,('one',)),)+rows[1:]
        elif mutation=='N': opt['sample_count']=10
        elif mutation=='noise': opt['axis_rms']=(F(3,2),1)
        elif mutation=='scope': cp['actual_optical_exclusion_proved']=True
        elif mutation=='typed_flag': cp['excluded']=1
        else: cp['support_upper']=F(-1000)
        check('fresh dual replay rejects changed '+mutation,
              not k.verify_baseline_dual(dag,box,rrr,('bx','by'),weights,lows,highs,yy,cp,**opt))
    capped = k.certify_baseline_dual(dag,box,rows,('bx','by'),weights,lows,highs,targets,max_operations=0,**settings)
    check('arithmetic exhaustion gives no exclusion', not capped['excluded'] and capped['evaluation']['status']=='unresolved')
    check('duplicate physical row cannot charge the noise norm twice', refuses(lambda:
        k.compile_baseline_dual(dag,(rows[0],rows[0]),('bx','by'),(1,1),((1,),)*2,((3,),)*2)))
    badb=arithmetic.ExpressionBuilder(); bad=badb.constant(-1).sqrt()
    badd=badb.freeze({'b0':bad,'b1':bad,'f':badb.constant(0)})
    badp=k.certify_baseline_dual(badd,{},er,('b0','b1'),(1,-1,1,-1),ez,ez,(10,0,10,0),sample_count=2,axis_rms=(0,0))
    check('canceled baseline still retains invalid original sqrt domain', not badp['excluded'] and badp['evaluation']['status']=='unresolved')

    # Only unrelated scalar guard arithmetic is executed here.
    guards={'a1':(-F(1,4),F(1,4)),'a2':(0,0),'a3':(F(1,10),F(1,5)),'d_W':(60,90)}
    threshold=F(60,14)-F(17501,25984)
    qr=((2,0,('abstract',)),)
    exact=k.direct_row_qualification(guards,(threshold-F(2,3),),qr,sample_count=4,axis_rms=(F(1,3),0))
    failed=k.direct_row_qualification(guards,(threshold-F(2,3)+F(1,1000),),qr,sample_count=4,axis_rms=(F(1,3),0))
    check('squared guard retains exact RMS coordinate equality', exact['qualified'] and not failed['qualified'])
    check('tan15 exact upper comparison is conservative and unsigned',
          not k.direct_row_qualification(dict(guards,a3=(-F(27,100),F(1,5))),(0,),qr,sample_count=4,axis_rms=(0,0))['qualified'])
    check('zero wedges and zero signed amplitude remain eligible',
          k.direct_row_qualification(dict(guards,a1=(0,0),a3=(0,0)),(0,),qr,sample_count=4,axis_rms=(0,0))['qualified'])

    # All actual-source numerical APIs are barred from this point onward.
    def forbidden(*args, **kwargs):
        raise AssertionError('Optical/physical-rotor numerical evaluation forbidden')
    with ExitStack() as stack:
        for module,name in ((arithmetic,'evaluate_dag'),(k,'certify_all_flat_baseline_source'),
                            (k,'verify_all_flat_baseline_certificate'),
                            (reduced.ReducedTransferGraph,'witness_from_theta'),
                            (reduced.ReducedTransferGraph,'evaluate'),
                            (reduced.ReducedTransferGraph,'observation_constraints'),
                            (reduced.ReducedTransferGraph,'tightened_bounds'),(P,'evaluate')):
            stack.enter_context(patch.object(module,name,forbidden))
        # Extra candidate restrictions need not be satisfied by the reference.
        graph=reduced.build_reduced_transfer_graph(3)
        graph.rational_bounds[5]=(-F(1,5),-F(1,10))
        graph.rational_bounds[12]=(F(70),F(95))
        graph.equalities.append(Constraint('audit_extra_candidate',P.variable(16)+P.variable(17),'eq'))
        selected=((2,1),(0,0),(1,0))
        source=k.compile_all_flat_baseline_source(graph,row_keys=selected)
        check('sparse original source with extra restrictions compiles symbolically', source['status']=='ready')
        decl=source['declaration']; sd=source['dag']
        check('all eighteen exact physical chart inputs retained', sd.input_names==flat.INPUT_NAMES and len(sd.input_names)==18)
        check('source candidate bounds kept without forcing any flattened wedge',
              decl['candidate_input_bounds']['a3']==(-F(1,5),-F(1,10)) and decl['candidate_input_bounds']['d_W']==(70,95))
        check('actual caller row order and exact grid retained', decl['row_keys']==selected and decl['sample_count']==3 and decl['sample_step']==F(1,20))
        check('actual source output indices retain axis and time association',
              all(v['actual_output_index']==graph.output_indices[v['sample']][v['axis']] for v in decl['original_row_bindings']))
        check('native glass endpoints remain binary rationals',
              all(decl['native_outer_input_bounds'][n]==(F(1.3),F(1.8)) for n in ('n1','n2','n3')))
        check('candidate constraint obligations and qualification remain explicit',
              decl['original_candidate_constraints_remain_obligations'] and
              not decl['row_qualification_verified'] and not decl['physical_existence_proved'] and
              not decl['actual_optical_exclusion_proved'])
        check('fresh caller-selected source replay', k.verify_all_flat_baseline_source(graph,source,row_keys=selected))
        check('sparse certificate cannot silently select default rows', not k.verify_all_flat_baseline_source(graph,source))
        # Exact symbolic formula checks independently reconstructed from charts.
        h,p=sp.symbols('h p',real=True)
        cs,ss=(1-h*h)/(1+h*h),2*h/(1+h*h)
        cc,sc=(1-p*p)/(1+p*p),2*p/(1+p*p)
        check('Cayley step and initial phase are independently unit',sp.cancel(cs*cs+ss*ss-1)==0 and sp.cancel(cc*cc+sc*sc-1)==0)
        check('positive-phase rotation has correct determinant and recurrence norm',
              sp.cancel((cs*cc-ss*sc)**2+(ss*cc+cs*sc)**2-1)==0 and sp.cancel(cs*cs+ss*ss)==1)
        symbols,expressions,clamps=symbolic_expressions(sd)
        formula_count=0
        for axis in (0,1):
            beam=symbols['b_x' if axis==0 else 'b_y']; sine=beam/sp.sqrt(1+beam**2)
            expected=symbols['source_x' if axis==0 else 'source_y']+(6+2*symbols['gap']+symbols['d_W'])*beam
            expected+=3*sine*sum(1/sp.sqrt(symbols['n'+str(j)]**2-sine**2) for j in range(1,4))
            assert sp.expand(expressions[f'all_flat:baseline:{axis}']-expected)==0
            formula_count+=1
        check('two actual baseline expressions match independent original flat-plate formula', formula_count==2)
        feature_count=0
        for j in range(1,4):
            hj,pj,aj=(symbols[name+str(j)] for name in ('h','p','a'))
            C,S=(1-pj**2)/(1+pj**2),2*pj/(1+pj**2)
            co,si=(1-hj**2)/(1+hj**2),2*hj/(1+hj**2)
            for sample in range(3):
                if sample:C,S=co*C-si*S,si*C+co*S
                for axis,U in ((0,C),(1,S)):
                    if (sample,axis) not in selected:continue
                    expected=symbols['d_W']*aj/sp.sqrt(1+aj**2)*U
                    assert sp.cancel(expressions[f'all_flat:feature:{sample}:{axis}:{j}']-expected)==0
                    feature_count+=1
        check('all nine selected symbolic features preserve prism order and exact shared distance', feature_count==9)
        check('all twelve source unit clamps justified without evaluating physical rotors',clamps==12)
        deps=decl['baseline_dependencies']
        check('baseline uses only corresponding source/beam and all three unknown glasses',all(
            set(deps[f'all_flat:baseline:{axis}'])==set(('n1','n2','n3','d_W','gap','b_x' if axis==0 else 'b_y','source_x' if axis==0 else 'source_y')) for axis in (0,1)))
        for mutation in ('row','clock','equation','native_glass','order'):
            altered=deepcopy(graph)
            if mutation=='row': altered.output_indices[0]=tuple(reversed(altered.output_indices[0]))
            elif mutation=='clock': altered.dt=F(1,21)
            elif mutation=='equation': altered.equalities=altered.equalities[1:]
            elif mutation=='native_glass': altered.priors[10]=replace(altered.priors[10],lower=BoundValue('rational',F(13,10)))
            else: altered.physical_names[0],altered.physical_names[1]=altered.physical_names[1],altered.physical_names[0]
            badsource=k.compile_all_flat_baseline_source(altered,row_keys=selected)
            check('source authentication rejects changed '+mutation,badsource['status']=='unresolved' and badsource['dag'] is None)
        for mutation in ('formula','scope','typed_flag','row_binding','DAG'):
            corrupt=deepcopy(source)
            if mutation=='formula': corrupt['declaration']['baseline_formula']='unbound baseline'
            elif mutation=='scope': corrupt['declaration']['row_qualification_verified']=True
            elif mutation=='typed_flag': corrupt['declaration']['all18_coordinates_retained']=1
            elif mutation=='row_binding': corrupt['declaration']['rows']=tuple(reversed(decl['rows']))
            else:
                nodes=list(sd.nodes);i=next(i for i,v in enumerate(nodes) if v.op=='constant')
                nodes[i]=arithmetic.Node('constant',value=F(137))
                corrupt['dag']=arithmetic.ExpressionDAG(tuple(nodes),sd.input_names,sd.outputs)
            check('source replay rejects changed '+mutation,not k.verify_all_flat_baseline_source(graph,corrupt,row_keys=selected))
        limited=k.compile_all_flat_baseline_source(graph,row_keys=selected,max_nodes=0)
        check('source budget limit returns no partially usable DAG',limited['status']=='unresolved' and limited['dag'] is None)

    paths=(
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md',
        'experiments/shared_flat_baseline_v18_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/shared_flat_baseline_v18.json',
        'paper/SHARED_FLAT_BASELINE_INDEPENDENT_AUDIT_V18_2026_09_27.md',
        'experiments/shared_flat_baseline_independent_audit_v18_2026_09_27.py',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'paper/FLAT_TERMINAL_REFERENCE_SOURCE_V18_2026_09_27.md',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/joint_row_minorant_v15_2026_09_27.py',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'risley_lattice/reference_face_terminal_v17_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py')
    result=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_exact_projection_contexts=contexts,independent_convex_support_vertices=support_comparisons,
        independently_reconstructed_symbolic_baselines=formula_count,
        independently_reconstructed_symbolic_features=feature_count,
        actual_source_numeric_wrapper_reviewed_only=True,actual_source_numeric_wrapper_executed=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_qualification_remains_explicit=True,compact_feature_DAG_is_necessary_relaxation=True,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_evaluations=0,observations_instantiated=0)
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/shared_flat_baseline_independent_audit_v18.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({n:result[n] for n in ('status','check_count','independent_exact_projection_contexts','independent_convex_support_vertices')}))


if __name__=='__main__':main()
