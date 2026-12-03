"""Independent abstract bridge audit; optical numerical adapters never run."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import ast
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import profile_accuracy_bridge_2026_09_27 as bridge
from risley_lattice import center_affine_binding_2026_09_27 as binding
from risley_lattice import center_extension_compiler_2026_09_27 as compiler
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import affine_fiber_profile_2026_09_27 as fiber
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork


def main():
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False
    Z=((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5)))
    zero=((F(0),F(0)),)*4
    row=((F(1),F(1)),)+zero[1:]
    def make(beta,matrix,targets,allowances=None,ids=None,box=Z):
        return fiber.interval_affine_problem(beta,matrix,targets,box,allowances,row_ids=ids)
    def solve(p,**kw):return fiber.profile_interval_fiber(p,max_total_pivots=1024,**kw)
    forbidden=AssertionError('Optical graph construction/evaluation/adapter/contraction forbidden')
    with ExitStack() as stack:
        for owner,names in ((binding,('extension_affine_problem','verify_extension_affine_problem','verify_extension_enclosure','certify_extension_profile','verify_extension_profile')),
                            (compiler,('compile_center_extension','enclose_extension_coefficients','verify_extension_enclosure','evaluate_dag')),
                            (ReducedTransferGraph,('__init__','evaluate','witness_from_theta','observation_constraints','output')),
                            (PolynomialContractorNetwork,('contract',))):
            for name in names:stack.enter_context(patch.object(owner,name,side_effect=forbidden))

        # Two shared-hardware rows with unequal deterministic allowances.
        p=make(((0,0),)*2,(row,row),(100,104),(1,0),('left','right'))
        certificate=solve(p)
        check('analytic shared minimax excess is 3/2',certificate['lower_bound']==certificate['upper_bound']==F(3,2))
        check('one native-box hardware witness balances both rows',certificate['upper_affine_witness'][0]==F(205,2))
        proof=bridge.certify_profile_accuracy(p,certificate,spatial_error=F(1,2),profile_threshold=1,requested_gap=0)
        check('center-to-cell transport is exactly [1,2]',(proof['cell_profile_lower'],proof['cell_profile_upper'])==(1,2))
        check('allowance plus threshold is reported once',proof['effective_row_tolerances']==(2,1))
        check('lower equality does not exclude',proof['verdict']=='unresolved')
        check('strict lower inequality excludes',bridge.certify_profile_accuracy(p,certificate,spatial_error=F(1,2),profile_threshold=F(999,1000))['verdict']=='excluded_at_declared_row_tolerances')
        check('upper equality supplies only formula fit',bridge.certify_profile_accuracy(p,certificate,spatial_error=F(1,2),profile_threshold=2)['verdict']=='uniform_formula_fit')
        check('source inclusion and physical existence remain explicit obligations',proof['coefficient_inclusion_must_be_proved_by_caller'] and proof['spatial_inclusion_must_be_proved_by_caller'] and not proof['physical_existence_proved'])
        check('full native four-coordinate box retained',proof['affine_bounds']==Z)
        check('exact zero optimization gap certified',proof['actual_verified_gap']==0 and proof['requested_gap_certified'])

        errors=(F(1,4),F(1,2))
        transported=bridge.transport_affine_rows(p,errors)
        tc=solve(transported['problem'])
        tp=bridge.certify_transported_profile(p,errors,tc,profile_threshold=F(9,8),requested_gap=F(3,4))
        check('independent analytic transported extrema are 9/8 and 15/8',(tc['lower_bound'],tc['upper_bound'])==(F(9,8),F(15,8)))
        check('robust common witness is d=821/8',tc['upper_affine_witness'][0]==F(821,8))
        check('rowwise transport strictly improves both scalar bounds',tc['lower_bound']>proof['cell_profile_lower'] and tc['upper_bound']<proof['cell_profile_upper'])
        check('only beta intervals expand',transported['problem']['beta']==((-F(1,4),F(1,4)),(-F(1,2),F(1,2))) and transported['problem']['matrix']==p['matrix'])
        check('allowances targets row IDs and native box survive transport',all(transported['problem'][key]==p[key] for key in ('allowances','targets','row_ids','affine_bounds')))
        check('transport charges zero second spatial or coefficient error',tp['accuracy']['spatial_error']==0 and tp['accuracy']['additional_coefficient_error_charged']==0)
        check('rowwise lower equality remains unresolved',tp['accuracy']['verdict']=='unresolved')
        # Independently inspect every uncertainty endpoint at the common witness.
        d=tc['upper_affine_witness'][0]
        worst=max(max(abs(d+b1-100)-1,abs(d+b2-104),0)
                  for b1,b2 in product((-errors[0],errors[0]),(-errors[1],errors[1])))
        check('one exact witness handles all row-error corners',worst==F(15,8))
        # Errors need not be constant in hardware: for each z choose its own beta.
        zdependent=[(dd,ss,F(ss,20),F(dd-125,150)) for dd in (50,125,200) for ss in (-5,0,5)]
        check('hardware-dependent errors lie in transported intercepts',all(abs(e1)<=errors[0] and abs(e2)<=errors[1] for _,_,e1,e2 in zdependent))
        check('transport replay binds supplied unequal errors',bridge.verify_transported_profile(p,errors,tc,tp,profile_threshold=F(9,8),requested_gap=F(3,4)))
        check('foreign row-error scope rejected',not bridge.verify_transported_profile(p,tuple(reversed(errors)),tc,tp,profile_threshold=F(9,8),requested_gap=F(3,4)))
        for name,bad in (('length',(0,)),('negative',(0,-1)),('nonfinite',(0,float('inf')))):
            check('invalid row errors rejected '+name,rejects(lambda:bridge.transport_affine_rows(p,bad)))

        # Independently maximize the midpoint coefficient error over every corner.
        intervals=((F(-1,5),F(2,5)),(F(1,7),F(2,7)),(F(-1,3),F(1,3)),(F(-2,9),F(1,9)))
        cp=make(((F(-2,3),F(7,5)),),(intervals,),(0,))
        ca=bridge.coefficient_accuracy(cp)
        bm=sum(cp['beta'][0])/2;am=tuple(sum(i)/2 for i in intervals)
        actual_radius=max(abs(bb-bm+sum((aa-mid)*zz for aa,mid,zz in zip(avec,am,z)))
            for bb in cp['beta'][0] for avec in product(*intervals) for z in product(*Z))
        check('weighted coefficient radius equals independent complete corner maximum',ca['coefficient_radius']==actual_radius)
        check('coefficient diameter is exactly twice radius',ca['coefficient_diameter']==2*actual_radius)
        check('native magnitudes use max absolute endpoints',ca['affine_magnitude_bounds']==(200,15,5,5))

        # Capped inner solve: a zero coefficient diameter is not a small LP gap.
        rows=tuple(tuple((F(i==j),F(i==j)) for j in range(4)) for i in range(4))+(((F(1),F(1)),)*4,)
        capped_problem=make(((0,0),)*5,rows,(0,0,0,0,5),box=((-2,2),)*4)
        capped=fiber.profile_interval_fiber(capped_problem,max_total_pivots=0)
        gap=bridge.certify_profile_accuracy(capped_problem,capped,requested_gap=F(1,100))
        check('capped exact-coefficient solve cannot infer requested accuracy',gap['coefficient_accuracy']['coefficient_diameter']==0 and not gap['requested_gap_certified'])
        check('capped proposal leaves a positive verified gap',gap['actual_verified_gap']>0 and gap['verdict']=='unresolved')

        # A generic exact algebraic DAG, never an optical expression program.
        b=arithmetic.ExpressionBuilder();x=b.input('x');one=b.constant(1);nil=b.constant(0)
        dag=b.freeze({'root':b.maximum(0,x).sqrt(),'third':F(1,3),'one':one,'zero':nil})
        names=(('root',('one','third','zero','zero')),('third',('one','zero','zero','zero')))
        inputs={'x':(0,F(1,16))};ev=arithmetic.evaluate_dag(dag,inputs,bits=64)
        bound=bridge.problem_from_evaluation(dag,inputs,ev,names,(125,127),Z,(F(1,4),0),row_ids=('generic0','generic1'),bits=64)
        bp=bound['problem'];bc=solve(bp)
        result=bridge.certify_profile_accuracy(bp,bc,profile_threshold=1)
        check('generic whole-box root interval exactly [0,1/4]',bp['beta'][0]==(0,F(1,4)))
        check('generic caller column ordering retained',bp['matrix'][0][0]==(1,1) and bp['matrix'][0][1][0]<=F(1,3)<=bp['matrix'][0][1][1])
        check('direct whole-box coefficients add no spatial charge',result['spatial_error']==0 and result['cell_profile_lower']==bc['lower_bound'])
        check('generic extraction claims no optical source or existence',not bound['optical_source_binding_verified'] and not bound['physical_existence_proved'])
        check('caller-owned generic mapping fresh replay',bridge.verify_problem_from_evaluation(dag,inputs,bound,names,(125,127),Z,(F(1,4),0),row_ids=('generic0','generic1'),bits=64))
        for label,changes in (
            ('input',dict(inputs={'x':0})),('mapping',dict(names=tuple(reversed(names)))),
            ('target',dict(targets=(126,127))),('allowances',dict(eta=(0,0))),
            ('row IDs',dict(ids=('generic1','generic0'))),('precision',dict(bits=128)),
            ('box',dict(box=((50,201),)+Z[1:]))):
            context=dict(inputs=inputs,names=names,targets=(125,127),eta=(F(1,4),0),ids=('generic0','generic1'),bits=64,box=Z);context.update(changes)
            check('generic replay rejects changed caller '+label,not bridge.verify_problem_from_evaluation(dag,context['inputs'],bound,context['names'],context['targets'],context['box'],context['eta'],row_ids=context['ids'],bits=context['bits']))
        failed=arithmetic.evaluate_dag(dag,inputs,max_nodes=0)
        check('unresolved generic arithmetic yields no affine rows',rejects(lambda:bridge.problem_from_evaluation(dag,inputs,failed,names,(125,127),Z)))
        corrupt=deepcopy(ev);corrupt['output_intervals']['root']=(9,9)
        check('forged generic coefficient rejected before LP',rejects(lambda:bridge.problem_from_evaluation(dag,inputs,corrupt,names,(125,127),Z)))

        # All quantities below are free row data, not assigned to optical outputs.
        cap_problem=make(((0,0),)*2,(zero,zero),(F(-7,2),F(5,4)),(F(1,4),F(3,4)),('amplitude0','amplitude1'))
        cap=binding.compatibility_amplitude_premise(cap_problem,data_radius=4,profile_threshold=F(1,4))
        check('absolute target plus allowance plus threshold exact',cap['sufficient_compatible_output_cap']==4 and cap['effective_row_tolerances']==(F(1,2),1))
        check('radius equality permits compatible boundary',cap['data_cap_verified'] and cap['data_radius']==4)
        check('triangle inequality sharp at signed residual endpoints',max(abs(y+s*(eta+F(1,4))) for y,eta in zip(cap_problem['targets'],cap_problem['allowances']) for s in (-1,1))==4)
        check('later larger threshold needs a new amplitude premise',rejects(lambda:binding.compatibility_amplitude_premise(cap_problem,data_radius=4,profile_threshold=F(1,2))))
        check('insufficient radius rejected',rejects(lambda:binding.compatibility_amplitude_premise(cap_problem,data_radius=F(399,100),profile_threshold=F(1,4))))
        check('universal mode asserts no verified data cap',not binding.compatibility_amplitude_premise(cap_problem,profile_threshold=F(1,4))['data_cap_verified'])
        check('measurement provenance is not inferred from row arithmetic',not cap['measurement_or_storage_error_bound_verified'] and cap['original_coordinate_frame_required'] and cap['coordinatewise_allowances_required'])
        check('cap does not certify existence',not cap['physical_existence_proved'])
        threshold=F(165063,3125)
        edge=make(((0,0),),(zero,),(threshold-F(1,10000),))
        check('exact refined threshold constant preserved',binding.SECOND_THRESHOLD==threshold)
        check('strictly subcritical radius accepted',binding.compatibility_amplitude_premise(edge,data_radius=threshold-F(1,10000))['data_cap_verified'])
        check('critical radius equality rejected',rejects(lambda:binding.compatibility_amplitude_premise(edge,data_radius=threshold)))
        for name,options in (('negative radius',dict(data_radius=-1)),('negative threshold',dict(profile_threshold=-1)),('NaN radius',dict(data_radius=float('nan'))),('boolean threshold',dict(profile_threshold=True))):
            check('invalid amplitude premise rejected '+name,rejects(lambda:binding.compatibility_amplitude_premise(cap_problem,**options)))
        origin=make(((0,0),),(zero,),(0,))
        check('zero cap boundary retained',binding.compatibility_amplitude_premise(origin,data_radius=0)['data_cap_verified'])

        # Derivative certificates cannot swap problem, noise, threshold or scope.
        for label,field,value in (('lower','cell_profile_lower',999),('existence','physical_existence_proved',True),('tolerance','effective_row_tolerances',(1,1)),('witness','upper_affine_witness',(0,0,0,0)),('noise-double-charge','additional_coefficient_error_charged',1)):
            changed=deepcopy(proof);changed[field]=value
            check('derived proof corruption rejected '+label,not bridge.verify_profile_accuracy(p,certificate,changed,spatial_error=F(1,2),profile_threshold=1,requested_gap=0))
        check('actual threshold is replay-bound',not bridge.verify_profile_accuracy(p,certificate,proof,spatial_error=F(1,2),profile_threshold=0,requested_gap=0))
        check('actual spatial budget is replay-bound',not bridge.verify_profile_accuracy(p,certificate,proof,spatial_error=0,profile_threshold=1,requested_gap=0))
        changed=deepcopy(certificate);changed['lower_bound']=999
        check('invalid inner LP proof rejected',rejects(lambda:bridge.certify_profile_accuracy(p,changed)))

    # Source-only adapter checks: do not replace optical replay with a fake success.
    source=(ROOT/'risley_lattice/center_affine_binding_2026_09_27.py').read_text(encoding='utf-8')
    tree=ast.parse(source);functions={f.name:f for f in tree.body if isinstance(f,ast.FunctionDef)}
    body=functions['extension_affine_problem'].body
    first=body[1]
    check('source adapter first verifies actual enclosure',isinstance(first,ast.If) and isinstance(first.test,ast.UnaryOp) and isinstance(first.test.operand,ast.Call) and first.test.operand.func.id=='verify_extension_enclosure')
    call=first.test.operand
    check('source replay uses caller graph inputs and enclosure',tuple(n.id for n in call.args)==('graph','inputs','enclosure'))
    check('source replay binds caller rows radius and precision',dict((kw.arg,kw.value.id) for kw in call.keywords)==dict(row_keys='row_keys',data_radius='data_radius',bits='bits'))
    assignments={s.targets[0].id:s.value for s in body if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name)}
    pc=assignments['problem'];ac=assignments['premise']
    check('source LP takes replayed rows and affine box',ast.unparse(pc)=='interval_affine_problem(coefficients[\'beta\'], coefficients[\'matrix\'], targets, coefficients[\'affine_bounds\'], allowances, row_ids=coefficients[\'row_ids\'])')
    check('source amplitude gate consumes actual normalized problem',ast.unparse(ac)=='compatibility_amplitude_premise(problem, data_radius=data_radius, profile_threshold=profile_threshold)')
    verifier=ast.unparse(functions['verify_extension_affine_problem'])
    check('source verifier replays caller threshold and entire returned proof',"proof == extension_affine_problem(graph, inputs, proof['enclosure'], targets, allowances, row_keys=row_keys, data_radius=data_radius, bits=bits, profile_threshold=profile_threshold)" in verifier)
    joint=functions['certify_extension_profile']
    assignments={s.targets[0].id:s.value for s in joint.body if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name)}
    check('combined gate replays actual binding with caller threshold',ast.unparse(assignments['binding'])=='extension_affine_problem(graph, inputs, enclosure, targets, allowances, row_keys=row_keys, data_radius=data_radius, bits=bits, profile_threshold=profile_threshold)')
    check('combined LP replay uses the same threshold and no second spatial charge',ast.unparse(assignments['accuracy'])=="certify_profile_accuracy(binding['problem'], lp_certificate, spatial_error=0, profile_threshold=profile_threshold, requested_gap=requested_gap)")
    joint_result=joint.body[-1].value
    fields={kw.arg:kw.value for kw in joint_result.keywords}
    check('combined gate never claims physical or native-angle existence',all(isinstance(fields[k],ast.Constant) and fields[k].value is False for k in ('physical_existence_proved','native_angular_membership_proved','physical_upper_fit_proved')))
    check('combined exclusion is derived only from strict checked LP verdict',ast.unparse(fields['source_compatible_exclusion_proved'])=="accuracy['verdict'] == 'excluded_at_declared_row_tolerances'")
    joint_verifier=ast.unparse(functions['verify_extension_profile'])
    check('combined verifier replays caller LP certificate and all context',"proof == certify_extension_profile(graph, inputs, proof['binding']['enclosure'], targets, lp_certificate, allowances, row_keys=row_keys, data_radius=data_radius, bits=bits, profile_threshold=profile_threshold, requested_gap=requested_gap)" in joint_verifier)

    sources=('risley_lattice/profile_accuracy_bridge_2026_09_27.py','risley_lattice/center_affine_binding_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/affine_fiber_profile_2026_09_27.py','paper/CENTER_PROFILE_ACCURACY_BRIDGE_2026_09_27.md',
        'paper/CENTER_EXTENSION_COMPILER_2026_09_27.md','paper/CENTER_AFFINE_BINDING_2026_09_27.md',
        'paper/CENTER_PROFILE_BINDING_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/center_profile_binding_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        analytic_profile=dict(center='3/2',scalar_bounds=['1','2'],rowwise_bounds=['9/8','15/8'],robust_shared_d='821/8'),
        primitive_and_LP_backend_reaudit=False,numerical_adapter_executed=False,adapter_review='source only; generic cap helper executed',
        optical_records_instantiated=0,optical_graphs_constructed=0,optical_states_evaluated=0,optical_forward_calls=0,
        optical_DAGs_evaluated=0,optical_contractor_visits=0,physical_existence_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources if (ROOT/p).exists()})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/center_profile_binding_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent profile/binding checks; optical adapter source inspection only')


if __name__=='__main__':main()
