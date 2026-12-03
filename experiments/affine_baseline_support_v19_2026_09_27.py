"""Exact generic support controls; original200 compilation is symbolic only."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import affine_baseline_support_v19_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as a
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice import reduced_transfer_graph as reduced
from risley_lattice import shared_flat_baseline_v18_2026_09_27 as baseline
from risley_lattice.algebraic_graph import Polynomial, Constraint


def main():
    checks = []
    def check(name, condition):
        assert bool(condition), name
        assert name not in checks
        checks.append(name)
    def refuses(call):
        try:
            call()
            return False
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return True
    b = a.ExpressionBuilder()
    q = b.input('q')
    d, g, px, py = (b.input(n) for n in ('d', 'g', 'px', 'py'))
    zero = b.constant(0)
    dag = b.freeze({'tx':-q, 'ty':zero, 'cx':6*q, 'cy':zero, 'xi':q, 'zero':zero})
    box = {'q':(1,2), 'd':(2,3), 'g':(0,1), 'px':(-1,1), 'py':(-1,1)}
    rows = ((0,0,('xi',)),)
    args = (rows, ('tx','ty'), ('cx','cy'), (1,), ((1,),), ((2,),), (9,))
    opts = dict(affine_names=('d','g','px','py'), row_ids=('row-x',), sample_count=1, axis_rms=(0,0))
    cert = k.certify_affine_baseline_support(dag, box, *args, **opts)
    check('complete generic support improves natural eleven to seven', cert['support_upper']==7 and F(1)-(2+2*0)*1+2*3*2==11)
    check('generic observation nine excluded by strict whole-cell support', cert['excluded'] and cert['gap']==2)
    check('positive xi branch verified from actual whole-box interval', cert['verified_branch_choices']==((1,),))
    check('grouped and collected forms both preserve all sixteen corners', len(cert['variants'])==2 and all(v['status']=='ready' and len(v['corner_upper_bounds'])==16 for v in cert['variants']))
    check('collected form retains common q cancellation', cert['selected_variant']==k.collection.COLLECTED and cert['variants'][0]['support_upper']==16)
    check('original generic operation prefix preserved through all forms', all(v['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes for v in cert['variants']))
    check('generic certificate makes no optical or qualification claim', cert['actual_optical_exclusion_proved'] is False and cert['row_qualification_verified'] is False)
    check('fresh whole-cell generic replay succeeds', k.verify_affine_baseline_support(dag, box, *args, cert, **opts))
    probes = 0
    for qq, dd, gg, xx, yy in product((F(1),F(4,3),F(2)), (F(2),F(7,3),F(3)), (F(0),F(2,5),F(1)), (-F(1),F(0),F(1)), (-F(1),F(1))):
        baseline_value = xx+(6+2*gg+dd)*(-qq)+6*qq
        raw = baseline_value+max(dd*qq,2*dd*qq)
        assert raw==xx+(dd-2*gg)*qq and raw<=cert['support_upper']
        probes += 1
    check('162 independent exact full-product raw support comparisons', probes==162)
    noise = k.certify_affine_baseline_support(dag, box, *args, **dict(opts,axis_rms=(2,0)))
    check('strict RMS equality is retained', not noise['excluded'] and noise['gap']==2 and noise['separate_axis_noise_squared']==(4,0))
    two_args = (rows+((0,1,('zero',)),), ('tx','ty'), ('cx','cy'), (1,1), ((1,),)*2, ((2,),)*2, (9,3))
    two = k.certify_affine_baseline_support(dag, box, *two_args, **dict(opts,row_ids=('row-x','row-y'),axis_rms=(2,2)))
    check('two separate axis RMS balls are charged without pooling', two['support_upper']==8 and two['gap']==4 and two['separate_axis_noise_squared']==(4,4) and not two['excluded'])
    check('original sample count controls selected-row noise', not k.certify_affine_baseline_support(dag,box,*args,**dict(opts,sample_count=4,axis_rms=(1,0)))['excluded'])
    partial = k.certify_affine_baseline_support(dag,box,*args,**opts,max_corner_calls=15)
    check('incomplete sixteen-corner resource reservation gives no bound', not partial['excluded'] and 'support_upper' not in partial and partial['corner_calls']==0)
    first = k.certify_affine_baseline_support(dag,box,*args,**opts,max_corner_calls=16)
    check('only completed weaker form used when second variant capped', first['support_upper']==16 and not first['excluded'] and first['corner_calls']==16)
    fallback = k.certify_affine_baseline_support(dag,box,*args,**opts,max_terms=0)
    check('polynomial cap keeps full grouped support rather than partial sum', fallback['program']['collection']['collection_status']=='unresolved' and fallback['support_upper']==16 and not fallback['excluded'])
    for label,cap in (('node',dict(max_nodes=0)),('operation',dict(max_operations=0)),('rational',dict(max_rational_bits=1))):
        result=k.certify_affine_baseline_support(dag,box,*args,**opts,**cap)
        check(label+' cap leaves cell unresolved', not result['excluded'] and 'support_upper' not in result)
    for field,value in (('excluded',1),('support_upper',F(6)),('actual_optical_exclusion_proved',True)):
        corrupt=deepcopy(cert);corrupt[field]=value
        check('typed whole-certificate corruption '+field,not k.verify_affine_baseline_support(dag,box,*args,corrupt,**opts))
    corrupt=deepcopy(cert);corrupt['variants'][1]['corner_upper_bounds']=corrupt['variants'][1]['corner_upper_bounds'][:-1]
    check('omitted corner rejected by fresh replay',not k.verify_affine_baseline_support(dag,box,*args,corrupt,**opts))
    corrupt=deepcopy(cert);corrupt['verified_branch_choices']=((-1,),)
    check('foreign max branch rejected by fresh replay',not k.verify_affine_baseline_support(dag,box,*args,corrupt,**opts))
    check('changed actual row observation invalidates certificate',not k.verify_affine_baseline_support(dag,box,*args[:-1],(10,),cert,**opts))
    check('changed row IDs invalidate certificate',not k.verify_affine_baseline_support(dag,box,*args,cert,**dict(opts,row_ids=('other',))))
    check('changed full nonlinear box invalidates certificate',not k.verify_affine_baseline_support(dag,dict(box,q=(1,3)),*args,cert,**opts))
    check('Boolean row index rejected',refuses(lambda:k.certify_affine_baseline_support(dag,box,((False,0,('xi',)),),*args[1:],**opts)))
    check('floating dual coefficient rejected',refuses(lambda:k.certify_affine_baseline_support(dag,box,rows,args[1],args[2],(1.0,),*args[4:],**opts)))
    proposal={'row_ids':opts['row_ids'],'row_weights':(F(1),),'claimed_objective':F(1000000)}
    pc=k.certify_affine_baseline_proposal(dag,box,rows,args[1],args[2],args[4],args[5],args[6],proposal,**opts)
    check('proposal adapter consumes only exact shared ordered weights',pc==cert)
    check('proposal fresh replay succeeds',k.verify_affine_baseline_proposal(dag,box,rows,args[1],args[2],args[4],args[5],args[6],proposal,pc,**opts))
    check('foreign proposal row ordering refused',refuses(lambda:k.certify_affine_baseline_proposal(dag,box,rows,args[1],args[2],args[4],args[5],args[6],dict(proposal,row_ids=('wrong',)),**opts)))
    # Negative distance and hidden hardware dependence must not use affinity.
    check('nonpositive shared distance leaves generic cell unresolved',not k.certify_affine_baseline_support(dag,dict(box,d=(-1,2)),*args,**opts)['excluded'])
    dependent=b.freeze({'tx':-q,'ty':zero,'cx':6*q,'cy':zero,'xi':q+d})
    check('affine input hidden in xi rejected structurally',refuses(lambda:k.certify_affine_baseline_support(dependent,box,*args,**opts)))
    # A negative support coefficient must maximize at d_min, without sign fiction.
    negative=b.freeze({'tx':zero,'ty':zero,'cx':zero,'cy':zero,'xi':-b.constant(1)})
    negbox=dict(box,px=(0,0),py=(0,0))
    negargs=(rows,('tx','ty'),('cx','cy'),(1,),((1,),),((2,),),(0,))
    neg=k.certify_affine_baseline_support(negative,negbox,*negargs,**opts)
    check('negative support chooses minimum positive distance',neg['support_upper']==-2 and neg['excluded'])
    check('negative xi selects lower gain',neg['verified_branch_choices']==((-1,),))
    varying=b.freeze({'tx':zero,'ty':zero,'cx':zero,'cy':zero,'xi':q})
    mixed=k.certify_affine_baseline_support(varying,dict(negbox,q=(-1,1)),*negargs,**opts)
    check('unresolved feature sign keeps exact max branch',mixed['verified_branch_choices']==((0,),) and mixed['support_upper']==6 and not mixed['excluded'])
    zero_args=(rows,('tx','ty'),('cx','cy'),(0,),((1,),),((2,),),(100,))
    check('zero dual gives no false strict separation',not k.certify_affine_baseline_support(varying,box,*zero_args,**opts)['excluded'])
    sing=k.certify_affine_baseline_support(dag,dict(box,d=(2,2),g=(1,1),px=(0,0),py=(0,0)),*args,**opts)
    check('all sixteen duplicate singleton corners are retained',0<=sing['support_upper']<=2 and all(len(v['corner_upper_bounds'])==16 for v in sing['variants']))
    badbuilder=a.ExpressionBuilder();qq=badbuilder.input('q')
    for n in ('d','g','px','py'):badbuilder.input(n)
    reciprocal=qq.reciprocal();zz=badbuilder.constant(0)
    bad=badbuilder.freeze({'tx':zz,'ty':zz,'cx':reciprocal-reciprocal,'cy':zz,'xi':badbuilder.constant(1)})
    domain=k.certify_affine_baseline_support(bad,dict(box,q=(-1,1)),*zero_args,**opts)
    check('zero dual cannot erase canceled reciprocal original domain',not domain['excluded'] and domain['source_evaluation']['status']=='unresolved')
    # Exact scalar qualification controls are unrelated to any optical record.
    scalarbox={'a1':(-F(1,4),F(1,4)),'a2':(-F(1,4),F(1,4)),'a3':(-F(1,4),F(1,4)),'d_W':(50,200)}
    qr=((0,0,('unused',)),)
    guard=baseline.direct_row_qualification(scalarbox,(F(10757,3712),),qr,sample_count=200,axis_rms=(0,0))
    check('direct output qualification admits exact scalar boundary',guard['qualified'])
    check('same boundary with positive noise unresolved',not baseline.direct_row_qualification(scalarbox,(F(10757,3712),),qr,sample_count=200,axis_rms=(F(1,100000),0))['qualified'])
    check('source uses strengthened fixed direct-output v19 gains',k.DIRECT_LOWER==(F(59,200),F(6,25),F(8337,88000)))

    # No evaluator may be called from the original-source block, even by accident.
    def forbidden(*args,**kwargs):raise AssertionError('Actual optical or rotor numerical path is forbidden')
    with patch.object(a,'evaluate_dag',forbidden),patch.object(a,'verify_evaluation',forbidden),\
         patch.object(extension,'evaluate_dag',forbidden),patch.object(extension,'enclose_extension_coefficients',forbidden),\
         patch.object(reduced.ReducedTransferGraph,'witness_from_theta',forbidden),\
         patch.object(reduced.ReducedTransferGraph,'evaluate',forbidden),\
         patch.object(reduced.ReducedTransferGraph,'observation_constraints',forbidden),\
         patch.object(Polynomial,'evaluate',forbidden),patch.object(k,'certify_affine_baseline_source',forbidden),\
         patch.object(k,'certify_affine_baseline_support',forbidden):
        graph=reduced.build_reduced_transfer_graph(3);keys=((2,1),(0,0),(2,0))
        source=k.compile_affine_baseline_source(graph,row_keys=keys)
        check('actual source compiles without numerical entrypoints',source['status']=='ready')
        sd=source['declaration']
        check('all eighteen original physical inputs remain',source['dag'].input_names==flat.INPUT_NAMES and len(source['dag'].input_names)==18)
        check('full authenticated carrier prefix remains unchanged',source['dag'].nodes[:len(source['carrier']['dag'].nodes)]==source['carrier']['dag'].nodes)
        check('caller row order and exact original clock retained',sd['row_keys']==keys and sd['row_ids']==('2:1','0:0','2:0') and sd['sample_step']==F(1,20) and sd['sample_count']==3)
        names=sd['beam_outputs']+sd['plate_outputs']+tuple(n for _,_,ns in sd['rows'] for n in ns)
        deps=flat.input_ancestors(source['dag'],names)
        check('actual analytic coefficient outputs exclude all four affine inputs',all(not set(v)&set(k.AFFINE) for v in deps.values()))
        check('all native glass coefficients remain in plate outputs',all({'n1','n2','n3'}<=set(deps[n]) for n in sd['plate_outputs']))
        check('source formula and row binding do not assert data qualification',sd['source_formula_row_clock_binding_verified'] is True and source['row_qualification_verified'] is False)
        check('original source constraints and inherited guard limits explicit',sd['original_candidate_constraints_remain_obligations'] is True and sd['inherited_row_qualification_integrated'] is False and sd['arbitrary_mixed_pair_path_assumed'] is False)
        check('fresh symbolic source replay',k.verify_affine_baseline_source(graph,source,row_keys=keys))
        wrong=deepcopy(source);wrong['declaration']['row_ids']=tuple(reversed(sd['row_ids']))
        check('source ordered row ID corruption refused',not k.verify_affine_baseline_source(graph,wrong,row_keys=keys))
        wrong=deepcopy(source);wrong['declaration']['direct_small_output_lower']=(F(1),)*3
        check('source gain mutation refused',not k.verify_affine_baseline_source(graph,wrong,row_keys=keys))
        check('source row permutation cannot reuse prior certificate',not k.verify_affine_baseline_source(graph,source,row_keys=tuple(reversed(keys))))
        changed=deepcopy(graph);changed.dt=F(1,10)
        check('changed native source clock refused',k.compile_affine_baseline_source(changed,row_keys=keys)['status']=='unresolved')
        narrow=deepcopy(graph);narrow.rational_bounds[5]=(F(1,10),F(1,5));narrow.rational_bounds[12]=(F(70),F(90))
        narrow.inequalities.append(Constraint('v19_extra_positive_wedge',Polynomial.variable(5)-F(1,10),'ge'))
        tightened=k.compile_affine_baseline_source(narrow,row_keys=keys)
        check('narrowed nonzero candidate wedge remains while external reference may be zero',tightened['status']=='ready' and tightened['declaration']['candidate_input_bounds']['a3']==(F(1,10),F(1,5)))
        check('shared unknown distance interval remains narrowed rather than fixed',tightened['declaration']['candidate_input_bounds']['d_W']==(F(70),F(90)))
        check('source compile cap failure unresolved',k.compile_affine_baseline_source(graph,row_keys=keys,max_nodes=0)['status']=='unresolved')
        full=reduced.build_reduced_transfer_graph(200);fullsource=k.compile_affine_baseline_source(full)
        check('complete original200 source compiles symbolically',fullsource['status']=='ready')
        check('all400 original axis/sample rows retained without targets',len(fullsource['declaration']['rows'])==400 and len(fullsource['dag'].input_names)==18)
        check('complete source prefix includes every original and reference domain',fullsource['declaration']['original_prefix_nodes']==161154)

    paths=('risley_lattice/affine_baseline_support_v19_2026_09_27.py',
        'paper/AFFINE_BASELINE_SUPPORT_V19_2026_09_27.md','experiments/affine_baseline_support_v19_2026_09_27.py',
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py','risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py','risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/joint_row_minorant_v15_2026_09_27.py','risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py','paper/COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md',
        'paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_generic_product_comparisons=probes,generic_natural_upper='11',generic_verified_corner_upper='7',
        exact_affine_corners=16,source_full200_rows=400,source_physical_inputs=18,
        source_full200_nodes=len(fullsource['dag'].nodes),source_retained_prefix_nodes=161154,
        source_formula_row_clock_binding=True,all18_unknowns_retained=True,
        source_corner_compiler_implemented=True,fresh_whole_box_branch_verification=True,
        fixed_dual_and_gains_across_all_corners=True,separate_axis_original_RMS_preserved=True,
        source_direct_lower=['59/200','6/25','8337/88000'],source_upper=['11/2','11/2','6'],
        numerical_source_certificate_executed=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False,integrated_into_frozen_cover_driver=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/affine_baseline_support_v19.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({p:report[p] for p in ('status','check_count','independent_generic_product_comparisons','source_full200_nodes','source_full200_rows')}))


if __name__=='__main__':main()
