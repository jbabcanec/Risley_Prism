"""Generic finite-scenario dual selection and independent whole-cell replay.

No actual optical source, record, rotor, point or numerical expression is used.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import shared_scenario_dual_v19_2026_09_27 as k
from risley_lattice import shared_flat_baseline_v18_2026_09_27 as old
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import affine_baseline_support_v19_2026_09_27 as gate


def make_problem():
    scenarios=[]
    centers=((2,0,-2,0),(0,2,0,-2))
    for index,center in enumerate(centers):
        for bits in product((0,1),repeat=4):
            distance=F(1+bits[0])
            baseline=distance+2*bits[1]+F(bits[2],2)-F(1,4)
            intervals=tuple((distance*(F(v)-F(1,4))+baseline,
                             distance*(F(v)+F(1,4))+baseline) for v in center)
            scenarios.append((f'nuisance{index}:corner'+''.join(map(str,bits)),intervals))
    p=k.scenario_problem(tuple(f'r{i}' for i in range(4)),tuple((i,0) for i in range(4)),
        (0,)*4,scenarios,sample_count=4,axis_rms=(F(1,2),0))
    return p,centers


def whole_generic_gate(proposal,*,nonlinear=False,max_corner_calls=32):
    b=arithmetic.ExpressionBuilder();q=b.input('q')
    for name in ('d','g','px','py'):b.input(name)
    pair=(q*(q+1),q*(q-1)) if nonlinear else (1+q,1-q)
    outputs={'bx':b.constant(0),'by':b.constant(0),'cx':b.constant(0),'cy':b.constant(0)}
    for i,v in enumerate((pair[0],pair[1],-pair[0],-pair[1])):outputs[f'f{i}']=v
    dag=b.freeze(outputs)
    box={'q':(-1,1),'d':(1,2),'g':(0,1),'px':(-2,3),'py':(-1,1)}
    rows=tuple((i,0,(f'f{i}',)) for i in range(4))
    result=gate.certify_affine_baseline_proposal(dag,box,rows,('bx','by'),('cx','cy'),
        ((1,),)*4,((1,),)*4,(0,)*4,proposal,row_ids=tuple(f'r{i}' for i in range(4)),
        affine_names=('d','g','px','py'),sample_count=4,axis_rms=(F(1,2),0),
        max_corner_calls=max_corner_calls)
    return result


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    p,centers=make_problem()
    result=k.propose_shared_dual(p);cert=result['certificate'];proposal=result['proposal']
    check('one shared dual automatically selected for32 scenarios',result['status']=='finite_scenarios_separated')
    check('payload preserves exact ordered row IDs and rational weights',
          set(proposal)=={'row_ids','row_weights'} and proposal['row_ids']==p['row_ids'] and
          proposal['row_weights']==(F(-1),F(-1),F(1),F(1)))
    check('both nuisance cases retain all16 affine corners',len(p['scenarios'])==32 and
          all(sum(name.startswith(f'nuisance{j}:') for name,_ in p['scenarios'])==16 for j in (0,1)))
    check('exact shared gap three exceeds original RMS support two',cert['gap']==3 and cert['separate_axis_noise_squared']==(4,0))
    check('free axis baseline cancels exactly',cert['axis_masses']==(0,0))
    comparisons=0
    for name,intervals in p['scenarios']:
        exact=max(sum(w*x for w,x in zip(proposal['row_weights'],corner)) for corner in product(*intervals))
        distance=1+int(name.split(':corner')[1][0])
        assert exact==dict(cert['scenario_supports'])[name]==-3*distance
        comparisons+=2**len(intervals)
    check('independent scenario support vertex comparison',comparisons==512)
    check('sparse exact LP declared dimensions',
          result['lp']['variable_count']==135 and result['lp']['inequality_count']==297 and result['lp']['equality_count']==1)
    check('LP conservative noise majorant preserves originalN',result['lp']['conservative_noise_coefficients']==(2,0))
    check('fresh finite-family exact replay',k.verify_shared_dual(p,cert))
    check('finite scenario certificate refuses whole-cell and optical scope',
          not cert['whole_cell_coverage_proved'] and not cert['scenario_source_binding_verified'] and
          not cert['actual_optical_exclusion_proved'] and cert['fresh_whole_cell_certificate_required'])
    # Neither of the old single-scenario profile residuals works on the other.
    for index,center in enumerate(centers):
        prof=old.common_baseline_profile(tuple((v,1) for v in center),(0,)*4,
                                        (1,-F(1,4)),(1,F(1,4)))
        own=k.certify_shared_dual(p,prof['dual'])
        check(f'individual profile{index} fails the shared family',not own['finite_scenario_separation_proved'] and own['gap']<0)

    # Direct composition with the new generic16corner gate. No actual source
    # compiler or physical input is constructed, and all values are abstract.
    whole=whole_generic_gate(proposal)
    missed=whole_generic_gate(proposal,nonlinear=True)
    check('fresh complete generic cell gate verifies the affine family',whole['excluded'] and whole['support_upper']==-4)
    check('same finite scenarios do not exclude a nonlinear interior fit',not missed['excluded'] and missed['support_upper']==0)
    check('nonlinear hidden fit is exact free algebra',all(v==0 for v in (F(0)*(F(0)+1),F(0)*(F(0)-1))))
    check('whole-cell integration does not promote generic source to optics',not whole['actual_optical_exclusion_proved'])
    swapped=dict(proposal,row_ids=tuple(reversed(proposal['row_ids'])))
    check('whole-cell consumer refuses reordered row association',refuses(lambda:whole_generic_gate(swapped)))

    # Convex-hull obstruction: both singleton scenarios are individually
    # separated, but their convex hull contains the generic target.
    antipodal=k.scenario_problem(p['row_ids'],p['row_keys'],(0,)*4,
        (('positive',tuple((F(v),F(v)) for v in centers[0])),
         ('negative',tuple((-F(v),-F(v)) for v in centers[0]))),sample_count=4,axis_rms=(0,0))
    obstructed=k.propose_shared_dual(antipodal)
    check('absence of one convex support separator stays unresolved',obstructed['status']=='unresolved')
    check('antipodal singleton families are individually nonfitting',
          all(old.common_baseline_profile(tuple((s*v,) for v in centers[0]),(0,)*4,(1,),(1,))['minimum_squared_error']>0 for s in (-1,1)))
    check('unresolved proposal has no existence or feasibility verdict',
          not obstructed['physical_existence_proved'] and not obstructed['actual_optical_exclusion_proved'])

    # Separate nonzero axis budgets and exact strict boundary.
    keys=((0,0),(1,0),(0,1),(1,1));ids=('x0','x1','y0','y1')
    zero_box=(('zero',((0,0),)*4),)
    boundary=k.scenario_problem(ids,keys,(2,0,1,0),zero_box,sample_count=2,axis_rms=(F(1,2),1))
    bc=k.certify_shared_dual(boundary,(1,-1,1,-1))
    check('exact two-axis RMS boundary retained',bc['gap']==3 and bc['separate_axis_noise_squared']==(1,4) and not bc['finite_scenario_separation_proved'])
    bp=k.scenario_problem(ids,keys,(F(201,100),0,1,0),zero_box,sample_count=2,axis_rms=(F(1,2),1))
    check('strict two-axis perturbation is recognized',k.certify_shared_dual(bp,(1,-1,1,-1))['finite_scenario_separation_proved'])
    enlarged=k.scenario_problem(p['row_ids'],p['row_keys'],p['values'],p['scenarios'],sample_count=400,axis_rms=p['axis_rms'])
    check('selected row count cannot replace originalN',not k.certify_shared_dual(enlarged,proposal['row_weights'])['finite_scenario_separation_proved'])
    free_single=k.scenario_problem(('only',),((0,0),),(5,),(('one',((0,1),)),),sample_count=1,axis_rms=(F(1,2),0))
    bounded_single=k.scenario_problem(('only',),((0,0),),(5,),(('one',((0,1),)),),sample_count=1,axis_rms=(F(1,2),0),zero_axis_mass=(False,True))
    check('free baseline with one row cannot create a separator',k.propose_shared_dual(free_single)['status']=='unresolved')
    check('included finite baseline allows nonzero mass separator',k.propose_shared_dual(bounded_single)['certificate']['finite_scenario_separation_proved'])
    check('nonzero free-baseline mass is refused by exact checker',refuses(lambda:k.certify_shared_dual(free_single,(1,))))
    # A numerical solver's claimed gap and internal variables are never used.
    fake=k.propose_shared_dual(p,proposer=lambda lp:dict(status='OPTIMAL',x=(0,)*lp['variable_count'],objective=10**30,whole_cell_excluded=True))
    check('fabricated optimizer gap cannot promote zero weights',fake['status']=='unresolved' and fake['certificate']['gap']==0)
    valid=k.propose_shared_dual(p,proposer=lambda lp:dict(status='FAILED',x=proposal['row_weights'],objective=-10**30))
    check('valid weights are certified independently of solver status/objective',valid['certificate']==cert)
    jittered=k.propose_shared_dual(p,weight_bits=17,proposer=lambda lp:dict(x=(-1.0001,-1,1,1.0003)))
    check('rationalization restores exact mass before fresh proof',jittered['certificate']['axis_masses']==(0,0) and k.verify_shared_dual(p,jittered['certificate']))
    nonfinite=k.propose_shared_dual(p,proposer=lambda lp:dict(x=(float('nan'),0,0,0)))
    check('nonfinite numerical proposal remains unresolved',nonfinite['status']=='unresolved' and nonfinite['certificate'] is None)
    unavailable=k.propose_shared_dual(p,proposer=lambda lp:dict(x=None))
    check('missing proposal remains unresolved',unavailable['status']=='unresolved' and unavailable['proposal'] is None)
    for cap in ('max_variables','max_constraints','max_nonzeros'):
        called=[]
        capped=k.propose_shared_dual(p,**{cap:0},proposer=lambda lp:called.append(True))
        check(cap+' limits before solver allocation',capped['status']=='unresolved' and capped['proposal'] is None and not called)
    check('zero rounding precision is valid and replayed',k.propose_shared_dual(p,weight_bits=0)['certificate']==cert)
    roots=0
    for value in (F(0),F(1,7),F(2),F(9),F(313,19)):
        for bits in (0,1,7,31):
            upper=k._sqrt_upper(value,bits);step=F(1,1<<bits)
            assert upper*upper>=value and (upper==0 or (upper-step)**2<value)
            roots+=1
    check('all outward rational root coefficients independently squared',roots==20)

    for field,value in (('whole_cell_coverage_proved',True),('finite_scenario_separation_proved',1),('gap',F(10000)),('scenario_supports',())):
        bad=deepcopy(cert);bad[field]=value
        check('replay rejects certificate corruption '+field,not k.verify_shared_dual(p,bad))
    for field in ('scenario','value','noise','mass','ID','key'):
        ids2=list(p['row_ids']);keys2=list(p['row_keys']);values=list(p['values']);scenarios=list(p['scenarios']);eta=p['axis_rms'];mass=p['zero_axis_mass']
        if field=='scenario':scenarios[0]=(scenarios[0][0],((F(-100),F(100)),)+scenarios[0][1][1:])
        elif field=='value':values[0]=F(1)
        elif field=='noise':eta=(F(1),0)
        elif field=='mass':mass=(False,False)
        elif field=='ID':ids2[0]='foreign'
        else:keys2[0]=(0,1)
        changed=k.scenario_problem(ids2,keys2,values,scenarios,sample_count=p['sample_count'],axis_rms=eta,zero_axis_mass=mass)
        check('replay binds changed actual '+field,not k.verify_shared_dual(changed,cert))
    for name,call in (
        ('float data',lambda:k.scenario_problem(('a',),((0,0),),(0.0,),(('s',((0,1),)),),sample_count=1,axis_rms=(0,0))),
        ('duplicate sample key',lambda:k.scenario_problem(('a','b'),((0,0),(0,0)),(0,0),(('s',((0,1),(0,1))),),sample_count=1,axis_rms=(0,0))),
        ('missing scenario row',lambda:k.scenario_problem(('a','b'),((0,0),(0,1)),(0,0),(('s',((0,1),)),),sample_count=1,axis_rms=(0,0))),
        ('Boolean sample count',lambda:k.scenario_problem(('a',),((0,0),),(0,),(('s',((0,1),)),),sample_count=True,axis_rms=(0,0))),
        ('Boolean mass alias',lambda:k.scenario_problem(('a',),((0,0),),(0,),(('s',((0,1),)),),sample_count=1,axis_rms=(0,0),zero_axis_mass=(1,True))),
    ):check(name+' refused',refuses(call))
    forged=deepcopy(p);forged['whole_cell_coverage_proved']=True
    check('caller cannot self-assert scenario source coverage',refuses(lambda:k.propose_shared_dual(forged)))

    paths=(
        'risley_lattice/shared_scenario_dual_v19_2026_09_27.py',
        'paper/SHARED_SCENARIO_DUAL_V19_2026_09_27.md',
        'experiments/shared_scenario_dual_v19_2026_09_27.py',
        'risley_lattice/affine_baseline_support_v19_2026_09_27.py',
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md',
        'paper/COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md',
        'risley_lattice/joint_corner_weights_v15_2026_09_27.py',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'risley_lattice/reference_face_terminal_v17_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
        generic_scenarios=32,generic_affine_corners_per_nuisance=16,generic_selected_rows=4,
        independent_scenario_support_vertices=comparisons,independent_root_rounding_checks=roots,
        automatic_one_dual_for_all_scenarios=True,exact_separate_axis_RMS_replay=True,
        generic_complete_whole_cell_gate_integration=True,generic_hidden_interior_fit_retained=True,
        finite_scenario_coverage_of_nonlinear_source_proved=False,actual_source_numeric_API_executed=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,physical_feasibility_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_evaluations=0,observations_instantiated=0)
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/shared_scenario_dual_v19.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({n:report[n] for n in ('status','check_count','generic_scenarios','independent_scenario_support_vertices')}))


if __name__=='__main__':main()
