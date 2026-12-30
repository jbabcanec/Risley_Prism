"""Independent exact finite-scenario/LP audit and generic whole-cell trap."""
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
from risley_lattice import affine_baseline_support_v19_2026_09_27 as gate
from risley_lattice import center_expression_arithmetic_2026_09_27 as a


def satisfies(lp, vector):
    if len(vector)!=lp['variable_count']:return False
    if any(sum((value*vector[j] for j,value in row),F(0))>rhs for row,rhs in zip(lp['rows'],lp['rhs'])):return False
    if any(sum((value*vector[j] for j,value in row),F(0))!=rhs for row,rhs in zip(lp['equality_rows'],lp['equality_rhs'])):return False
    return all((lo is None or lo<=v) and (hi is None or v<=hi) for v,(lo,hi) in zip(vector,lp['bounds']))


def main():
    checks=[]
    def check(name,condition):
        assert bool(condition),name
        assert name not in checks
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    ids=tuple('axis'+str(j//3)+'row'+str(j%3) for j in range(6))
    keys=((2,0),(7,0),(19,0),(1,1),(9,1),(22,1))
    y=tuple(map(F,(4,-3,2,5,-2,-1)))
    raw=(1,-2,1,2,-1,-1);weights=tuple(F(v,4) for v in raw)
    radii=(F(1,8),F(1,4),F(1,16),F(1,8),F(1,4),F(1,16))
    null=(1,0,-1,0,1,-1)
    scenarios=[]
    for side,bits in product((-1,1),product((0,1),repeat=4)):
        d=F(2+3*bits[0]);g=F(-1+3*bits[1]);px=F(-3+7*bits[2]);py=F(-2+3*bits[3])
        shifts=(px+g+d,py-2*g+d)
        centers=tuple(shifts[axis]+side*v-d*w for (_,axis),v,w in zip(keys,null,raw))
        intervals=tuple((center-d*radius,center+d*radius) for center,radius in zip(centers,radii))
        scenarios.append((f'side{side}:corner'+''.join(map(str,bits)),intervals))
    problem=k.scenario_problem(ids,keys,y,scenarios,sample_count=24,axis_rms=(F(1,6),F(1,3)))
    cert=k.certify_shared_dual(problem,weights)
    check('one exact signed dual binds thirtytwo six-row scenarios',len(cert['scenario_supports'])==32 and cert['one_dual_shared_by_every_scenario'] is True)
    check('heterogeneous signed support is exact',cert['worst_scenario_support']==-F(43,8))
    check('nonzero generic response pairing independently exact',cert['data_pairing']==F(25,4) and cert['gap']==F(93,8))
    check('separate nonzero axis noise roots are onehalf and one',cert['separate_axis_noise_squared']==(F(1,4),F(1)))
    check('both free baseline masses cancel exactly',cert['axis_masses']==(0,0))
    check('strict finite-family gap confirmed without optimizer',cert['finite_scenario_separation_proved'] and k.verify_shared_dual(problem,cert))
    vertex_count=0
    for name,box in problem['scenarios']:
        pairings=tuple(sum((w*v for w,v in zip(weights,point)),F(0)) for point in product(*box))
        assert max(pairings)==dict(cert['scenario_supports'])[name]
        vertex_count+=len(pairings)
    check('2048 exact scenario row-box vertex comparisons',vertex_count==2048)
    lp=k.shared_scenario_lp(problem,sqrt_bits=17)
    check('independent LP dimension reconstruction',lp['variable_count']==201 and lp['inequality_count']==429 and lp['equality_count']==2)
    check('LP preserves originalN rather than six selected rows',lp['axis_selected_counts']==(3,3) and all(c*c>=eta*eta*24*3 for c,eta in zip(lp['conservative_noise_coefficients'],problem['axis_rms'])))
    noise_upper=sum(lp['conservative_noise_coefficients'],F(0))/2
    check('infinity-norm proposal cost safely exceeds exact noise',noise_upper>F(3,2))
    vector=list(weights)+( [F(1,2),F(1,2),cert['gap']-noise_upper] )
    for _,box in problem['scenarios']:
        vector.extend(max(w*lo,w*hi) for w,(lo,hi) in zip(weights,box))
    check('full exact shared-lambda LP witness satisfies every constraint',satisfies(lp,vector))
    altered=list(vector);altered[lp['objective_index']]+=F(1,100)
    check('increasing tight gap violates actual LP',not satisfies(lp,altered))
    altered=list(vector);altered[9]-=F(1,100)
    check('lowering active signed support epigraph violates LP',not satisfies(lp,altered))
    altered=list(vector);altered[6]=0
    check('dropping axis infinity norm violates weight guards',not satisfies(lp,altered))
    # Untrusted callbacks supply no proof except their exact rechecked weights.
    proposal=k.propose_shared_dual(problem,proposer=lambda _:dict(status='failed',x=tuple(16*w for w in weights),objective=10**50))
    check('common rational rescaling ignores false solver status and objective',proposal['certificate']==cert and proposal['proposal']['row_weights']==weights)
    fake=k.propose_shared_dual(problem,proposer=lambda _:dict(status='optimal',x=(0,)*6,objective=10**50))
    check('fabricated optimum with zero weights remains unresolved',fake['status']=='unresolved' and not fake['certificate']['finite_scenario_separation_proved'])
    drift=k.propose_shared_dual(problem,weight_bits=12,proposer=lambda _:dict(x=tuple(w+F(1,17) for w in weights)))
    check('axis mean restoration freshly rechecked',drift['certificate']['axis_masses']==(0,0) and k.verify_shared_dual(problem,drift['certificate']))
    for cap in ('max_variables','max_constraints','max_nonzeros'):
        invoked=[]
        result=k.propose_shared_dual(problem,**{cap:0},proposer=lambda _:invoked.append(True))
        check(cap+' aborts before untrusted solver is called',result['status']=='unresolved' and not invoked and result['proposal'] is None)
    for bad in (float('nan'),float('inf'),True):
        result=k.propose_shared_dual(problem,proposer=lambda _,bad=bad:dict(x=(bad,)*6))
        check('malformed solver value '+repr(bad)+' unresolved',result['status']=='unresolved' and result['certificate'] is None)
    # Exact two-radical boundary on a different two-axis free-baseline family.
    bid=('x0','x1','y0','y1');bkeys=((1,0),(2,0),(0,1),(3,1));lam=(1,-1,1,-1)
    boundary=k.scenario_problem(bid,bkeys,(F(2),F(1),F(5),F(1)),(('b',((0,0),)*4),),sample_count=8,axis_rms=(F(1,2),F(3,4)))
    bc=k.certify_shared_dual(boundary,lam)
    check('independent two-radical boundary is retained',bc['gap']==5 and bc['separate_axis_noise_squared']==(4,9) and not bc['finite_scenario_separation_proved'])
    inward=k.scenario_problem(bid,bkeys,(F(2)-F(1,100),F(1),F(5),F(1)),(('b',((0,0),)*4),),sample_count=8,axis_rms=(F(1,2),F(3,4)))
    check('noise boundary cannot pass by squaring away deficit',not k.certify_shared_dual(inward,lam)['finite_scenario_separation_proved'])
    check('original context refuses float response',refuses(lambda:k.scenario_problem(('r',),((0,0),),(1.0,),(('s',((0,1),)),),sample_count=1,axis_rms=(0,0))))
    check('nonzero mass cannot silently cancel free baseline',refuses(lambda:k.certify_shared_dual(problem,(1,)*6)))
    check('duplicate scenario names refused',refuses(lambda:k.scenario_problem(ids,keys,y,scenarios+[scenarios[0]],sample_count=24,axis_rms=(0,0))))
    check('Boolean original count refused',refuses(lambda:k.scenario_problem(ids,keys,y,scenarios,sample_count=True,axis_rms=(0,0))))
    for field,value in (('whole_cell_coverage_proved',True),('gap',F(100000)),('finite_scenario_separation_proved',1),('scenario_supports',())):
        changed=deepcopy(cert);changed[field]=value
        check('fresh exact replay rejects '+field,not k.verify_shared_dual(problem,changed))
    for label,changed in (('noise',dict(problem,axis_rms=(F(1,3),F(1,3)))),('N',dict(problem,sample_count=25)),('target',dict(problem,values=(F(5),)+y[1:])),('IDs',dict(problem,row_ids=tuple(reversed(ids))))):
        check('certificate bound to changed '+label,not k.verify_shared_dual(changed,cert))
    forged=dict(problem,scenario_source_binding_verified=True)
    check('caller cannot claim scenario source association',refuses(lambda:k.certify_shared_dual(forged,weights)))

    # Distinct both-axis whole-cell composition; none of these is optical data.
    ib=('x+','x-','y+','y-');rk=((0,0),(1,0),(0,1),(1,1));iw=(-F(1,2),F(1,2),-F(1,2),F(1,2))
    endpoints=(('left',((0,0),(0,0),(4,4),(-4,-4))),('right',((4,4),(-4,-4),(0,0),(0,0))))
    ip=k.scenario_problem(ib,rk,(0,)*4,endpoints,sample_count=2,axis_rms=(F(1,4),F(1,2)))
    ic=k.certify_shared_dual(ip,iw)
    check('shared endpoint proposal has strict exact two-axis gap',ic['gap']==4 and ic['separate_axis_noise_squared']==(F(1,16),F(1,4)) and ic['finite_scenario_separation_proved'])
    results=[]
    for nonlinear in (False,True):
        builder=a.ExpressionBuilder();q=builder.input('q')
        for n in ('d','g','px','py'):builder.input(n)
        radical=(1+q.square()).sqrt()
        outputs={'tx':radical,'ty':-radical,'cx':3*radical,'cy':5*radical}
        first,second=(q*(q+2)/2,q*(q-2)/2) if nonlinear else (2+q,2-q)
        for j,v in enumerate((first,-first,second,-second)):outputs['xi'+str(j)]=v
        dag=builder.freeze(outputs)
        rows=tuple((sample,axis,('xi'+str(j),)) for j,(sample,axis) in enumerate(rk))
        inputs={'q':(-2,2),'d':(1,3),'g':(-2,3),'px':(-7,11),'py':(-9,2)}
        proof=gate.certify_affine_baseline_proposal(dag,inputs,rows,('tx','ty'),('cx','cy'),((1,),)*4,((1,),)*4,(0,)*4,ic['proposal'],row_ids=ib,affine_names=('d','g','px','py'),sample_count=2,axis_rms=(F(1,4),F(1,2)))
        results.append(proof)
    check('complete affine family gate proves uniform support minusfour',results[0]['excluded'] and results[0]['support_upper']==-4)
    check('same endpoint scenarios cannot discard nonlinear interior fit',not results[1]['excluded'] and results[1]['support_upper']==0)
    check('both-axis common radical baselines cancel exactly',results[0]['program']['baseline_masses']==(0,0) and results[1]['program']['baseline_masses']==(0,0))
    check('complete generic corner recheck preserves unproved optical scope',all(p['actual_optical_exclusion_proved'] is False for p in results))
    check('quadratic hidden fit is exact algebra',all(v==0 for v in (F(0)*(F(0)+2)/2,F(0)*(F(0)-2)/2)))

    author_path='experiments/results/universal_attack_2026_09_27/shared_scenario_dual_v19.json'
    author=json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('final author report binds current sources',author['status']=='PASS' and all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['source_sha256'].items()))
    paths=('paper/SHARED_SCENARIO_DUAL_INDEPENDENT_AUDIT_V19_2026_09_27.md',
        'experiments/shared_scenario_dual_independent_audit_v19_2026_09_27.py',author_path,
        'risley_lattice/shared_scenario_dual_v19_2026_09_27.py','paper/SHARED_SCENARIO_DUAL_V19_2026_09_27.md',
        'experiments/shared_scenario_dual_v19_2026_09_27.py','risley_lattice/affine_baseline_support_v19_2026_09_27.py',
        'risley_lattice/reference_face_terminal_v17_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_scenario_vertex_comparisons=vertex_count,distinct_generic_rows=6,distinct_generic_scenarios=32,
        exact_LP_variables=201,exact_LP_inequalities=429,exact_LP_equalities=2,
        exact_shared_vector_feasibility_checked=True,separate_original_axis_RMS_checked=True,
        hidden_interior_generic_fit_retained=True,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,exact_optimizer_optimality_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/shared_scenario_dual_independent_audit_v19.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),vertex_comparisons=vertex_count,report_sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
