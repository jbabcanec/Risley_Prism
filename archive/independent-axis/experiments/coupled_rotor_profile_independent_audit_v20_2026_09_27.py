"""Independent exact generic coupled-profile audit; no optical computation."""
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
from risley_lattice import coupled_rotor_profile_v20_2026_09_27 as k
from risley_lattice import shared_product_contraction_v20_2026_09_27 as support


def problem(coupled=True,**kwargs):
    opts=dict(distance_interval=(1,3),amplitude_intervals=((F(1,4),1),)*3,
        sample_count=8,axis_rms=(F(1,4),F(1,2)),
        row_constraints=(('equalX',(1,-1,0,0),0,0),('equalY',(0,0,1,-1),0,0)) if coupled else ())
    opts.update(kwargs)
    return k.coupled_profile_problem(('xleft','xright','ylow','yhigh'),((1,0),(6,0),(2,1),(7,1)),
        ((1,-1,0),(-1,1,0),(1,0,-1),(-1,0,1)),((0,0,0),)*4,((5,5,5),)*4,(2,6,-3,5),**opts)


def weights(p,named):
    return tuple(F(named.get(r['id'],0)) for r in p['inequalities'])


def lp_satisfies(lp,x):
    return (len(x)==lp['variable_count'] and
        all(sum((v*x[i] for i,v in row),F(0))<=b for row,b in zip(lp['rows'],lp['rhs'])) and
        all(sum((v*x[i] for i,v in row),F(0))==b for row,b in zip(lp['equality_rows'],lp['equality_rhs'])) and
        all((lo is None or lo<=v) and (hi is None or v<=hi) for v,(lo,hi) in zip(x,lp['bounds'])))


def main():
    checks=[]
    def check(name,v):
        assert v,name
        assert name not in checks
        checks.append(name)
    def refuses(fn):
        try:fn();return False
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
    p=problem();u=problem(False)
    primal=k.certify_relaxed_witness(u,(2,1,1,1),(4,1),u['values'])
    check('signed uncertain generic row cone fits before couplings',primal['relaxation_compatible'])
    alpha=weights(p,{'coupling:equalX:lower':F(1,4),'coupling:equalY:lower':F(3,4)})
    cert=k.certify_coupled_dual(p,alpha)
    check('distinct two-axis coupling yields exact shared gap',cert['row_weights']==(-F(1,4),F(1,4),-F(3,4),F(3,4)) and cert['gap']==7 and cert['support_upper']==0)
    check('two original RMS supports independently reconstructed',cert['separate_axis_noise_squared']==(F(1,16),F(9,4)) and cert['relaxation_excluded'])
    # Both supports attained by a single original error vector, padded with
    # zeros at the unused original samples on each axis.
    aligned=(-F(1,2),F(1,2),-F(1),F(1))
    check('one error vector attains both exact separate supports',sum(w*e for w,e in zip(cert['row_weights'],aligned))==F(7,4) and sum(v*v for v in aligned[:2])==8*F(1,4)**2 and sum(v*v for v in aligned[2:])==8*F(1,2)**2)
    check('originalN is eight despite two rows per axis',cert['separate_axis_noise_squared'][0]!=2*F(1,4)**2*F(1,8))
    tight=weights(p,{'coupling:equalY:lower':1})
    boundary=k.certify_coupled_dual(p,tight,profile_threshold=F(3,2))
    check('exact profile boundary survives strict noise gate',not boundary['relaxation_excluded'] and boundary['gap']==8 and boundary['separate_axis_noise_squared']==(0,64))
    for threshold in (F(0),F(1),F(7,5),F(149,100)):
        c=k.certify_coupled_dual(p,tight,profile_threshold=threshold)
        check('strict threshold '+str(threshold)+' excludes with original allowances',c['relaxation_excluded'] and k.verify_coupled_dual(p,c,profile_threshold=threshold))
    upper=k.certify_relaxed_witness(p,(2,1,1,1),(4,1),(4,4,1,1),profile_slack=F(3,2))
    check('exact common primal attains profile3/2',upper['relaxation_witness_verified'] and upper['separate_axis_squared_errors']==(8,32))
    check('profile upper witness charges eta plus slack only once',upper['separate_axis_squared_budgets']==(F(49,2),32) and upper['profile_upper_bound']==F(3,2))
    check('primal threshold context freshly bound',k.verify_relaxed_witness(p,upper,profile_slack=F(3,2)) and not k.verify_relaxed_witness(p,upper))
    check('strict smaller primal slack fails',not k.certify_relaxed_witness(p,(2,1,1,1),(4,1),(4,4,1,1),profile_slack=F(149,100))['relaxation_witness_verified'])
    check('coupled profile retained points not claimed physical',not upper['physical_existence_proved'] and not upper['actual_optical_exclusion_proved'])
    lp=k.coupled_dual_lp(p,sqrt_bits=12)
    vector=alpha+(F(1,4),F(3,4),F(0),F(21,4))
    check('independent exact proposal LP vector satisfies all constraints',lp_satisfies(lp,vector))
    check('LP dimensions independently derived',lp['variable_count']==16 and lp['inequality_count']==26 and lp['equality_count']==2)
    check('LP conservative noise is exact in this selected-row case',lp['conservative_noise_coefficients']==(1,2))

    # Independent finite gain/product expansion, not the dual's corner list.
    vertices=tuple((d,)+tuple(d*a for a in amp) for d in (F(1),F(3)) for amp in product((F(1,4),F(1)),repeat=3))
    gain_probes=0
    for x in vertices:
        for i,feat in enumerate(u['features']):
            values=tuple(sum(g*f*r for g,f,r in zip(gs,feat,x[1:])) for gs in product((F(0),F(5)),repeat=3))
            lower=sum(min(F(0),5*f)*r for f,r in zip(feat,x[1:]));higher=sum(max(F(0),5*f)*r for f,r in zip(feat,x[1:]))
            assert min(values)==lower and max(values)==higher
            gain_probes+=len(values)
    check('512 signed gain-corner range probes independently match interval rows',gain_probes==512)
    support_probes=0
    for left,right in product((F(0),F(1,3),F(2)),repeat=2):
        a=weights(u,{'row:xleft:upper':left,'row:xright:lower':left,'row:ylow:lower':right,'row:yhigh:upper':right})
        c=k.certify_coupled_dual(u,a)
        best=None
        for x in vertices:
            ranges=[]
            for (_,axis),feat in zip(u['row_keys'],u['features']):
                baseline=(F(4),F(1))[axis]
                ranges.append((baseline+sum(min(F(0),5*f)*r for f,r in zip(feat,x[1:])),baseline+sum(max(F(0),5*f)*r for f,r in zip(feat,x[1:]))))
            for fit in product(*ranges):
                value=sum(w*f for w,f in zip(c['row_weights'],fit))
                best=value if best is None else max(best,value)
                support_probes+=1
        assert best==c['support_upper']
        independent=support.product_linear_support(u['distance_interval'],u['amplitude_intervals'],tuple(-v for v in c['product_coefficients']))
        assert independent['bound']==c['support_upper']
    check('2304 independent shared product and row-endpoint support probes',support_probes==2304)

    raw=list(alpha)
    raw[0]+=F(1,7);raw[5]+=F(1,11)
    repaired=k.propose_coupled_dual(p,weight_bits=8,proposer=lambda lp:dict(x=raw,status='FAILED',objective=-(10**20)))
    rc=repaired['certificate']
    check('both rounded free baselines repaired exactly',rc is not None and rc['baseline_coefficients']==(0,0) and all(a>=0 for a in rc['multipliers']) and sum(rc['multipliers'])<=1)
    check('repaired certificate bound to actual rows independent of solver claim',k.verify_coupled_dual(p,rc))
    fake=k.propose_coupled_dual(p,proposer=lambda lp:dict(x=(0,)*12,objective=10**20,status='OPTIMAL'))
    check('claimed optimum with zero weights remains unresolved',not fake['certificate']['relaxation_excluded'])
    badbase=weights(p,{'row:xleft:upper':1})
    check('uncanceled baseline cannot hide behind bounded products',refuses(lambda:k.certify_coupled_dual(p,badbase)))
    absent=k.coupled_profile_problem(('onlyx',),((0,0),),((0,0,0),),((0,0,0),),((0,0,0),),(0,),
        distance_interval=(1,1),amplitude_intervals=((0,0),)*3,sample_count=3,axis_rms=(0,0),baseline_intervals=(None,(2,3)))
    ar=weights(absent,{'baseline:1:upper':F(2,3)})
    repair_absent=k.propose_coupled_dual(absent,weight_bits=7,proposer=lambda lp:dict(x=ar))
    check('axis absent from data repaired through its actual bound rows',repair_absent['certificate']['baseline_coefficients']==(0,0) and k.verify_coupled_dual(absent,repair_absent['certificate']))
    aw=k.certify_relaxed_witness(absent,(1,0,0,0),(0,2),(0,))
    check('zero products singleton d and absent-axis noise retain boundary',aw['relaxation_compatible'] and aw['separate_axis_squared_errors']==(0,0))
    empty=k.coupled_profile_problem(('a',),((0,0),),((0,0,0),),((0,0,0),),((0,0,0),),(10,),
        distance_interval=(1,2),amplitude_intervals=((0,0),)*3,sample_count=1,axis_rms=(100,100),
        row_constraints=(('lo',(1,),2,None),('hi',(1,),None,1)))
    ec=k.certify_coupled_dual(empty,weights(empty,{'coupling:lo:lower':1,'coupling:hi:upper':1}))
    check('Farkas empty polyhedron certified with zero row dual despite noise',ec['linear_relaxation_empty_proved'] and ec['relaxation_excluded'] and ec['support_upper']==-1 and ec['row_weights']==(0,))
    for cap in ('max_variables','max_constraints','max_nonzeros'):
        called=[];out=k.propose_coupled_dual(p,**{cap:0},proposer=lambda lp:called.append(True))
        check(cap+' cap avoids proposal and retains unresolved',out['status']=='unresolved' and out['certificate'] is None and not called)
    for label,raw in (('nonfinite',(float('inf'),)*12),('Boolean',(True,)*12),('short',(1,))):
        check(label+' untrusted proposal rejected safely',k.propose_coupled_dual(p,proposer=lambda lp:dict(x=raw))['certificate'] is None)
    for field,value in (('relaxation_excluded',1),('support_upper',-999),('row_weights',(0,)*4),('profile_strict_lower_bound',1),('feature_source_binding_verified',True)):
        bad=deepcopy(cert);bad[field]=value
        check('typed certificate replay rejects '+field,not k.verify_coupled_dual(p,bad))
    for field,value in (('values',(3,6,-3,5)),('sample_count',9),('axis_rms',(F(1,2),F(1,2))),('features',((0,0,0),)*4),('row_ids',tuple(reversed(p['row_ids']))),('product_vertices',((0,0,0,0),)*16)):
        bad=deepcopy(p);bad[field]=value
        check('actual context rebinding rejects '+field,not k.verify_coupled_dual(bad,cert))
    bad=deepcopy(upper);bad['fitted']=(4,4,1,2)
    check('primal equality graph violation cannot pass replay',not k.verify_relaxed_witness(p,bad,profile_slack=F(3,2)))
    bad=deepcopy(upper);bad['physical_existence_proved']=True
    check('primal cannot claim physical existence',not k.verify_relaxed_witness(p,bad,profile_slack=F(3,2)))
    check('negative threshold declaration refused',refuses(lambda:k.certify_coupled_dual(p,alpha,profile_threshold=-1)))
    check('Boolean sample count rejected',refuses(lambda:problem(sample_count=True)))
    check('reversed gain declarations rejected',refuses(lambda:k.coupled_profile_problem(('a',),((0,0),),((1,0,0),),((2,0,0),),((1,0,0),),(1,),distance_interval=(1,2),amplitude_intervals=((0,1),)*3,sample_count=1,axis_rms=(0,0))))
    report_path='experiments/results/universal_attack_2026_09_27/coupled_rotor_profile_v20.json'
    author=json.loads((ROOT/report_path).read_text(encoding='utf-8'))
    check('final author report and all source hashes match',author['status']=='PASS' and all(sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in author['source_sha256'].items()))
    paths=('paper/COUPLED_ROTOR_PROFILE_INDEPENDENT_AUDIT_V20_2026_09_27.md',
        'experiments/coupled_rotor_profile_independent_audit_v20_2026_09_27.py',report_path,
        'risley_lattice/coupled_rotor_profile_v20_2026_09_27.py','paper/COUPLED_ROTOR_PROFILE_V20_2026_09_27.md',
        'experiments/coupled_rotor_profile_v20_2026_09_27.py','risley_lattice/shared_product_contraction_v20_2026_09_27.py',
        'risley_lattice/rotor_product_support_v19_2026_09_27.py','risley_lattice/reference_face_terminal_v17_2026_09_27.py',
        'risley_lattice/shared_scenario_dual_v19_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,distinct_two_axis_profile='3/2',
        signed_gain_corner_probes=gain_probes,independent_product_row_support_probes=support_probes,
        complete_certificate_family_scope_reviewed=True,numerical_proposer_complete=False,
        source_binding_verified=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,
        full18_recovery_proved=False,optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,optical_observations_instantiated=0,
        physical_rotor_numerical_evaluations=0,source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/coupled_rotor_profile_independent_audit_v20.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report_sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
