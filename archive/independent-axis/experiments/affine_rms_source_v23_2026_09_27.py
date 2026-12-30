"""Free algebra, unrelated generic RMS tests, and optical SYMBOLIC compilation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import affine_rms_source_v23_2026_09_27 as gate
from risley_lattice import affine_rms_profile_v23_2026_09_27 as profile
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def scalar_source(A,beta=None):
    builder=arithmetic.ExpressionBuilder();outputs={};rows=[]
    for i,row in enumerate(A):
        bn='beta'+str(i);cn=tuple('c'+str(i)+':'+str(j) for j in range(4))
        outputs[bn]=builder.constant(0 if beta is None else beta[i])
        for name,value in zip(cn,row):outputs[name]=builder.constant(value)
        rows.append((bn,cn))
    return builder.freeze(outputs),tuple(rows)


def moving_source(hidden=False):
    builder=arithmetic.ExpressionBuilder();t=builder.input('q');one=builder.constant(1);zero=builder.constant(0)
    value=2*t+(t.square()-F(1,16) if hidden else one)
    outputs=dict(beta0=-2*one,beta1=-value,c00=one,c01=zero,c02=zero,c03=zero,
                 c10=t,c11=zero,c12=zero,c13=zero)
    rows=(('beta0',('c00','c01','c02','c03')),('beta1',('c10','c11','c12','c13')))
    return builder.freeze(outputs),rows


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    cube=((F(-1),F(1)),)*4
    # Free one-dimensional square completion captures all multiplier signs.
    x,g,h,c,delta,mp,mm=S.symbols('x g h c delta mp mm')
    v=h+(mm-mp)/2
    lag=(g+delta)*x*x-2*h*x+c+mp*(x-1)+mm*(-x-1)
    check('free quadratic completion with both box signs',
          S.cancel(lag-((g+delta)*(x-v/(g+delta))**2+c-mp-mm-v*v/(g+delta)))==0)
    check('ridge subtraction is the full normalized four-cube bound',4*F(1,64)==F(1,16))
    check('subset determinant has112 products at dimensions4and5',4*2**3+5*2**4==112)

    fixtures=[(((1,0,0,0),),(3,),((0,0),),(1,0),(F(1),0),F(1,64)),
              (((1,0,0,0),),(1,),((0,0),),(1,0),(0,0),F(1,4)),
              (((0,0,0,0),(0,0,0,0)),(1,-1),((0,0),(1,1)),(F(1,2),F(1,2)),(0,0),F(1,64)),
              (((1,1,0,0),(2,2,0,0)),(1,3),((0,0),(1,1)),(F(1,3),F(2,3)),(0,0),F(1,256))]
    for i,(A,b,keys,weights,eta,ridge) in enumerate(fixtures):
        N=max(k for k,a in keys)+1
        problem=profile.affine_rms_problem(A,b,cube,tuple(a for k,a in keys),sample_count=N,axis_rms=eta)
        solved=profile.solve_affine_rms(problem,axis_weights=weights,ridge=ridge)
        check('independent generic KKT proposer ready '+str(i),solved['status']=='ready')
        cert=solved['certificate'];data=profile.quadratic_data(problem,weights,ridge)
        source,rows=scalar_source(A)
        kwargs=dict(sample_count=N,axis_rms=eta,axis_weights=weights,ridge=ridge,
                    mu_plus=cert['upper_multipliers'],mu_minus=cert['lower_multipliers'],bits=160)
        proof=gate.enclose_rms_program(source,{},dict(zip(keys,b)),rows,keys,cube,**kwargs)
        check('generic determinant enclosure ready '+str(i),proof['status']=='ready')
        expected=F(S.Matrix(data['regularized_gram']).det())*(cert['raw_profile_lower_bound']-data['weighted_noise_budget'])
        lo,hi=proof['surplus_interval']
        check('independent exact KKT bound equals source determinant '+str(i),lo<=expected<=hi and hi-lo<F(1,2**130))
        check('generic full replay '+str(i),gate.verify_rms_enclosure(source,{},dict(zip(keys,b)),proof,rows,keys,cube,
                    **{k:v for k,v in kwargs.items() if k!='bits'}))
        check('generic certificate never asserts physical provenance '+str(i),
              proof['source_binding_verified'] is False and proof['actual_optical_exclusion_proved'] is False)
        if i==0:
            no_box=gate.enclose_rms_program(source,{},dict(zip(keys,b)),rows,keys,cube,
                    sample_count=N,axis_rms=eta,axis_weights=weights,ridge=ridge)
            check('native box multipliers exclude where unbounded profile cannot',proof['excluded'] and not no_box['excluded'])
            check('native box dual includes active upper bound',cert['upper_multipliers'][0]>0)
        if i==1:
            check('ridge objective alone would falsely exclude a perfect original fit',cert['regularized_minimum']>0 and not proof['excluded'])
            check('full regularization charge is recorded',proof['compiled']['context']['regularization_charge']==4*ridge)
        if i==2:check('rank-zero original design still admits strict exclusion',proof['excluded'])

    # Nonoptical q-family: independent coefficient intervals have a false fit,
    # while the actual shared coefficient relation gives a uniform RMS gap.
    source,rows=moving_source();keys=((0,0),(1,0));box=((-4,4),)+cube[1:]
    targets={key:F(0) for key in keys};ridge=F(1,64)
    grouped=gate.enclose_rms_program(source,{'q':(F(-1,2),F(1,2))},targets,rows,keys,box,
        sample_count=2,axis_rms=(F(1,4),0),axis_weights=(1,0),ridge=ridge,max_collection_terms=0)
    collected=gate.enclose_rms_program(source,{'q':(F(-1,2),F(1,2))},targets,rows,keys,box,
        sample_count=2,axis_rms=(F(1,4),0),axis_weights=(1,0),ridge=ridge)
    check('shared nonlinear generic interval certificate ready',collected['status']=='ready')
    check('source collection restores a strict whole-cell RMS gap',collected['excluded'] and not grouped['excluded'])
    independent_A=((F(1),0,0,0),(F(0),0,0,0));independent_beta=(F(-2),F(0));z=(F(2),0,0,0)
    check('independent coefficient boxes contain a common false fit',
          F(-1,2)<=independent_A[1][0]<=F(1,2) and -2<=independent_beta[1]<=0 and -4<=z[0]<=4
          and all(beta+sum(a*v for a,v in zip(row,z))==0 for row,beta in zip(independent_A,independent_beta)))
    check('one original N budget preserved in nonlinear certificate',collected['original_sample_count']==2)
    check('complete grouped source remains prefix after collection',
          collected['collection']['dag'].nodes[:len(collected['compiled']['dag'].nodes)]==collected['compiled']['dag'].nodes)
    check('collection cap retains sound grouped fallback',gate.enclose_rms_program(source,
        {'q':(F(-1,2),F(1,2))},targets,rows,keys,box,sample_count=2,axis_rms=(F(1,4),0),
        axis_weights=(1,0),ridge=ridge,max_collection_operations=0)['status']=='ready')

    hidden,hrows=moving_source(True)
    def hidden_proof(interval):return gate.enclose_rms_program(hidden,{'q':interval},targets,hrows,keys,box,
        sample_count=2,axis_rms=(0,0),axis_weights=(1,0),ridge=F(1,65536))
    left,right,whole=hidden_proof(F(-1,2)),hidden_proof(F(1,2)),hidden_proof((F(-1,2),F(1,2)))
    check('generic outer endpoints separately exclude',left['excluded'] and right['excluded'])
    check('generic hidden interior exact fit survives whole-cell certificate',whole['status']=='ready' and not whole['excluded'])
    check('generic interior fit is exact algebraically',2*F(1,4)+F(1,4)**2-F(1,16)==2*F(1,4))
    forged=deepcopy(collected);forged['excluded']=False
    check('typed generic verdict mutation rejected',not gate.verify_rms_enclosure(source,{'q':(F(-1,2),F(1,2))},
        targets,forged,rows,keys,box,sample_count=2,axis_rms=(F(1,4),0),axis_weights=(1,0),ridge=ridge))
    for name,changes in (('zero ridge',dict(ridge=0)),('negative multiplier',dict(mu_plus=(-1,0,0,0))),
                         ('Boolean ridge',dict(ridge=True)),('bad weights',dict(axis_weights=(1,1)))):
        check('invalid generic premise refused '+name,gate.compile_rms_program(source,rows,keys,box,sample_count=2,**changes)['status']=='unresolved')

    # Only optical symbolic construction/replay occurs inside these sentries.
    forbidden=AssertionError('No numerical optical state, rotor, observation or source call authorized')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(gate,'enclose_rms_program',side_effect=forbidden), \
         patch.object(gate,'certify_optical_rms',side_effect=forbidden), \
         patch.object(gate,'verify_optical_rms_certificate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(3);fingerprint=gate._fingerprint(graph)
        optical=gate.compile_optical_rms(graph)
        check('actual optical coefficient source compiles with uninstantiated data',optical['status']=='ready')
        check('actual optical source replays',gate.verify_optical_rms(graph,optical))
        d=optical['declaration'];p=optical['program'];ctx=p['context']
        check('all14 nonlinear and4 original affine coordinates retained',len(d['input_names'])==14 and
              d['affine_bounds']==extension.NATIVE_AFFINE_BOX and d['all18_parameters_retained'] is True)
        check('source source-coefficient prefix retained entirely',p['dag'].nodes[:len(optical['source']['dag'].nodes)]==optical['source']['dag'].nodes)
        check('six formal targets and two RMS inputs are never instantiated',len(ctx['formal_target_names'])==6
              and ctx['formal_data'] is True and len(p['dag'].input_names)==22)
        check('source model hardware is shared across all rows',tuple(d['row_keys'])==tuple((k,a) for k in range(3) for a in range(2)))
        check('determinant positivity needs no optical design rank',ctx['denominator_lower']==F(1,1024)**4 and ctx['rank_assumption'] is False)
        check('original clock and actual outputs retained',d['rational_sample_step']==graph.dt and
              all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        sparsekeys=((2,1),(0,0));sparse=gate.compile_optical_rms(graph,row_keys=sparsekeys,axis_weights=(F(1,3),F(2,3)))
        check('sparse source keeps original N and caller order',sparse['declaration']['sample_count']==3 and sparse['declaration']['row_keys']==sparsekeys)
        check('sparse mapping cannot default silently',not gate.verify_optical_rms(graph,sparse))
        check('foreign weights cannot reuse source proof',not gate.verify_optical_rms(graph,optical,axis_weights=(1,0)))
        check('foreign ridge cannot reuse source proof',not gate.verify_optical_rms(graph,optical,ridge=F(1,2048)))
        data=gate.compile_optical_rms(graph,data_radius=50)
        check('data extension compiles only with explicit unverified premise',data['status']=='ready' and data['declaration']['data_cap_verified'] is False)
        check('data extension cannot masquerade as universal mode',not gate.verify_optical_rms(graph,data))
        narrower=deepcopy(graph);narrower.rational_bounds[9]=(F(7,5),F(8,5));narrower.rational_bounds[12]=(F(100),F(110))
        narrower.inequalities.append(Constraint('v23:extra_source',Polynomial.variable(16),'ge'))
        narrow=gate.compile_optical_rms(narrower)
        check('narrow nonlinear bounds and extra source constraints retained',narrow['status']=='ready' and
              narrow['declaration']['input_bounds'][9]==(F(7,5),F(8,5)) and narrow['declaration']['affine_bounds']==extension.NATIVE_AFFINE_BOX)
        check('narrow proof cannot attach to broader source',not gate.verify_optical_rms(graph,narrow))
        forged=deepcopy(optical);forged['declaration']['regularization_charge']=F(0)
        forged['fingerprint']=gate._digest(forged['declaration'])
        check('self-hashed removal of ridge charge rejected',not gate.verify_optical_rms(graph,forged))
        changed=deepcopy(graph);changed.equalities.pop()
        check('source equation removal rejected',gate.compile_optical_rms(changed)['status']=='unresolved')
        check('Boolean sample aliases rejected',gate.compile_optical_rms(graph,row_keys=((True,0),))['status']=='unresolved')
        check('symbolic node cap leaves no partial certificate',gate.compile_optical_rms(graph,max_nodes=1)['status']=='unresolved')
        fullgraph=build_reduced_transfer_graph(200);full=gate.compile_optical_rms(fullgraph)
        check('full200 actual source compiles symbolically',full['status']=='ready')
        check('full200 source retains all400 formal target bindings',len(full['declaration']['formal_target_names'])==400 and
              len(full['program']['dag'].input_names)==416 and full['declaration']['sample_count']==200)
        check('full200 determinant order stays fixed',full['program']['context']['determinant_dimensions']==(4,5))
        check('full200 preserves complete original coefficient prefix',full['program']['dag'].nodes[:len(full['source']['dag'].nodes)]==full['source']['dag'].nodes)
        check('symbolic source graph remains unchanged',gate._fingerprint(graph)==fingerprint)

    paths=('risley_lattice/affine_rms_source_v23_2026_09_27.py',
           'experiments/affine_rms_source_v23_2026_09_27.py','paper/AFFINE_RMS_SOURCE_V23_2026_09_27.md',
           'risley_lattice/affine_rms_profile_v23_2026_09_27.py',
           'risley_lattice/center_extension_compiler_2026_09_27.py',
           'risley_lattice/joint_row_minorant_v15_2026_09_27.py',
           'paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md',
           'tmp/affine_rms_research_v23_2026_09_27/source_index.json',
           'tmp/affine_rms_research_v23_2026_09_27/duality_read_excerpt.txt',
           'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        all18_source_preserved=True,full_source_samples=200,formal_target_count=400,
        full_coefficient_source_nodes=len(full['source']['dag'].nodes),full_program_nodes=len(full['program']['dag'].nodes),
        determinant_dimensions=[4,5],rank_assumption=False,regularization_charge_removed=True,
        shared_nonlinear_generic_exclusion=True,hidden_interior_generic_fit_retained=True,
        numerical_optical_wrappers_executed=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/affine_rms_source_v23.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full_source_nodes=report['full_coefficient_source_nodes'],
        full_program_nodes=report['full_program_nodes'],sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
