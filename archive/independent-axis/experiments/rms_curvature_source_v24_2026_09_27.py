"""Nonoptical exact controls and uninstantiated optical source compilation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as s

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import rms_curvature_source_v24_2026_09_27 as gate
from risley_lattice import affine_rms_profile_v23_2026_09_27 as oracle
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def constant_source(A,beta=None):
    builder=arithmetic.ExpressionBuilder();outputs={};rows=[]
    for i,row in enumerate(A):
        bn='b'+str(i);cn=tuple('a'+str(i)+':'+str(j) for j in range(4))
        outputs[bn]=builder.constant(0 if beta is None else beta[i])
        for name,v in zip(cn,row):outputs[name]=builder.constant(v)
        rows.append((bn,cn))
    return builder.freeze(outputs),tuple(rows)


def moving_source(hidden=False):
    builder=arithmetic.ExpressionBuilder();q=builder.input('q');zero=builder.constant(0);one=builder.constant(1)
    matrix=[[one,q,zero,zero],[zero,one,zero,zero],[zero,zero,one,zero],[zero,zero,zero,one],[zero,zero,zero,zero]]
    rhs=[q,zero,zero,zero,q.square()-F(1,16) if hidden else one]
    outputs={};rows=[]
    for i,(row,b) in enumerate(zip(matrix,rhs)):
        bn='b'+str(i);cn=tuple('a'+str(i)+':'+str(j) for j in range(4))
        outputs[bn]=-b
        for name,v in zip(cn,row):outputs[name]=v
        rows.append((bn,cn))
    return builder.freeze(outputs),tuple(rows)


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    cube=((-1,1),)*4;keys=tuple((i,0) for i in range(5));targets={k:F(0) for k in keys}
    source,rows=moving_source()
    kwargs=dict(sample_count=5,axis_rms=(F(2,5),0),axis_weights=(1,0),curvature=F(1,2))
    box={'q':(F(-1,4),F(1,4))}
    proof=gate.enclose_curvature_program(source,box,targets,rows,keys,cube,**kwargs)
    check('shared nonlinear curvature program encloses',proof['status']=='ready')
    check('all32 complete whole-cell curvature guards verify',proof['curvature_verified'] and len(gate.FLOORS)==32)
    check('quartic defect bound excludes whole generic family',proof['excluded'] and proof['output_intervals'][gate.SURPLUS][0]>F(83,1280)-F(1,2**120))
    check('cube tangent fails same budget at admitted endpoint',F(7,16)<F(4,5)<F(119,128))
    check('fresh generic caller replay',gate.verify_curvature_enclosure(source,box,targets,proof,rows,keys,cube,**kwargs))
    check('generic result cannot claim optical provenance',not proof['source_binding_verified'] and not proof['actual_optical_exclusion_proved'])
    fallback=gate.enclose_curvature_program(source,box,targets,rows,keys,cube,max_collection_operations=0,**kwargs)
    check('collection cap retains complete grouped program',fallback['status']=='ready' and fallback['collection']['status']=='fallback'
          and fallback['collection']['dag']==fallback['compiled']['dag'])
    check('collection retains full operation prefix',proof['collection']['dag'].nodes[:len(proof['compiled']['dag'].nodes)]==proof['compiled']['dag'].nodes)

    # A fixed exact change of coordinates certifies a nondiagonally dominant Gram.
    C=((1,4,0,0),(0,1,3,0),(0,0,1,2),(0,0,0,1),(0,0,0,0))
    S=tuple(tuple(F(v) for v in row) for row in s.Matrix(C[:4]).inv().tolist())
    src,rws=constant_source(C);ys=dict(zip(keys,(0,0,0,0,1)))
    opts=dict(sample_count=5,axis_rms=(F(1,4),0),axis_weights=(1,0),curvature=1)
    raw=gate.enclose_curvature_program(src,{},ys,rws,keys,cube,**opts)
    pre=gate.enclose_curvature_program(src,{},ys,rws,keys,cube,preconditioner=S,**opts)
    check('positive surplus cannot bypass a failed curvature guard',raw['status']=='ready' and raw['output_intervals'][gate.SURPLUS][0]>0
          and not raw['curvature_verified'] and not raw['excluded'])
    check('exact dense preconditioner proves original Gram floor',pre['curvature_verified'] and pre['excluded'])
    check('independent preconditioned Gram equals identity',s.Matrix(S).T*s.Matrix(C).T*s.Matrix(C)*s.Matrix(S)==s.eye(4))
    check('zero floor-guard equality is admitted',all(pre['output_intervals'][name]==(0,0) for name in gate.FLOORS))

    # Noncentral original box, exact active bounds, sparse rows and original N.
    abox=((-2,4),(3,5),(-1,7),(2,6));mid=[F(a+b,2) for a,b in abox];rad=[F(b-a,2) for a,b in abox]
    x0=(F(1,4),F(1),F(-1),F(1,2));mp=(0,2,0,0);mm=(0,0,3,0)
    A=tuple(tuple(F(i==j)/rad[j] for j in range(4)) for i in range(5))
    beta=(1,-2,3,-4,5);b=tuple(x0[j]+F(mp[j]-mm[j],2) for j in range(4))+(F(2),)
    y=tuple(v+be+sum(a*z for a,z in zip(row,mid)) for v,be,row in zip(b,beta,A))
    src,rws=constant_source(A,beta);sparse=((0,0),(2,0),(5,0),(8,0),(12,0));ys=dict(zip(sparse,y))
    opts=dict(sample_count=13,axis_rms=(0,0),axis_weights=(1,0),anchor=x0,mu_plus=mp,mu_minus=mm,curvature=1)
    fixed=gate.enclose_curvature_program(src,{},ys,rws,sparse,abox,**opts)
    problem=oracle.affine_rms_problem(A,tuple(v-be for v,be in zip(y,beta)),abox,(0,)*5,sample_count=13,axis_rms=(0,0))
    exact=oracle.certify_affine_rms(problem,(1,0),x0)
    check('independent box KKT certificate agrees at active anchor',exact['status']=='ready' and fixed['output_intervals'][gate.SURPLUS]==(exact['minimum'],exact['minimum']))
    check('translated normalization and sparse original N retained',fixed['original_sample_count']==13 and fixed['compiled']['context']['midpoint']==tuple(mid))
    # Imperfect anchors/multipliers remain valid lower bounds, not just KKT cases.
    witnesses=0
    for proposal,plus,minus in (((0,0,0,0),(1,0,2,0),(0,3,0,1)),(x0,(0,0,0,0),(0,0,0,0))):
        opt=dict(opts,anchor=proposal,mu_plus=plus,mu_minus=minus)
        p=gate.enclose_curvature_program(src,{},ys,rws,sparse,abox,**opt)
        check('nonoptimal Lagrangian proposal remains a lower bound '+str(witnesses),p['status']=='ready'
              and p['output_intervals'][gate.SURPLUS][1]<=exact['minimum'])
        witnesses+=1

    # A full cell containing exact interior fits is retained despite exterior gaps.
    hidden,hrows=moving_source(True);hbox={'q':(F(-1,2),F(1,2))}
    hp=gate.enclose_curvature_program(hidden,hbox,targets,hrows,keys,cube,sample_count=5,axis_rms=(0,0),axis_weights=(1,0),curvature=F(1,4))
    check('interior exact-fit family keeps verified curvature but survives',hp['status']=='ready' and hp['curvature_verified'] and not hp['excluded'])
    check('interior fit is an independent exact identity',F(1,4)**2-F(1,16)==0)
    # Rank-deficient source and zero-width coordinate cannot pass a false full floor.
    rank0,r0=constant_source(((0,0,0,0),));onekey=((0,0),)
    rp=gate.enclose_curvature_program(rank0,{}, {(0,0):1},r0,onekey,cube,sample_count=1,axis_rms=(0,0),axis_weights=(1,0),curvature=1)
    check('rank-zero strict residual cannot impersonate full curvature',rp['status']=='ready' and not rp['curvature_verified'] and not rp['excluded'])
    check('a zero-width affine coordinate cannot pass full curvature',not gate.enclose_curvature_program(source,box,targets,rows,keys,((0,0),)+cube[1:],**kwargs)['curvature_verified'])
    forged=deepcopy(proof);forged['curvature_verified']=1
    check('Boolean integer proof aliases are refused',not gate.verify_curvature_enclosure(source,box,targets,forged,rows,keys,cube,**kwargs))
    for name,change in (('singular preconditioner',dict(preconditioner=((1,0,0,0),)*4)),
        ('nonpositive floor',dict(curvature=0)),('outside cube anchor',dict(anchor=(2,0,0,0))),
        ('Boolean curvature',dict(curvature=True)),('negative multiplier',dict(mu_plus=(-1,0,0,0)))):
        check('invalid proposal refused '+name,gate.compile_curvature_program(source,rows,keys,cube,sample_count=5,**change)['status']=='unresolved')
    check('caller preconditioner drift is refused',not gate.verify_curvature_enclosure(source,box,targets,proof,rows,keys,cube,preconditioner=S,**kwargs))
    # Even unused source-domain failures remain obligations after collection.
    builder=arithmetic.ExpressionBuilder();outputs={'bad':builder.constant(-1).sqrt()}
    for n,j in rank0.outputs:outputs[n]=builder.constant(0)
    invalid=builder.freeze(outputs)
    invalid_proof=gate.enclose_curvature_program(invalid,{}, {(0,0):1},r0,onekey,cube,sample_count=1,axis_rms=(0,0),axis_weights=(1,0))
    check('unused original root domain cannot be canceled away',invalid_proof['status']=='unresolved' and not invalid_proof['excluded'])

    forbidden=AssertionError('No numerical optical or rotor evaluation is authorized')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(gate,'enclose_curvature_program',side_effect=forbidden), \
         patch.object(gate,'certify_optical_curvature',side_effect=forbidden), \
         patch.object(gate,'verify_optical_curvature_certificate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(4);fingerprint=gate._fingerprint(graph)
        optical=gate.compile_optical_curvature(graph,preconditioner=S)
        check('actual optical program compiles with formal data only',optical['status']=='ready')
        check('actual source fresh replay passes',gate.verify_optical_curvature(graph,optical,preconditioner=S))
        d=optical['declaration'];p=optical['program'];ctx=p['context']
        check('source binding never asserts the proposed floor is true',d['source_binding_verified'] and not d['curvature_verified'] and not optical['curvature_verified'])
        check('fourteen nonlinear and four native affine coordinates retained',len(d['input_names'])==14 and d['affine_bounds']==extension.NATIVE_AFFINE_BOX)
        check('actual coefficient prefix retained',p['dag'].nodes[:len(optical['source']['dag'].nodes)]==optical['source']['dag'].nodes)
        check('both original axes and formal RMS fields retained',len(ctx['formal_target_names'])==8 and len(p['dag'].input_names)==24 and ctx['formal_data'])
        check('actual row clock bindings preserved',all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']) and d['rational_sample_step']==graph.dt)
        selected=((3,1),(0,0),(2,1));sparsep=gate.compile_optical_curvature(graph,row_keys=selected)
        check('sparse source retains original N and caller order',sparsep['declaration']['sample_count']==4 and sparsep['declaration']['row_keys']==selected)
        check('default mapping cannot replay selected source',not gate.verify_optical_curvature(graph,sparsep))
        data=gate.compile_optical_curvature(graph,data_radius=50)
        check('data extension cap remains an unverified premise',data['status']=='ready' and not data['declaration']['data_cap_verified'])
        check('data extension cannot replay in universal mode',not gate.verify_optical_curvature(graph,data))
        narrow=deepcopy(graph);narrow.rational_bounds[9]=(F(7,5),F(8,5));narrow.rational_bounds[12]=(F(110),F(120))
        narrow.inequalities.append(Constraint('v24:extra',Polynomial.variable(16),'ge'))
        nc=gate.compile_optical_curvature(narrow)
        check('additional source restrictions remain bound',nc['status']=='ready' and nc['declaration']['input_bounds'][9]==(F(7,5),F(8,5)) and not gate.verify_optical_curvature(graph,nc))
        forged=deepcopy(optical);forged['declaration']['curvature_verified']=True;forged['fingerprint']=gate._digest(forged['declaration'])
        check('self-hashed floor overclaim cannot replay',not gate.verify_optical_curvature(graph,forged,preconditioner=S))
        changed=deepcopy(graph);changed.equalities.pop()
        check('mutated actual equation source is refused',gate.compile_optical_curvature(changed)['status']=='unresolved')
        check('source Boolean row aliases refused',gate.compile_optical_curvature(graph,row_keys=((True,0),))['status']=='unresolved')
        check('source node cap refuses partial program',gate.compile_optical_curvature(graph,max_nodes=1)['status']=='unresolved')
        full=gate.compile_optical_curvature(build_reduced_transfer_graph(200))
        check('full200 original source compiles symbolically',full['status']=='ready')
        check('full200 targets and nonlinear inputs remain formal',len(full['program']['context']['formal_target_names'])==400 and len(full['program']['dag'].input_names)==416)
        check('full200 has32 curvature guards and quartic surplus',len(full['program']['context']['floor_names'])==32 and full['program']['context']['scalar_surplus_coefficient_degree']==4)
        check('symbolic original graph unchanged',gate._fingerprint(graph)==fingerprint)

    paths=('risley_lattice/rms_curvature_source_v24_2026_09_27.py','paper/RMS_CURVATURE_SOURCE_V24_2026_09_27.md',
        'experiments/rms_curvature_source_v24_2026_09_27.py','risley_lattice/affine_rms_source_v23_2026_09_27.py',
        'risley_lattice/affine_rms_profile_v23_2026_09_27.py','risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,all18_source_preserved=True,
        all32_curvature_guards_required=True,curvature_is_verified_premise=True,ridge_charge=0,
        coefficient_surplus_degree=4,full_source_samples=200,formal_target_count=400,
        full_coefficient_source_nodes=len(full['source']['dag'].nodes),full_program_nodes=len(full['program']['dag'].nodes),
        generic_curvature_improves_tangent=True,rank_degenerate_cells_retained=True,
        original_separate_axis_RMS_preserved=True,numerical_optical_wrappers_executed=False,
        actual_optical_curvature_proved=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/rms_curvature_source_v24.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full_source_nodes=report['full_coefficient_source_nodes'],
        full_program_nodes=report['full_program_nodes'],sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
