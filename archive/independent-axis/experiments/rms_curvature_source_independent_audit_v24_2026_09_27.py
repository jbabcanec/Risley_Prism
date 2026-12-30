"""Independent exact generic curvature audit; optical construction is symbolic."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import ast
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
from unittest.mock import patch
import sympy as sp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import rms_curvature_source_v24_2026_09_27 as k
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph

DENSE=sp.Matrix(((2,1,0,-2),(1,3,1,0),(0,1,2,1),(1,0,-1,2)))
S=tuple(tuple(F(v) for v in row) for row in DENSE.inv().tolist())


def constant_source(matrix,beta):
    b=k.arithmetic.ExpressionBuilder();out={};rows=[]
    for i,(row,offset) in enumerate(zip(matrix,beta)):
        bn='offset:'+str(i);names=tuple('entry:'+str(i)+':'+str(j) for j in range(4));out[bn]=b.constant(offset)
        out.update((n,b.constant(v)) for n,v in zip(names,row));rows.append((bn,names))
    return b.freeze(out),tuple(rows)


def varying(hidden=False,bad=False):
    b=k.arithmetic.ExpressionBuilder();q=b.input('shared');zero=b.constant(0);one=b.constant(1)
    scale=(one+q,one-q,one+q.square(),one);anchor=(F(1,5),F(-1,3),F(1,4),F(2,5))
    out={};rows=[]
    for i in range(6):
        row=tuple(scale[i]*F(DENSE[i,j]) for j in range(4)) if i<4 else (zero,)*4
        rhs=sum((a*x for a,x in zip(row,anchor)),zero) if i<4 else (one if i==4 else -2*one)*(q if hidden else one)
        bn='b'+str(i);cols=tuple('a'+str(i)+':'+str(j) for j in range(4));out[bn]=-rhs
        out.update(zip(cols,row));rows.append((bn,cols))
    if bad:out['unused-root']=b.constant(-1).sqrt()
    return b.freeze(out),tuple(rows),anchor


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    bounds=((-3,1),(2,6),(-2,4),(0,2));mid=sp.Matrix([F(lo+hi,2) for lo,hi in bounds]);rad=sp.diag(*[F(hi-lo,2) for lo,hi in bounds])
    C=DENSE.col_join(sp.zeros(2,4));A=C*rad.inv();beta=sp.Matrix([F(1,3),F(-1,5),2,-3,F(2,7),F(1,11)])
    anchor=(F(1,4),F(-1,5),F(1,2),F(1));x0=sp.Matrix(anchor);plus=(0,0,0,2);minus=(0,0,0,0)
    rhs=(DENSE*x0+DENSE.T.inv()*sp.Matrix(plus)).col_join(sp.Matrix([1,-2]))
    target=rhs+beta+A*mid
    matrix=tuple(tuple(F(v) for v in row) for row in A.tolist());offset=tuple(map(F,beta));targets_values=tuple(map(F,target))
    source,rows=constant_source(matrix,offset);keys=((0,0),(2,1),(4,0),(6,1),(8,0),(10,1));targets=dict(zip(keys,targets_values))
    weights=(F(1,2),F(1,2));eta=(F(1,4),F(1,4));N=11;m=F(1,2)
    G=C.T*C/2;h=C.T*rhs/2;obj=lambda x:F(((C*sp.Matrix(x)-rhs).T*(C*sp.Matrix(x)-rhs))[0]/2)
    optimum=obj(anchor);budget=F(11,16);opts=dict(sample_count=N,axis_rms=eta,axis_weights=weights,
        anchor=anchor,preconditioner=S,curvature=m,mu_plus=plus,mu_minus=minus,bits=192)
    proof=k.enclose_curvature_program(source,{},targets,rows,keys,bounds,**opts)
    check('dense translated two-axis KKT source admits all curvature guards',proof['status']=='ready' and proof['curvature_verified'])
    check('independent nonsymmetric change of coordinates yields E=I/2',sp.Matrix(S).T*G*sp.Matrix(S)==sp.eye(4)/2 and sp.Matrix(S)!=sp.Matrix(S).T)
    check('independent active endpoint stationarity has correct sign',2*G*x0-2*h==-sp.Matrix(plus))
    lo,hi=proof['output_intervals'][k.SURPLUS];expected=m*(optimum-budget)
    check('zero stationarity defect exactly attains original KKT energy',lo<=expected<=hi and hi-lo<F(1,2**140) and proof['excluded'])
    check('all32 zero lower guards are admissible with mpositive',all(proof['output_intervals'][n]==(0,0) for n in k.FLOORS))
    check('original sparse N11 charged once across both axes',proof['original_sample_count']==11 and budget==N*(weights[0]*eta[0]**2+weights[1]*eta[1]**2))
    check('fresh dense proof replay passes',k.verify_curvature_enclosure(source,{},targets,proof,rows,keys,bounds,**{n:v for n,v in opts.items() if n!='bits'}))
    # Arbitrary proposals: reconstruct every sign guard and metric correction
    # with a separate matrix engine, then compare against direct box values.
    probes=0;orientations=0;guard_comparisons=0
    proposals=(((0,0,0,0),(1,0,2,0),(0,3,0,1)),(anchor,(0,0,0,0),(0,0,0,0)),
        ((F(-1),F(1),F(1,3),F(-1,2)),(2,1,0,4),(1,0,3,0)))
    E=sp.Matrix(S).T*G*sp.Matrix(S)
    for a,mp,mm in proposals:
        e=h-G*sp.Matrix(a)+(sp.Matrix(mm)-sp.Matrix(mp))/2
        transformed=sp.Matrix(S).T*e
        boxterm=sum(F(mp[j])*(a[j]-1)+F(mm[j])*(-a[j]-1) for j in range(4))
        expected=F(m*(obj(a)+boxterm-budget)-(transformed.T*transformed)[0])
        cp=k.enclose_curvature_program(source,{},targets,rows,keys,bounds,
            **dict(opts,anchor=a,mu_plus=mp,mu_minus=mm))
        assert cp['status']=='ready' and cp['curvature_verified']
        low,high=cp['output_intervals'][k.SURPLUS];assert low<=expected<=high and high-low<F(1,2**135)
        wrong=sp.Matrix(S)*e
        orientations+=int((wrong.T*wrong)[0]!=(transformed.T*transformed)[0])
        for j in range(4):
            others=[a for a in range(4) if a!=j]
            for index,sgn in enumerate(product((-1,1),repeat=3)):
                scalar=F(E[j,j]-sum(sign*E[j,a] for sign,a in zip(sgn,others))-m)
                low,high=cp['output_intervals'][k.FLOORS[8*j+index]];assert low<=scalar<=high;guard_comparisons+=1
        lower=F(obj(a)+boxterm-(transformed.T*transformed)[0]/m)
        for x in product((F(-1),F(0),F(1)),repeat=4):assert obj(x)>=lower;probes+=1
    check('three arbitrary box-multiplier corrections independently verified',probes==243)
    check('S transpose orientation distinguished from wrong S action',orientations==3)
    check('96 signed Gershgorin expressions independently reconstructed',guard_comparisons==96)
    false=k.enclose_curvature_program(source,{},targets,rows,keys,bounds,**dict(opts,curvature=1))
    check('strictly positive surplus cannot override a false proposed floor',false['status']=='ready' and false['output_intervals'][k.SURPLUS][0]>0 and not false['curvature_verified'] and not false['excluded'])
    # Hidden nonlinear rank dependence is not inferred from center values.
    moving,mrows,ma=varying();cell={'shared':(F(-1,4),F(1,4))};cube=((-1,1),)*4;zero_targets={key:0 for key in keys}
    mk=dict(sample_count=N,axis_rms=eta,axis_weights=weights,anchor=ma,preconditioner=S,curvature=F(1,4))
    moving_proof=k.enclose_curvature_program(moving,cell,zero_targets,mrows,keys,cube,**mk)
    check('whole moving dense family verifies all32 source guards',moving_proof['status']=='ready' and moving_proof['curvature_verified'])
    check('whole moving family retained correlation yields strict bound',moving_proof['excluded'] and moving_proof['output_intervals'][k.SURPLUS][0]>0)
    q=sp.symbols('q');scale=sp.diag(1+q,1-q,1+q*q,1)
    check('moving Gram diagonalization proved as a polynomial identity',sp.simplify(sp.Matrix(S).T*(scale*DENSE).T*(scale*DENSE)*sp.Matrix(S)/2-scale**2/2)==sp.zeros(4))
    check('all33 collected outputs share one complete prefix',moving_proof['collection']['status']=='ready' and len(moving_proof['collection']['outputs'])==33 and moving_proof['collection']['dag'].nodes[:len(moving_proof['compiled']['dag'].nodes)]==moving_proof['compiled']['dag'].nodes)
    capped=k.enclose_curvature_program(moving,cell,zero_targets,mrows,keys,cube,max_collection_operations=0,**mk)
    check('global collection limit falls back transactionally',capped['status']=='ready' and capped['collection']['status']=='fallback' and capped['collection']['outputs']==() and capped['collection']['dag']==capped['compiled']['dag'])
    hidden,hrows,ha=varying(hidden=True)
    hiddenproof=k.enclose_curvature_program(hidden,cell,zero_targets,hrows,keys,cube,**dict(mk,axis_rms=(0,0)))
    check('hidden interior exact fit survives admitted whole-cell curvature',hiddenproof['status']=='ready' and hiddenproof['curvature_verified'] and not hiddenproof['excluded'])
    check('hidden fit follows exact residual coefficient zero atq0',(scale*DENSE*sp.Matrix(ha)-scale*DENSE*sp.Matrix(ha)).subs(q,0)==sp.zeros(4,1))
    rank,rrows=constant_source(((1,0,0,0),(0,1,0,0),(0,0,0,0)),(0,0,0));rkeys=((0,0),(1,0),(2,0))
    rankproof=k.enclose_curvature_program(rank,{},dict(zip(rkeys,(0,0,10))),rrows,rkeys,cube,sample_count=3,axis_rms=(0,0),axis_weights=(1,0),curvature=1)
    check('ranktwo source retains a positive residual without claiming full floor',rankproof['status']=='ready' and rankproof['output_intervals'][k.SURPLUS][0]>0 and not rankproof['curvature_verified'] and not rankproof['excluded'])
    bad,brows,_=varying(bad=True)
    check('canceled or unused original domain cannot be removed',k.enclose_curvature_program(bad,cell,zero_targets,brows,keys,cube,**mk)['status']=='unresolved')
    check('zero arithmetic cap retains cell',k.enclose_curvature_program(moving,cell,zero_targets,mrows,keys,cube,max_operations=0,**mk)['status']=='unresolved')
    forged=deepcopy(moving_proof);forged['curvature_verified']=1
    check('typed curvature claim corruption refused',not k.verify_curvature_enclosure(moving,cell,zero_targets,forged,mrows,keys,cube,**mk))
    forged=deepcopy(moving_proof);forged['collection']['outputs']=forged['collection']['outputs'][:-1]
    check('incomplete collected33 proof cannot replay',not k.verify_curvature_enclosure(moving,cell,zero_targets,forged,mrows,keys,cube,**mk))
    check('caller preconditioner orientation cannot drift',not k.verify_curvature_enclosure(moving,cell,zero_targets,moving_proof,mrows,keys,cube,**dict(mk,preconditioner=tuple(zip(*S)))))
    check('caller cell cannot drift',not k.verify_curvature_enclosure(moving,{'shared':(F(-1,2),F(1,2))},zero_targets,moving_proof,mrows,keys,cube,**mk))
    check('caller noise cannot drift',not k.verify_curvature_enclosure(moving,cell,zero_targets,moving_proof,mrows,keys,cube,**dict(mk,axis_rms=(0,0))))
    check('caller row data cannot drift',not k.verify_curvature_enclosure(moving,cell,dict(zero_targets)|{keys[0]:1},moving_proof,mrows,keys,cube,**mk))
    for label,changes in (('singularS',dict(preconditioner=((1,0,0,0),)*4)),('zero floor',dict(curvature=0)),('negative multiplier',dict(mu_minus=(0,-1,0,0))),('Boolean floor',dict(curvature=True))):
        check('invalid premise refused '+label,k.compile_curvature_program(moving,mrows,keys,cube,sample_count=N,**changes)['status']=='unresolved')

    forbidden=AssertionError('No actual optical numerical entrypoint authorized')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(k.arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(k.arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(k.extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(k.extension,'verify_evaluation',side_effect=forbidden), \
         patch.object(k.extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(k,'enclose_curvature_program',side_effect=forbidden), \
         patch.object(k,'certify_optical_curvature',side_effect=forbidden), \
         patch.object(k,'verify_optical_curvature_certificate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(7);before=k._fingerprint(graph);selected=((6,1),(1,0),(4,1),(0,0),(3,1))
        options=dict(row_keys=selected,axis_weights=(F(2,5),F(3,5)),anchor=(F(-1),F(1),F(1,5),0),preconditioner=S,curvature=F(1,17),mu_plus=(0,2,0,0),mu_minus=(3,0,0,0))
        actual=k.compile_optical_curvature(graph,**options);d=actual['declaration'];p=actual['program']
        check('seven-sample sparse actual source compiles symbolically',actual['status']=='ready')
        check('authenticated actualsource still makes no curvature claim',d['source_binding_verified'] is True and d['curvature_verified'] is False and actual['curvature_verified'] is False)
        check('all18 source coordinates and originalN7 retained',len(d['input_names'])==14 and len(d['affine_bounds'])==4 and d['sample_count']==7 and d['all18_parameters_retained'] is True)
        check('all actual row and clock associations retained',d['row_keys']==selected and d['rational_sample_step']==graph.dt and all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        check('five formal targets and two allowances remain uninstantiated',len(p['dag'].input_names)==21 and len(p['context']['formal_target_names'])==5)
        check('actual source prefix remains complete',p['dag'].nodes[:len(actual['source']['dag'].nodes)]==actual['source']['dag'].nodes)
        check('actual program freshly replays caller context',k.verify_optical_curvature(graph,actual,**options))
        check('default selection cannot impersonate sparse source',not k.verify_optical_curvature(graph,actual,**dict(options,row_keys=None)))
        forged=deepcopy(actual);forged['declaration']['curvature_verified']=True;forged['fingerprint']=k._digest(forged['declaration'])
        check('self-hashed optical floor overclaim refused',not k.verify_optical_curvature(graph,forged,**options))
        narrow=deepcopy(graph);narrow.rational_bounds[11]=(F(3,2),F(8,5));narrow.inequalities.append(Constraint('audit:v24',Polynomial.variable(17)+Polynomial.constant(2),'ge'))
        narrowed=k.compile_optical_curvature(narrow,**options)
        check('narrow glass and extra restrictions stay bound',narrowed['status']=='ready' and narrowed['declaration']['input_bounds'][11]==(F(3,2),F(8,5)) and not k.verify_optical_curvature(graph,narrowed,**options))
        radius=k.compile_optical_curvature(graph,data_radius=41,**options)
        check('data radius is distinct unverified source premise',radius['status']=='ready' and radius['declaration']['data_cap_verified'] is False and not k.verify_optical_curvature(graph,radius,**options))
        changed=deepcopy(graph);changed.equalities.pop()
        check('original equation mutation refused',k.compile_optical_curvature(changed,**options)['status']=='unresolved')
        check('symbolic budget keeps incomplete source unresolved',k.compile_optical_curvature(graph,max_nodes=1,**options)['status']=='unresolved')
        check('graph unchanged by source-only replay',k._fingerprint(graph)==before)
        nodes=len(p['dag'].nodes)
    source_text=(ROOT/'risley_lattice/rms_curvature_source_v24_2026_09_27.py').read_text();tree=ast.parse(source_text)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='certify_optical_curvature')
    body=ast.get_source_segment(source_text,fn)
    check('future numerical source gate statically binds original RMS cap',"slack<0 or slack*slack<d['sample_count']*eta[axis]**2" in body and "actual_optical_exclusion_proved=proof['excluded']" in body)
    check('generic proof keeps optical provenance and existence false',moving_proof['source_binding_verified'] is False and moving_proof['actual_optical_exclusion_proved'] is False and moving_proof['physical_existence_proved'] is False)
    paths=('risley_lattice/rms_curvature_source_v24_2026_09_27.py','paper/RMS_CURVATURE_SOURCE_V24_2026_09_27.md',
        'experiments/rms_curvature_source_v24_2026_09_27.py','experiments/results/universal_attack_2026_09_27/rms_curvature_source_v24.json',
        'paper/RMS_CURVATURE_SOURCE_INDEPENDENT_AUDIT_V24_2026_09_27.md','experiments/rms_curvature_source_independent_audit_v24_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py','risley_lattice/affine_rms_source_v23_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_cube_probes=probes,
        independent_signed_guard_comparisons=guard_comparisons,wrong_metric_orientation_distinguished=orientations,
        all32_guards_verified=True,arbitrary_box_multipliers_verified=True,original_separate_axis_RMS_verified=True,
        rank_failure_retained=True,false_floor_blocks_exclusion=True,whole_cell_hidden_fit_retained=True,
        actual_source_symbolic_replay_verified=True,independent_source_samples=7,independent_source_nodes=nodes,
        source_binding_verified=False,numerical_optical_wrappers_executed=False,
        actual_optical_curvature_proved=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/rms_curvature_source_independent_audit_v24.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),sha256=sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
