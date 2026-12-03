"""Generic exact moving-dual controls and optical symbolic construction only."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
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
from risley_lattice import rms_tangent_v24_2026_09_27 as k
from risley_lattice import affine_rms_profile_v23_2026_09_27 as oracle
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def rotating(hidden=False,bad=False):
    b=k.ar.ExpressionBuilder();q=b.input('q');zero=b.constant(0)
    u=1-q.square();v=2*q;factor=q if hidden else b.constant(1)
    out={'b0':-u*factor,'b1':-v*factor,'c0':-v,'c1':u,'z':zero}
    if bad:out['unused-domain']=b.constant(-1).sqrt()
    return b.freeze(out),(('b0',('c0','z','z','z')),('b1',('c1','z','z','z')))


def constants(matrix,beta):
    b=k.ar.ExpressionBuilder();out={};rows=[]
    for i,(row,offset) in enumerate(zip(matrix,beta)):
        bn='b'+str(i);names=tuple('c'+str(i)+':'+str(j) for j in range(4));out[bn]=b.constant(offset)
        out.update((n,b.constant(v)) for n,v in zip(names,row));rows.append((bn,names))
    return b.freeze(out),tuple(rows)


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    source,rows=rotating();keys=((0,0),(1,0));box=((-1,1),)*4;targets={keys[0]:0,keys[1]:0}
    inputs={'q':(F(-1),F(1))};kw=dict(sample_count=2,axis_rms=(F(1,4),0),axis_weights=(1,0))
    proof=k.enclose_tangent_program(source,inputs,targets,rows,keys,box,**kw)
    grouped=k.enclose_tangent_program(source,inputs,targets,rows,keys,box,max_terms=0,**kw)
    check('moving-normal whole-cell generic certificate excludes',proof['status']=='ready' and proof['excluded'])
    check('collected exact gap7/8 without ridge or inverse',proof['surplus_interval']==(F(7,8),F(31,8)))
    check('grouped interval loses correlation and does not exclude',grouped['status']=='ready' and not grouped['excluded'])
    q,x=sp.symbols('q x');C=sp.Matrix([-2*q,1-q*q]);b=sp.Matrix([1-q*q,2*q]);r=C*x-b
    check('nontrivial affine-line residual squared factorization',sp.expand((r.T*r)[0]-(1+q*q)**2*(1+x*x))==0)
    check('moving normal orthogonality is an exact identity',sp.expand((C.T*b)[0])==0)
    left=tuple(r.subs({q:-1,x:0}));right=tuple(r.subs({q:1,x:0}))
    check('opposite nonzero family members give exact convex-hull zero certificate',left==(0,2) and right==(0,-2) and all(a+b==0 for a,b in zip(left,right)))
    lam0,lam1=sp.symbols('lambda0 lambda1');u=sp.Matrix([lam0,lam1])
    check('any fixed row linear functional has opposite endpoint values',sp.expand((u.T*sp.Matrix(left))[0]+(u.T*sp.Matrix(right))[0])==0)
    check('gradient collected before opaque absolute value',all(proof['evaluation']['output_intervals'][n]==(0,0) for n in k.COLLECTED_GRADIENT))
    check('fresh whole-cell replay passes',k.verify_tangent_enclosure(source,inputs,targets,proof,rows,keys,box,**kw))
    check('original source prefix retained after collection',proof['compiled']['dag'].nodes[:len(source.nodes)]==source.nodes)
    check('collection resource failure preserves sound grouped fallback',k.enclose_tangent_program(source,inputs,targets,rows,keys,box,max_polynomial_operations=0,**kw)['status']=='ready')
    check('zero arithmetic cap yields unresolved',k.enclose_tangent_program(source,inputs,targets,rows,keys,box,max_operations=0,**kw)['status']=='unresolved')
    hidden,hrows=rotating(True)
    hp=lambda a:k.enclose_tangent_program(hidden,{'q':a},targets,hrows,keys,box,**kw)
    check('hidden-fit example has two excluding endpoints',hp(F(-1))['excluded'] and hp(F(1))['excluded'])
    check('hidden interior exact fit survives whole box',hp(inputs['q'])['status']=='ready' and not hp(inputs['q'])['excluded'])
    check('hidden fit is exactly q0 x0',sp.simplify((C*x-q*b).subs({q:0,x:0}))==sp.zeros(2,1))
    bad,brows=rotating(bad=True)
    check('unused original root domain survives all cancellation',k.enclose_tangent_program(bad,inputs,targets,brows,keys,box,**kw)['status']=='unresolved')
    # Independent formula test at arbitrary, not necessarily optimal anchors.
    matrix=((1,2,-1,0),(2,1,1,-1),(-1,0,2,1),(1,-1,0,2),(2,0,1,1))
    beta=(1,F(1,2),-2,F(1,3),F(-1,5));rhs=(3,-1,2,1,-2)
    bounds=((-3,1),(2,4),(-1,2),(0,0));ids=((3,1),(0,0),(1,1),(4,0),(2,1))
    weights=(F(3,8),F(5,8));etas=(F(1,9),F(1,7));N=5
    ds,drows=constants(matrix,beta);data=dict(zip(ids,rhs));normrhs=tuple(F(y)-F(b) for y,b in zip(rhs,beta))
    problem=oracle.affine_rms_problem(matrix,normrhs,bounds,tuple(a for _,a in ids),sample_count=N,axis_rms=etas)
    dd=oracle.quadratic_data(problem,weights);G=sp.Matrix(dd['gram']);h=sp.Matrix(dd['linear']);c=dd['constant']
    anchors=((F(0),)*4,(F(1),F(-1),F(1,2),F(0)),(F(-1,3),F(2,5),F(-1),F(1)))
    probes=0
    for anchor in anchors:
        xx=sp.Matrix(anchor);gradient=2*(G*xx-h)
        lower=F(c-(xx.T*G*xx)[0]-sum(abs(a) for a in gradient));budget=dd['weighted_noise_budget']
        cp=k.enclose_tangent_program(ds,{},data,drows,ids,bounds,sample_count=N,axis_rms=etas,
            axis_weights=weights,anchor=anchor,bits=192)
        assert cp['status']=='ready' and cp['surplus_interval'][0]<=lower-budget<=cp['surplus_interval'][1]
        assert cp['surplus_interval'][1]-cp['surplus_interval'][0]<F(1,2**140)
        for z in product((F(-1),F(0),F(1)),repeat=4):
            zz=sp.Matrix(z);val=F(c+(zz.T*G*zz)[0]-2*(h.T*zz)[0]);assert val>=lower;probes+=1
    check('three arbitrary tangent anchors agree with independent matrix formula',probes==243)
    check('243 independent cube values dominate tangent supports',probes==243)
    optimum=oracle.solve_affine_rms(problem,axis_weights=weights)['certificate']
    exact=k.enclose_tangent_program(ds,{},data,drows,ids,bounds,sample_count=N,axis_rms=etas,
        axis_weights=weights,anchor=optimum['normalized_point'],bits=192)
    lo,hi=exact['surplus_interval'];expected=optimum['minimum']-dd['weighted_noise_budget']
    check('tangent at exact box KKT optimizer attains original minimum',lo<=expected<=hi and hi-lo<F(1,2**140))
    check('all native affine coordinates retained including singleton',exact['compiled']['context']['affine_box']==tuple(tuple(map(F,p)) for p in bounds))
    zs,zrows=constants(((0,0,0,0),),(0,));zkeys=((0,1),)
    boundary=k.enclose_tangent_program(zs,{}, {zkeys[0]:1},zrows,zkeys,box,sample_count=4,axis_rms=(0,F(1,2)),axis_weights=(0,1))
    check('rankzero attained originalN RMS boundary survives exactly',boundary['status']=='ready' and boundary['surplus_interval']==(0,0) and not boundary['excluded'])
    check('zero noise exact fit survives',not k.enclose_tangent_program(zs,{}, {zkeys[0]:0},zrows,zkeys,box,sample_count=4,axis_rms=(0,0),axis_weights=(0,1))['excluded'])
    check('no division or regularization in tangent program',proof['compiled']['context']['ridge_used'] is False and proof['compiled']['context']['rank_assumption'] is False)
    changed=deepcopy(proof);changed['excluded']=1
    check('typed verdict alias rejected',not k.verify_tangent_enclosure(source,inputs,targets,changed,rows,keys,box,**kw))
    changed=deepcopy(proof);changed['compiled']['collected_polynomials']=()
    check('forged collection metadata rejected',not k.verify_tangent_enclosure(source,inputs,targets,changed,rows,keys,box,**kw))
    check('caller anchor cannot drift',not k.verify_tangent_enclosure(source,inputs,targets,proof,rows,keys,box,anchor=(1,0,0,0),**kw))
    check('caller noise cannot drift',not k.verify_tangent_enclosure(source,inputs,targets,proof,rows,keys,box,**dict(kw,axis_rms=(0,0))))
    check('caller target row cannot drift',not k.verify_tangent_enclosure(source,inputs,{keys[0]:1,keys[1]:0},proof,rows,keys,box,**kw))
    check('caller nonlinear cell cannot drift',not k.verify_tangent_enclosure(source,{'q':(F(-2),F(2))},targets,proof,rows,keys,box,**kw))
    for label,setting in (('Boolean anchor',dict(anchor=(True,0,0,0))),('outside anchor',dict(anchor=(2,0,0,0))),('unnormalized weights',dict(axis_weights=(1,1))),('negative weights',dict(axis_weights=(-1,2)))):
        check('invalid premise refused '+label,k.compile_tangent_program(source,rows,keys,box,sample_count=2,**setting)['status']=='unresolved')

    forbidden=AssertionError('Numerical optical/rotor entrypoint forbidden')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(k.ar,'evaluate_dag',side_effect=forbidden), \
         patch.object(k.ar,'verify_evaluation',side_effect=forbidden), \
         patch.object(k.old.extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(k.old.extension,'verify_evaluation',side_effect=forbidden), \
         patch.object(k.old.extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(k,'enclose_tangent_program',side_effect=forbidden), \
         patch.object(k,'certify_optical_tangent',side_effect=forbidden), \
         patch.object(k,'verify_optical_tangent_certificate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(4);before=k.old._fingerprint(graph);selected=((3,1),(0,0),(2,1))
        opt=dict(row_keys=selected,axis_weights=(F(1,3),F(2,3)),anchor=(F(1,2),0,F(-1,3),0),max_polynomial_operations=5000)
        actual=k.compile_optical_tangent(graph,**opt)
        check('actual sparse source compiles with formal targets only',actual['status']=='ready')
        d=actual['declaration'];prog=actual['program']
        check('all14 nonlinear and4 affine unknowns remain',len(d['input_names'])==14 and len(d['affine_bounds'])==4 and d['all18_parameters_retained'] is True)
        check('actual row ownership clock and caller order retained',d['row_keys']==selected and d['rational_sample_step']==graph.dt and all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        check('three symbolic data plus two RMS inputs are uninstantiated',len(prog['dag'].input_names)==19 and len(d['formal_target_names'])==3)
        check('source prefix domains preserved',prog['dag'].nodes[:len(actual['source']['dag'].nodes)]==actual['source']['dag'].nodes)
        check('actual source replays with exact anchor and row choices',k.verify_optical_tangent(graph,actual,**{n:v for n,v in opt.items() if n!='max_polynomial_operations'}))
        check('source anchor drift refused',not k.verify_optical_tangent(graph,actual,row_keys=selected,axis_weights=opt['axis_weights']))
        changed=deepcopy(actual);changed['declaration']['source_binding_verified']=1
        check('typed optical metadata alias refused',not k.verify_optical_tangent(graph,changed,**{n:v for n,v in opt.items() if n!='max_polynomial_operations'}))
        narrow=deepcopy(graph);narrow.rational_bounds[9]=(F(7,5),F(3,2));narrow.inequalities.append(Constraint('v24:extra',Polynomial.variable(16),'ge'))
        nc=k.compile_optical_tangent(narrow,**opt)
        check('source glass narrowing and extra constraints remain bound',nc['status']=='ready' and nc['declaration']['input_bounds'][9]==(F(7,5),F(3,2)) and nc['declaration']['source_fingerprint']!=d['source_fingerprint'])
        check('narrow source cannot attach to broader graph',not k.verify_optical_tangent(graph,nc,**{n:v for n,v in opt.items() if n!='max_polynomial_operations'}))
        bounded=k.compile_optical_tangent(graph,data_radius=40,**opt)
        check('data extension premise stays unverified without observations',bounded['status']=='ready' and bounded['declaration']['data_cap_verified'] is False)
        check('data extension cannot masquerade as universal source',not k.verify_optical_tangent(graph,bounded,**{n:v for n,v in opt.items() if n!='max_polynomial_operations'}))
        changed=deepcopy(graph);changed.equalities.pop()
        check('missing original source equation refused',k.compile_optical_tangent(changed,**opt)['status']=='unresolved')
        check('symbolic cap leaves unresolved source',k.compile_optical_tangent(graph,max_nodes=1)['status']=='unresolved')
        full=k.compile_optical_tangent(build_reduced_transfer_graph(200),max_polynomial_operations=5000)
        check('full200 source compiles symbolically with no optical data',full['status']=='ready' and len(full['declaration']['formal_target_names'])==400 and len(full['program']['dag'].input_names)==416)
        check('source graph remains unchanged',k.old._fingerprint(graph)==before)
    paths=('risley_lattice/rms_tangent_v24_2026_09_27.py','paper/RMS_TANGENT_V24_2026_09_27.md','experiments/rms_tangent_v24_2026_09_27.py',
        'risley_lattice/affine_rms_source_v23_2026_09_27.py','risley_lattice/affine_rms_profile_v23_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py','paper/AFFINE_RMS_SOURCE_V23_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_cube_probes=probes,
        moving_dual_nonconvex_generic_family_excluded=True,fixed_row_dual_obstruction_exact_convex_hull=True,
        hidden_interior_generic_fit_retained=True,fixed_coefficient_family_complete=True,
        one_fixed_anchor_uniformly_complete=False,ridge_used=False,rank_assumption=False,
        source_binding_verified=False,full200_symbolic_source_nodes=len(full['source']['dag'].nodes),
        full200_tangent_nodes=len(full['program']['dag'].nodes),full200_formal_targets=400,
        full200_collection_status=full['program']['collection_status'],all18_source_retained=True,
        numerical_optical_wrappers_executed=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/rms_tangent_v24.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),full200_nodes=report['full200_tangent_nodes'],sha256=sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
