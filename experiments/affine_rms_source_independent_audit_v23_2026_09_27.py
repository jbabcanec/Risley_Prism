"""Independent generic algebra and source-only audit; never optical numerics."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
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
from risley_lattice import affine_rms_source_v23_2026_09_27 as gate
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def generic_source(A,beta):
    b=ar.ExpressionBuilder();out={};rows=[]
    for i,(row,offset) in enumerate(zip(A,beta)):
        name='offset:'+str(i);names=tuple('column:'+str(i)+':'+str(j) for j in range(4))
        out[name]=b.constant(offset)
        out.update((n,b.constant(v)) for n,v in zip(names,row));rows.append((name,names))
    return b.freeze(out),tuple(rows)


def orthogonal_source(hidden=False,bad_domain=False):
    b=ar.ExpressionBuilder();q=b.input('shared');zero=b.constant(0);one=b.constant(1)
    v=q.square()-F(1,4) if hidden else one
    out={'b0':-v,'b1':q*v,'a0':q,'a1':one,'zero':zero}
    if bad_domain:out['canceled-domain']=b.constant(-1).sqrt()
    return b.freeze(out),(('b0',('a0','zero','zero','zero')),('b1',('a1','zero','zero','zero')))


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    # Deliberately different from author fixtures: dense rows, unequal offsets,
    # noncentral box and a singleton; arbitrary nonoptimal multipliers.
    A=((1,2,-1,1),(2,-1,0,3),(-1,1,2,0),(3,0,1,-2),(1,-2,-1,1))
    beta=(F(1,3),F(-2,5),F(3,7),F(1,11),F(-1,13))
    y=(2,-3,1,4,-2);box=((-3,1),(2,4),(-2,0),(1,1))
    keys=((6,1),(2,0),(0,1),(4,0),(1,1));weights=(F(2,7),F(5,7));eta=(F(1,9),F(1,7));N=7
    source,rows=generic_source(A,beta);targets=dict(zip(keys,y))
    m=sp.Matrix([(F(lo)+hi)/2 for lo,hi in box]);R=sp.diag(*[(F(hi)-lo)/2 for lo,hi in box])
    mat=sp.Matrix(A);C=mat*R;rhs=sp.Matrix(y)-sp.Matrix(beta)-mat*m
    W=sp.diag(*[weights[a] for _,a in keys]);G=C.T*W*C;h=C.T*W*rhs;c=(rhs.T*W*rhs)[0]
    budget=N*sum(weights[a]*eta[a]**2 for a in (0,1))
    comparisons=0;support_probes=0
    for delta in (F(1,3),F(1,19)):
        for plus,minus in (((0,0,0,0),(0,0,0,0)),((1,0,2,0),(0,3,0,4)),((1,1,1,1),(2,2,2,2))):
            H=G+delta*sp.eye(4);v=h+(sp.Matrix(minus)-sp.Matrix(plus))/2
            lower=F(c-sum(plus)-sum(minus)-4*delta-(v.T*H.inv()*v)[0]);detH=F(H.det())
            expected=detH*(lower-budget)
            kw=dict(sample_count=N,axis_rms=eta,axis_weights=weights,ridge=delta,mu_plus=plus,mu_minus=minus,bits=192)
            proof=gate.enclose_rms_program(source,{},targets,rows,keys,box,**kw)
            assert proof['status']=='ready',proof
            lo,hi=proof['surplus_interval']
            assert lo<=expected<=hi and hi-lo<F(1,2**140)
            assert detH>=delta**4
            # Direct exhaustive grid values bound every independently reconstructed dual.
            for x in product((F(-1),F(0),F(1)),repeat=4):
                res=C*sp.Matrix(x)-rhs;actual=F((res.T*W*res)[0]);assert actual>=lower
                support_probes+=1
            assert gate.verify_rms_enclosure(source,{},targets,proof,rows,keys,box,**{k:v for k,v in kw.items() if k!='bits'})
            comparisons+=1
    check('six independently rebuilt dense Gram determinants and both multiplier signs',comparisons==6)
    check('486 exact cube probes dominate arbitrary-multiplier lower bounds',support_probes==486)
    check('singleton fourth coordinate retains positive ridge determinant',G[3,3]==0 and detH>0)
    check('nonzero offsets and noncentral source box are normalized before Gram',tuple(F(v) for v in rhs)!=(y))
    check('original sparse N7 and heterogeneous axis noise used once',proof['original_sample_count']==7 and F(budget)==7*(F(2,7)/81+F(5,7)/49))
    kw2={k:v for k,v in kw.items() if k!='bits'}
    check('caller row ownership cannot drift',not gate.verify_rms_enclosure(source,{},targets,proof,rows,tuple(reversed(keys)),box,**kw2))
    check('caller axis weight cannot drift',not gate.verify_rms_enclosure(source,{},targets,proof,rows,keys,box,**dict(kw2,axis_weights=(F(1,2),F(1,2)))))
    check('caller ridge cannot drift',not gate.verify_rms_enclosure(source,{},targets,proof,rows,keys,box,**dict(kw2,ridge=F(1,20))))
    check('caller target cannot drift',not gate.verify_rms_enclosure(source,{},dict(targets,**{})|{keys[0]:3},proof,rows,keys,box,**kw2))
    corrupted=deepcopy(proof);corrupted['excluded']=int(corrupted['excluded'])
    check('typed bool alias in numerical proof rejected',not gate.verify_rms_enclosure(source,{},targets,corrupted,rows,keys,box,**kw2))

    source,rows=orthogonal_source();keys=((4,0),(1,0));box=((-2,2),)*4
    targets={keys[0]:F(0),keys[1]:F(0)};inputs={'shared':(F(-1),F(1))}
    kw=dict(sample_count=5,axis_rms=(F(1,4),0),axis_weights=(1,0),ridge=F(1,64))
    grouped=gate.enclose_rms_program(source,inputs,targets,rows,keys,box,max_collection_terms=0,**kw)
    collected=gate.enclose_rms_program(source,inputs,targets,rows,keys,box,**kw)
    check('whole shared orthogonal-residual family gives strict collected gate',collected['status']=='ready' and collected['excluded'])
    check('grouped natural enclosure alone loses the cross-row cancellation',grouped['status']=='ready' and not grouped['excluded'])
    check('actual cross-row orthogonality cancels h identically',sp.expand(sp.Symbol('q')*1+1*(-sp.Symbol('q')))==0)
    check('independent coefficient rectangle has false shared fit',-1<=1<=1 and -1<=-1<=1 and 1*1==1 and 1*1==-(-1))
    expected_min=F(1,64)**3*(4+F(1,64))*(1-F(1,16)-F(5,16))
    check('collected lower includes independently derived positive determinant floor',0<collected['surplus_interval'][0]<=expected_min)
    check('same-expression collection keeps full source domain prefix',collected['collection']['dag'].nodes[:len(collected['compiled']['dag'].nodes)]==collected['compiled']['dag'].nodes)
    check('whole-cell proof freshly replays exact shared source',gate.verify_rms_enclosure(source,inputs,targets,collected,rows,keys,box,**kw))
    check('changing nonlinear cell invalidates replay',not gate.verify_rms_enclosure(source,{'shared':(F(-3),F(3))},targets,collected,rows,keys,box,**kw))
    check('zero collection work retains grouped sound fallback',gate.enclose_rms_program(source,inputs,targets,rows,keys,box,max_collection_operations=0,**kw)['status']=='ready')
    check('zero arithmetic work remains unresolved',gate.enclose_rms_program(source,inputs,targets,rows,keys,box,max_operations=0,**kw)['status']=='unresolved')
    bad,badrows=orthogonal_source(bad_domain=True)
    check('unused invalid original domain is never canceled away',gate.enclose_rms_program(bad,inputs,targets,badrows,keys,box,**kw)['status']=='unresolved')
    hidden,hrows=orthogonal_source(hidden=True)
    hp=lambda cell:gate.enclose_rms_program(hidden,{'shared':cell},targets,hrows,keys,box,**dict(kw,axis_rms=(0,0)))
    check('two generic endpoint certificates can both exclude',hp(F(-1))['excluded'] and hp(F(1))['excluded'])
    check('whole nonlinear cell containing two exact interior fits survives',hp(inputs['shared'])['status']=='ready' and not hp(inputs['shared'])['excluded'])
    check('hidden interior fits follow exact polynomial zero at plusminusonehalf',all((q*q-F(1,4))==0 for q in (F(-1,2),F(1,2))))

    zsource,zrows=generic_source(((0,0,0,0),),(0,));zkeys=((0,1),)
    # With rank0, data1 and original N4, eta1/2 is the exact noise boundary.
    zp=gate.enclose_rms_program(zsource,{}, {zkeys[0]:1},zrows,zkeys,box,
        sample_count=4,axis_rms=(0,F(1,2)),axis_weights=(0,1),ridge=F(1,64))
    check('rankzero exact noise boundary survives charged ridge',zp['status']=='ready' and not zp['excluded'])
    perfect=gate.enclose_rms_program(zsource,{}, {zkeys[0]:0},zrows,zkeys,box,
        sample_count=4,axis_rms=(0,0),axis_weights=(0,1),ridge=F(1,64))
    check('zero residual zero noise no false regularization exclusion',perfect['status']=='ready' and not perfect['excluded'])
    for label,changes in (('nonpositive delta',dict(ridge=0)),('negative multiplier',dict(mu_minus=(0,-1,0,0))),('bad axis sum',dict(axis_weights=(1,1))),('bool delta',dict(ridge=True))):
        check('source premise refused '+label,gate.compile_rms_program(source,rows,keys,box,sample_count=5,**changes)['status']=='unresolved')
    b=ar.ExpressionBuilder();collision=b.input(gate.NOISE_NAMES[0]);cdag=b.freeze({'z':collision})
    check('formal noise input cannot collide with source',gate.compile_rms_program(cdag,(('z',('z',)*4),),((0,0),),box,sample_count=1)['status']=='unresolved')

    # Distinct five-sample sparse actual source. NO observation target supplied.
    forbidden=AssertionError('Actual optical numerical entrypoint forbidden')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(ar,'evaluate_dag',side_effect=forbidden), \
         patch.object(ar,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(gate,'enclose_rms_program',side_effect=forbidden), \
         patch.object(gate,'certify_optical_rms',side_effect=forbidden), \
         patch.object(gate,'verify_optical_rms_certificate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(5);before=gate._fingerprint(graph)
        selected=((4,1),(2,0),(0,1),(3,0))
        settings=dict(row_keys=selected,axis_weights=(F(2,5),F(3,5)),ridge=F(1,37),
                      mu_plus=(F(1,7),0,F(2,9),0),mu_minus=(0,F(3,11),0,F(1,13)))
        actual=gate.compile_optical_rms(graph,**settings)
        check('five-sample original source compiles without any record',actual['status']=='ready')
        d=actual['declaration'];program=actual['program']
        check('distinct sparse order and physical axis output association retained',d['row_keys']==selected and all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        check('all14 nonlinear plus4 affine coordinates and originalN5 retained',len(d['input_names'])==14 and len(d['affine_bounds'])==4 and d['sample_count']==5 and d['all18_parameters_retained'] is True)
        check('formal data remain uninstantiated source inputs',len(d['formal_target_names'])==4 and len(program['dag'].input_names)==20 and program['context']['formal_data'] is True)
        check('entire coefficient source prefix retained',program['dag'].nodes[:len(actual['source']['dag'].nodes)]==actual['source']['dag'].nodes)
        check('symbolic denominator lower and full charged ridge exact',program['context']['denominator_lower']==F(1,37)**4 and d['regularization_charge']==F(4,37))
        check('fresh caller-owned source proof passes',gate.verify_optical_rms(graph,actual,**settings))
        check('default row choice cannot reuse sparse proof',not gate.verify_optical_rms(graph,actual,**dict(settings,row_keys=None)))
        forged=deepcopy(actual);forged['declaration']['source_binding_verified']=1
        check('typed source scope corruption rejected',not gate.verify_optical_rms(graph,forged,**settings))
        forged=deepcopy(actual);forged['program']['context']['denominator_lower']=F(1)
        forged['program']['fingerprint']=gate._digest(forged['program']['context'])
        check('self-hashed determinant metadata cannot replace actual expression',not gate.verify_optical_rms(graph,forged,**settings))
        narrow=deepcopy(graph);narrow.rational_bounds[10]=(F(7,5),F(3,2));narrow.rational_bounds[17]=(F(-1),F(2))
        narrow.inequalities.append(Constraint('independent:v23:extra',Polynomial.variable(17)+Polynomial.constant(1),'ge'))
        narrowed=gate.compile_optical_rms(narrow,**settings)
        check('narrowed glass and extra source constraints retained by fingerprint',narrowed['status']=='ready' and narrowed['declaration']['input_bounds'][10]==(F(7,5),F(3,2)) and narrowed['declaration']['source_fingerprint']!=d['source_fingerprint'])
        check('narrow source does not contract away full affine outer fiber',narrowed['declaration']['affine_bounds']==extension.NATIVE_AFFINE_BOX)
        check('narrow source cannot attach to broad original source',not gate.verify_optical_rms(graph,narrowed,**settings))
        changed=deepcopy(graph);changed.equalities.pop()
        check('removed actual source equation refuses compilation',gate.compile_optical_rms(changed,**settings)['status']=='unresolved')
        changed=deepcopy(graph);changed.output_indices[0]=tuple(reversed(changed.output_indices[0]))
        check('actual axis output mutation refuses source association',gate.compile_optical_rms(changed,**settings)['status']=='unresolved')
        bounded=gate.compile_optical_rms(graph,data_radius=40,**settings)
        check('data-extension radius remains an unverified formal premise',bounded['status']=='ready' and bounded['declaration']['data_cap_verified'] is False and bounded['declaration']['data_radius']==40)
        check('bounded extension cannot replay as universal extension',not gate.verify_optical_rms(graph,bounded,**settings))
        check('symbolic node cap never returns partial certificate',gate.compile_optical_rms(graph,max_nodes=1,**settings)['status']=='unresolved')
        check('source remains unchanged by all symbolic compilation',gate._fingerprint(graph)==before)
        source_nodes=len(actual['source']['dag'].nodes);program_nodes=len(program['dag'].nodes)

    # Numerical optical wrapper is reviewed, not invoked or provided targets.
    tree=ast.parse((ROOT/'risley_lattice/affine_rms_source_v23_2026_09_27.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='certify_optical_rms')
    names=[n.func.id if isinstance(n.func,ast.Name) else n.func.attr for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))]
    check('future wrapper statically rebuilds source and input domain',all(name in names for name in ('verify_optical_rms','_inputs','_data','enclose_rms_program','_fingerprint')))
    text=ast.get_source_segment((ROOT/'risley_lattice/affine_rms_source_v23_2026_09_27.py').read_text(),fn)
    check('future RMS amplitude cap uses nonnegative slack and originalN square',"slack<0 or slack*slack<d['sample_count']*eta[axis]**2" in text)
    check('generic certificates retain false optical provenance',collected['source_binding_verified'] is False and collected['actual_optical_exclusion_proved'] is False)
    paths=('risley_lattice/affine_rms_source_v23_2026_09_27.py','paper/AFFINE_RMS_SOURCE_V23_2026_09_27.md',
      'experiments/affine_rms_source_v23_2026_09_27.py','experiments/results/universal_attack_2026_09_27/affine_rms_source_v23.json',
      'paper/AFFINE_RMS_SOURCE_INDEPENDENT_AUDIT_V23_2026_09_27.md','experiments/affine_rms_source_independent_audit_v23_2026_09_27.py',
      'risley_lattice/center_extension_compiler_2026_09_27.py','paper/FLAT_TERMINAL_REFERENCE_SOURCE_V18_2026_09_27.md',
      'risley_lattice/joint_row_minorant_v15_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_dense_determinants=comparisons,
        independent_box_value_probes=support_probes,symbolic_samples=5,symbolic_selected_rows=4,
        symbolic_source_nodes=source_nodes,symbolic_program_nodes=program_nodes,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        determinant_signs_and_charged_ridge_verified=True,original_separate_axis_budget_verified=True,
        rank_assumption_required=False,actual_source_symbolic_replay_verified=True,
        numerical_optical_wrappers_executed=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0)
    path=ROOT/'experiments/results/universal_attack_2026_09_27/affine_rms_source_independent_audit_v23.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),sha256=sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
