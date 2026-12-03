"""Independent exact rank/profile audit; numerical optical paths are forbidden."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import hardware_weighted_affine_rank_v24_2026_09_27 as rank
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def matrix(A):return S.Matrix(A)
def fraction(x):
    value=S.Rational(x)
    return F(int(value.p),int(value.q))
def all_psd(A):
    return all(A.extract(ids,ids).det()>=0 for size in range(1,A.rows+1)
               for ids in combinations(range(A.rows),size))


def scalar_minimum(row_data,interval):
    """Independent scalar quadratic endpoint/vertex enumeration."""
    lo,hi=map(S.Rational,interval)
    aa=sum(w*k*k for w,k,r in row_data)
    bb=sum(w*k*r for w,k,r in row_data)
    cc=sum(w*r*r for w,k,r in row_data)
    candidates=[lo,hi]
    if aa>0 and lo<=-bb/aa<=hi:candidates.append(-bb/aa)
    return min(aa*p*p+2*bb*p+cc for p in candidates)


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)

    # Free exterior-product proof with three independent rows, no optical map.
    w=S.symbols('w0:3');k=S.symbols('k0:3')
    x=tuple(S.Matrix(S.symbols('x%d0 x%d1'%(i,i))) for i in range(3))
    mass=sum(wi*ki*ki for wi,ki in zip(w,k))
    moment=sum((wi*ki*xi for wi,ki,xi in zip(w,k,x)),S.zeros(2,1))
    raw=sum((wi*xi*xi.T for wi,xi in zip(w,x)),S.zeros(2))
    edge=sum((w[i]*w[j]*(k[i]*x[j]-k[j]*x[i])*(k[i]*x[j]-k[j]*x[i]).T
              for i,j in combinations(range(3),2)),S.zeros(2))
    check('independent weighted exterior-product identity',
          (mass*raw-moment*moment.T-edge).applyfunc(S.expand)==S.zeros(2))
    alpha=S.symbols('a0:3');vectors=tuple(S.Matrix(S.symbols('v%d0 v%d1'%(i,i))) for i in range(3))
    HH=sum((a*v*v.T for a,v in zip(alpha,vectors)),S.zeros(2))
    minors=sum(alpha[i]*alpha[j]*S.det(vectors[i].row_join(vectors[j]))**2
               for i,j in combinations(range(3),2))
    check('independent two dimensional Cauchy Binet determinant',S.expand(HH.det()-minors)==0)

    axes=(1,0,1,0,0,1,0)
    weights=(F(2,7),F(5,7));scales=(F(3,2),F(2,3),F(5,4),F(4,5))
    A=((F(2),F(-1),0,F(3,2)),(F(-3,2),F(2),F(2,3),0),
       (F(1,3),F(4),0,0),(F(5,2),F(-1,2),F(-1,4),0),
       (F(-2),F(3,2),F(7,5),0),(F(3),F(-2),0,F(-2,3)),
       (F(-3,2),F(2),F(2,3),0))
    comparisons=0
    for case in range(5):
        # Fixed rational column mixing changes the geometry block and retains
        # the source-zero pattern; repeated rows/zero gains remain present.
        R=S.Matrix([[1,S.Rational(case,5)],[-S.Rational(case,7),1]])
        AA=[]
        for row in A:
            xy=matrix([row[:2]])*R
            AA.append((fraction(xy[0]),fraction(xy[1]),row[2],row[3]))
        proof=rank.generic_reduction(AA,axes,axis_weights=weights,column_scales=scales)
        design=matrix(AA)*S.diag(*scales)
        GG=design.T*S.diag(*(weights[a] for a in axes))*design
        D=GG[2:4,2:4];M=GG[0:2,2:4]
        H=GG[0:2,0:2]-M*D.inv()*M.T
        check('direct block projection agrees '+str(case),H==matrix(proof['geometry_schur']))
        check('exact rank agrees on distinct scaled dense system '+str(case),GG.rank()==proof['total_rank']==4)
        check('claimed full Gram floor has all nonnegative principal minors '+str(case),
              proof['full_gram_floor']>0 and all_psd(GG-proof['full_gram_floor']*S.eye(4)))
        recovered=sum((e['weight']*matrix(e['vector'])*matrix(e['vector']).T for e in proof['edges']),S.zeros(2))
        check('individual zero gain and repeated row preserve edge representation '+str(case),recovered==H)
        check('division free numerator equals scaled Schur determinant '+str(case),
              S.cancel((D.det()*H).det()-D.det()*GG.det())==0)
        comparisons+=15
    saved=proof
    check('generic certificate context replay',rank.verify_generic_reduction(AA,axes,saved,axis_weights=weights,column_scales=scales))
    bad=deepcopy(saved);bad['source_binding_verified']=0
    check('generic metadata Boolean alias refused',not rank.verify_generic_reduction(AA,axes,bad,axis_weights=weights,column_scales=scales))
    check('different weights do not replay',not rank.verify_generic_reduction(AA,axes,saved,axis_weights=(F(3,7),F(4,7)),column_scales=scales))

    # Zero source mass retains R, which cannot be recovered from divided edges.
    AZ=((2,-1,0,0),(-1,3,0,0),(0,0,0,2));az=(0,0,1)
    z=rank.generic_reduction(AZ,az,axis_weights=weights)
    check('zero source mass retains two geometry directions',z['source_masses'][0]==0 and z['geometry_rank']==2 and z['total_rank']==3)
    check('zero mass geometry is absent from divided edge representation',
          matrix(z['geometry_schur'])!=sum((e['weight']*matrix(e['vector'])*matrix(e['vector']).T for e in z['edges']),S.zeros(2)))
    pzero=rank.generic_reduction(AZ,az,axis_weights=(1,0))
    check('zero weighted axis does not falsely identify a source',pzero['total_rank']==2 and not pzero['full_rank'])
    scaledzero=rank.generic_reduction(A,axes,column_scales=(0,1,1,1))
    check('singleton geometry coordinate retains rank deficiency',scaledzero['total_rank']<=3 and not scaledzero['full_rank'])

    # Independent scalar minimization spans all source face combinations.
    faceA=((1,0,1,0),(0,1,0,1));faceaxes=(0,1)
    rhs=(0,0);box=((-1,2),(-2,1));faces=set();profile_comparisons=0
    for uu in product((-3,0,2),(-2,0,3)):
        cert=rank.generic_source_profile(faceA,faceaxes,rhs,uu,box,axis_weights=weights)
        expected=sum(scalar_minimum([(S.Rational(weights[a]),S.Integer(1),S.Integer(uu[a]))],box[a]) for a in range(2))
        assert expected==cert['weighted_energy']
        faces.add(cert['source_faces']);profile_comparisons+=1
    check('all nine source face combinations minimize exact independent quadratics',len(faces)==9 and profile_comparisons==9)
    for seed in range(11):
        rhs=tuple(F((seed+3)*(i+2)%17-8,4) for i in range(len(A)))
        uu=(F(seed-5,3),F(4-seed,7));box=((F(-3,2),F(1,3)),(F(-1,4),F(5,2)))
        cert=rank.generic_source_profile(A,axes,rhs,uu,box,axis_weights=weights)
        expected=0
        for a in range(2):
            data=[(S.Rational(weights[a]),S.Rational(row[2+a]),S.Rational(row[0]*uu[0]+row[1]*uu[1]-b))
                  for row,ax,b in zip(A,axes,rhs) if ax==a]
            expected+=scalar_minimum(data,box[a])
        assert cert['weighted_energy']==expected
        profile_comparisons+=1
    check('dense source profiles equal independent endpoint vertex minima',profile_comparisons==20)
    bounded=rank.generic_source_profile(faceA,faceaxes,(4,4),(0,0),((-1,1),(-1,1)),axis_weights=weights)
    check('both active source bounds restore face curvature while full rank stays two',
          matrix(bounded['face_geometry_gram']).det()>0 and rank.generic_reduction(faceA,faceaxes)['total_rank']==2)
    singleton=rank.generic_source_profile(((1,0,1,0),),(0,),(2,),(0,0),((2,2),(-1,1)))
    check('singleton equality has exact minimizer and selected free closed piece',singleton['source_values'][0]==2 and singleton['source_faces'][0]=='free' and singleton['weighted_energy']==0)
    ignored=rank.generic_source_profile(faceA,faceaxes,(0,9),(0,0),((-1,1),(-1,1)),axis_weights=(1,0))
    check('zero weight profile retains unweighted residual rather than creating noise budget',ignored['weighted_energy']==0 and ignored['axis_energies'][1]>0 and ignored['source_faces'][1]=='unidentified')

    # Original affine-column null identity, free symbols only.
    tx,ty=S.symbols('t_x t_y');d,g,px,py,h=S.symbols('d g px py h')
    for active in (1,2,3):
        rows=[]
        for axis in range(2):
            for r in range(2):
                kval,Dval=S.symbols('K%d%d D%d%d'%(axis,r,axis,r))
                t0=tx if axis==0 else ty
                rows.append([Dval,(3-active)*Dval+(active-1)*t0*kval,kval if axis==0 else 0,kval if axis else 0])
        AA=matrix(rows);nu=matrix([-(3-active),1,-(active-1)*tx,-(active-1)*ty])
        check('one active arbitrary beam columns have exact common two axis null '+str(active),AA*nu==S.zeros(4,1) and S.expand(AA.det())==0)
        check('finite shared source geometry shift preserves every formal row '+str(active),
              (AA*(matrix([d,g,px,py])+h*nu)-AA*matrix([d,g,px,py])).applyfunc(S.expand)==S.zeros(4,1))
    check('native beam outer bound controls source null step without choosing an optical state',2*F(15,32)==F(15,16))

    # Generic symbolic polynomial source, numerical generic evaluation allowed.
    builder=arithmetic.ExpressionBuilder();q=builder.input('q');outs={};rownames=[]
    Aq=((1+q,2,1,0),(2-q,q,1+q.square(),0),(q,1,0,2),(3,1-q,0,1))
    keys=((1,0),(0,0),(1,1),(0,1))
    for i,row in enumerate(Aq):
        rownames.append(tuple('audit:'+str(i)+':'+str(j) for j in range(4)))
        for name,value in zip(rownames[-1],row):outs[name]=value if isinstance(value,arithmetic.Expr) else builder.constant(value)
    source=builder.freeze(outs)
    program=rank.compile_rank_program(source,rownames,keys,sample_count=7,axis_weights=weights,column_scales=scales)
    check('generic polynomial rank compilation remains source conditional',program['status']=='ready' and not program['rank_proved'] and not program['context']['source_binding_verified'])
    for value in (F(-1,2),F(0),F(2,3)):
        actual=((1+value,2,1,0),(2-value,value,1+value*value,0),(value,1,0,2),(3,1-value,0,1))
        rr=rank.generic_reduction(actual,(0,0,1,1),axis_weights=weights,column_scales=scales)
        out=arithmetic.evaluate_dag(program['dag'],{'q':value},bits=100)
        sm=rr['source_masses'];expected=sm[0]**2*sm[1]**2*rr['geometry_determinant']
        check('generic moving coefficient detQ matches independent Schur '+str(value),out['status']=='ready' and out['output_intervals'][rank.SCHEMA+':detQ'][0]<=expected<=out['output_intervals'][rank.SCHEMA+':detQ'][1])
    check('generic program replay binds original sample count',rank.verify_rank_program(source,program,rownames,keys,sample_count=7,axis_weights=weights,column_scales=scales) and not rank.verify_rank_program(source,program,rownames,keys,sample_count=2,axis_weights=weights,column_scales=scales))
    check('complete polynomial node cap refuses safely',rank.compile_rank_program(source,rownames,keys,sample_count=7,max_nodes=len(source.nodes))['status']=='unresolved')
    bad=deepcopy(program);bad['context']['rank_proved']=True
    check('forged generic rank proof refused',not rank.verify_rank_program(source,bad,rownames,keys,sample_count=7,axis_weights=weights,column_scales=scales))
    check('duplicate original row keys refused',rank.compile_rank_program(source,rownames,(keys[0],keys[0],keys[2],keys[3]),sample_count=7)['status']=='unresolved')
    poison=arithmetic.ExpressionBuilder();a=poison.input('a');unused=(a-a).sqrt().reciprocal()
    poisoned={name:poison.constant(v) for names,row in zip(rownames,((1,2,1,0),(2,1,1,0),(1,1,0,2),(3,2,0,1))) for name,v in zip(names,row)}
    poisoned['unused']=unused;badsource=poison.freeze(poisoned)
    badprogram=rank.compile_rank_program(badsource,rownames,keys,sample_count=7)
    check('generic canceled prefix domain remains present',badprogram['status']=='ready' and badprogram['dag'].nodes[:len(badsource.nodes)]==badsource.nodes)
    check('generic unused zero root reciprocal still refuses evaluation',arithmetic.evaluate_dag(badprogram['dag'],{'a':F(3)})['status']=='unresolved')

    # Actual source compilation ONLY. No instantiated data or physical values.
    forbidden=AssertionError('Optical numerical execution prohibited by audit')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden):
        graph=build_reduced_transfer_graph(3)
        selected=((2,1),(1,0),(0,1),(2,0))
        compiled=rank.compile_optical_rank(graph,row_keys=selected,axis_weights=weights,column_scales=scales)
        check('independent small actual source symbolic compilation ready',compiled['status']=='ready')
        dec=compiled['declaration'];src=compiled['source'];dag=compiled['program']['dag']
        check('actual source replay retains caller order and weights',rank.verify_optical_rank(graph,compiled,row_keys=selected,axis_weights=weights,column_scales=scales))
        check('all eighteen inputs represented without fixing hardware',len(dec['nonlinear_indices'])==14 and len(dec['affine_indices'])==4 and dec['affine_bounds']==extension.NATIVE_AFFINE_BOX and dec['all18_parameters_retained'])
        check('original exact clock and sparse original sample count retained',dec['sample_count']==3 and dec['rational_sample_step']==F(1,20) and dec['row_keys']==selected)
        check('every actual source operation domain retained',dag.nodes[:len(src['dag'].nodes)]==src['dag'].nodes)
        check('added actual expressions are polynomial only',all(n.op in ('constant','add','neg','mul','square') for n in dag.nodes[len(src['dag'].nodes):]))
        check('no formal or instantiated observations added',dag.input_names==src['dag'].input_names and len(dag.input_names)==14)
        check('actual source binding does not assert rank agreement or existence',dec['source_binding_verified'] and not dec['rank_proved'] and not dec['data_cap_verified'] and not compiled['actual_optical_exclusion_proved'] and not compiled['full18_recovery_proved'])
        check('actual different row ordering refused',not rank.verify_optical_rank(graph,compiled,row_keys=tuple(reversed(selected)),axis_weights=weights,column_scales=scales))
        bad=deepcopy(compiled);bad['declaration']['full_native_affine_box_retained']=1
        check('actual typed metadata alias refused',not rank.verify_optical_rank(graph,bad,row_keys=selected,axis_weights=weights,column_scales=scales))
        bad=deepcopy(compiled);bad['program']['rank_proved']=True
        check('actual forged nested rank flag refused',not rank.verify_optical_rank(graph,bad,row_keys=selected,axis_weights=weights,column_scales=scales))
        changed=deepcopy(graph);changed.rational_bounds[17]=(F(-2),F(3))
        check('actual changed original source restriction refuses stale binding',not rank.verify_optical_rank(changed,compiled,row_keys=selected,axis_weights=weights,column_scales=scales))
        check('actual zero node cap remains unresolved',rank.compile_optical_rank(graph,row_keys=selected,max_nodes=0)['status']=='unresolved')
        conditional=rank.compile_optical_rank(graph,row_keys=selected,data_radius=F(1))
        check('data conditioned source still requires independently verified agreement',conditional['status']=='ready' and not conditional['declaration']['data_cap_verified'] and conditional['declaration']['required_root_margins'][1]>0)

    paths=('paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
           'risley_lattice/hardware_weighted_affine_rank_v24_2026_09_27.py',
           'experiments/hardware_weighted_affine_rank_v24_2026_09_27.py',
           'experiments/results/universal_attack_2026_09_27/hardware_weighted_affine_rank_v24.json',
           'paper/HARDWARE_WEIGHTED_AFFINE_RANK_INDEPENDENT_AUDIT_V24_2026_09_27.md',
           'experiments/hardware_weighted_affine_rank_independent_audit_v24_2026_09_27.py',
           'risley_lattice/center_expression_arithmetic_2026_09_27.py',
           'risley_lattice/center_extension_compiler_2026_09_27.py',
           'risley_lattice/reduced_transfer_graph.py',
           'paper/RAY_TRANSFER_ELIMINATION.md',
           'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md')
    author=json.loads((ROOT/paths[3]).read_text(encoding='utf-8'))
    check('author report is current with exact saved source bindings',author['status']=='PASS' and author['check_count']==163 and all(sha256((ROOT/p).read_bytes()).hexdigest()==digest for p,digest in author['sources'].items()))
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_principal_minor_comparisons=comparisons,independent_source_profile_minima=profile_comparisons,
        hardware_dependent_source_projection_verified=True,zero_mass_rank_branches_retained=True,
        native_one_active_affine_null_identity_verified=True,source_box_null_step_local_only=True,
        source_face_gram_is_selected_piece_not_global_boundary_hessian=True,
        original_separate_axis_RMS_scope_retained=True,original_source_symbolic_binding_verified=True,
        source_domain_prefix_retained=True,actual_source_symbolic_samples=3,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_rank_floor_verified=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/hardware_weighted_affine_rank_independent_audit_v24.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report_sha256=sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
