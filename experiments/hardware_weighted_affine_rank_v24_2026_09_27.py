"""Free identities, unrelated rational matrices, and symbolic optical compilation."""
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
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def mat(A):return S.Matrix([[S.Rational(x.numerator,x.denominator) if isinstance(x,F) else x for x in row] for row in A])
def det2(A):return A[0][0]*A[1][1]-A[0][1]*A[1][0]
def gram(A,axes,weights):
    return mat(A).T*S.diag(*(weights[a] for a in axes))*mat(A)


def generic_dag(A):
    b=arithmetic.ExpressionBuilder();outs={};rows=[]
    for i,row in enumerate(A):
        names=tuple('row:'+str(i)+':'+str(j) for j in range(4))
        for name,value in zip(names,row):outs[name]=b.constant(value)
        rows.append(names)
    return b.freeze(outs),tuple(rows)


def main():
    names=[]
    def check(name,value):
        assert bool(value),name
        assert name not in names
        names.append(name)
    # Free block determinant, congruence and source square completion.
    r11,r12,r22,sx,sy,ax,ay,bx,by=S.symbols('r11 r12 r22 sx sy ax ay bx by',nonzero=True)
    R=S.Matrix([[r11,r12],[r12,r22]]);M=S.Matrix([[ax,bx],[ay,by]]);D=S.diag(sx,sy)
    H=R-M*D.inv()*M.T;G=R.row_join(M).col_join(M.T.row_join(D))
    L=S.eye(4);L[2:4,0:2]=D.inv()*M.T
    check('free exact block square completion',S.simplify(G-L.T*S.diag(H,D)*L)==S.zeros(4))
    check('free determinant factorization',S.cancel(G.det()-sx*sy*H.det())==0)
    Q=sx*sy*H
    check('two by two determinant numerator scaling',S.cancel(Q.det()-sx*sy*G.det())==0)
    p,t,c,ss=S.symbols('p t c ss',nonzero=True)
    check('free scalar source square completion',S.expand(ss*p*p-2*t*p+c-(ss*(p-t/ss)**2+c-t*t/ss))==0)
    m1,m2,u1,u2,l=S.symbols('m1 m2 u1 u2 l')
    sourcecorr=(t-m1*u1-m2*u2-ss*l)**2/ss
    check('clipped source face adds rank one curvature',S.hessian(sourcecorr,(u1,u2))==2*S.Matrix([[m1*m1,m1*m2],[m1*m2,m2*m2]])/ss)
    check('half-margin source mass floor',F(2,3)**6==F(64,729))

    # Native one-active-prism column identity uses only free transfer symbols.
    mg,t0,tout=S.symbols('M t0 tout')
    for active in (1,2,3):
        gains=[S.Integer(1)]*3;slopes=[t0 if i<active else tout for i in (1,2,3)]
        gains[active-1]=mg
        K=gains[0]*gains[1]*gains[2]
        J=gains[2]*(gains[1]*slopes[0]+slopes[1])
        check('free one-active original gap column '+str(active),S.expand(J-(3-active)*tout-(active-1)*t0*K)==0)
    dx,gp,px,py,tx,ty,kx,ky,dxcol,dycol=S.symbols('dx gp px py tx ty kx ky dxcol dycol')
    for j in (1,2,3):
        A=S.Matrix([[dxcol,(3-j)*dxcol+(j-1)*tx*kx,kx,0],
                    [dycol,(3-j)*dycol+(j-1)*ty*ky,0,ky]])
        null=S.Matrix([-(3-j),1,-(j-1)*tx,-(j-1)*ty])
        check('both-axis original affine null direction '+str(j),A*null==S.zeros(2,1))

    generic_count=0
    for case in range(18):
        axes=(0,0,0,1,1,1)
        A=tuple((F(((i+1)*(case+2))%11-5,3),F(((i+3)*(case+1))%13-6,5),
                 F(0) if a else F((i+case)%5+1,4),F((i+case)%5+1,4) if a else F(0))
                for i,a in enumerate(axes))
        weights=(F(case%4+1,5),F(4-case%4,5))
        proof=rank.generic_reduction(A,axes,axis_weights=weights)
        HH=mat(proof['geometry_schur']);edges=proof['edges']
        reconstructed=S.zeros(2)
        for e in edges:
            v=S.Matrix(e['vector']);reconstructed+=e['weight']*v*v.T
        check('exact edge Gram reconstruction '+str(case),HH==reconstructed)
        pairdet=sum((e['weight']*f['weight']*(e['vector'][0]*f['vector'][1]-e['vector'][1]*f['vector'][0])**2
                     for e,f in combinations(edges,2)),F(0))
        check('exact edge squared-minor determinant '+str(case),pairdet==proof['geometry_determinant'])
        GG=gram(A,axes,weights)
        check('exact full rank agrees with direct matrix '+str(case),GG.rank()==proof['total_rank'])
        check('exact generic replay '+str(case),rank.verify_generic_reduction(A,axes,proof,axis_weights=weights))
        floor=proof['full_gram_floor']
        # All principal minors, no floating eigenvalues.
        residual=GG-floor*S.eye(4)
        check('rational full Gram floor '+str(case),all(residual.extract(ids,ids).det()>=0
              for n in range(1,5) for ids in combinations(range(4),n)))
        generic_count+=1
    check('dense generic fixture inventory',generic_count==18)

    fixtures=(
        (((0,0,0,0),),(0,),0),
        (((1,2,1,0),(2,4,2,0),(3,6,0,1)),(0,0,1),2),
        (((1,0,0,0),(0,1,0,0),(0,0,0,1)),(0,0,1),3),
        (((0,0,1,0),(1,0,1,0),(0,0,0,1),(0,1,0,1)),(0,0,1,1),4))
    for i,(A,axes,expected) in enumerate(fixtures):
        p=rank.generic_reduction(A,axes)
        check('zero and exact-rank branch '+str(i),p['total_rank']==expected)
        check('rank branch agrees with direct Gram '+str(i),gram(A,axes,(F(1,2),F(1,2))).rank()==expected)
    A,axes,_=fixtures[-1]
    for weights in ((1,0),(0,1)):
        p=rank.generic_reduction(A,axes,axis_weights=weights)
        check('zero axis weight retains missing-source branch '+str(weights),not p['full_rank'] and 0 in p['source_masses'])
    p=rank.generic_reduction(A,axes,column_scales=(1,1,0,1))
    check('singleton source scale remains rank degenerate',not p['full_rank'] and p['source_masses'][0]==0)
    both=rank.generic_reduction(A,axes)
    forged=deepcopy(both);forged['full_rank']=1
    check('Boolean-int alias certificate refused',not rank.verify_generic_reduction(A,axes,forged))
    forged=deepcopy(both);forged['geometry_determinant']+=1
    check('false determinant refused',not rank.verify_generic_reduction(A,axes,forged))
    for arg in ({'axis_weights':(True,0)},{'column_scales':(1,1,1,-1)}):
        try:rank.generic_reduction(A,axes,**arg);bad=False
        except ValueError:bad=True
        check('invalid exact scalar setting '+str(arg),bad)

    # Partial profile: distinct dense rational systems, and exact active faces.
    profile_count=0
    for k in range(12):
        AA=((1,2,1,0),(-2,1,3,0),(2,-1,0,2),(1,3,0,1));aa=(0,0,1,1)
        y=tuple(F((k+2)*(i+1)%9-4,3) for i in range(4));u=(F(k-6,5),F(7-k,4))
        box=((F(-1),F(2)),(F(-2),F(1)));weights=(F(1,3),F(2,3))
        pp=rank.generic_source_profile(AA,aa,y,u,box,axis_weights=weights)
        for p0,p1 in product((F(-1),F(0),F(1),F(2)),(F(-2),F(-1),F(0),F(1))):
            val=sum(weights[a]*(row[0]*u[0]+row[1]*u[1]+row[2+a]*(p0 if a==0 else p1)-yy)**2
                    for row,a,yy in zip(AA,aa,y))
            assert pp['weighted_energy']<=val
            profile_count+=1
        check('generic exact clipped source profile '+str(k),pp['weighted_energy']==sum(w*e for w,e in zip(weights,pp['axis_energies'])))
    check('generic profile grid inventory',profile_count==192)
    flatA=((1,0,1,0),(2,0,2,0),(0,1,0,1),(0,2,0,2));flatAxes=(0,0,1,1)
    rr=rank.generic_reduction(flatA,flatAxes)
    prof=rank.generic_source_profile(flatA,flatAxes,(10,20,10,20),(0,0),((-1,1),(-1,1)))
    check('active native source bounds restore geometry-face curvature',rr['geometry_rank']==0 and det2(prof['face_geometry_gram'])>0)
    check('active source bounds do not restore original matrix rank',rr['total_rank']==2)
    zero=rank.generic_source_profile(((1,0,0,0),),(0,),(3,),(1,2),((4,4),(-2,2)))
    check('zero source mass avoids division and marks unidentified',zero['source_faces']==('unidentified','unidentified') and zero['weighted_energy']==2)
    point=rank.generic_source_profile(((1,0,1,0),),(0,),(2,),(0,0),((3,3),(-1,1)))
    check('singleton source bound exact',point['source_values'][0]==3 and point['weighted_energy']==F(1,2))

    # Generic DAG evaluation is unrelated to every optical source.
    source,rows=generic_dag(A);keys=((0,0),(1,0),(0,1),(1,1))
    prog=rank.compile_rank_program(source,rows,keys,sample_count=2)
    check('generic rank polynomial compilation',prog['status']=='ready')
    evald=arithmetic.evaluate_dag(prog['dag'],{},bits=100)
    check('unrelated generic rank polynomial evaluation',evald['status']=='ready')
    sx,sy=both['source_masses'];H=both['geometry_schur'];expected=sx*sx*sy*sy*det2(H)
    check('polynomial determinant equals exact generic Schur value',evald['output_intervals'][rank.SCHEMA+':detQ']==(expected,expected))
    check('generic source replay',rank.verify_rank_program(source,prog,rows,keys,sample_count=2))
    altered=deepcopy(prog);altered['context']['no_new_divisions']=1
    check('typed source declaration mutation refused',not rank.verify_rank_program(source,altered,rows,keys,sample_count=2))
    check('node cap is unresolved',rank.compile_rank_program(source,rows,keys,sample_count=2,max_nodes=0)['status']=='unresolved')
    check('source key Boolean alias refused',rank.compile_rank_program(source,rows,((False,0),(1,0),(0,1),(1,1)),sample_count=2)['status']=='unresolved')
    crossed=list(A);crossed[0]=(0,0,1,1);crossdag,crossrows=generic_dag(crossed)
    check('cross-axis source leak refused',rank.compile_rank_program(crossdag,crossrows,keys,sample_count=2)['status']=='unresolved')
    builder=arithmetic.ExpressionBuilder();q=builder.input('q');poison=(q-q).reciprocal()
    outputs={name:builder.constant(value) for row,names_ in zip(A,rows) for name,value in zip(names_,row)}
    outputs['unused_domain']=poison;badsource=builder.freeze(outputs)
    badprog=rank.compile_rank_program(badsource,rows,keys,sample_count=2)
    check('entire generic domain prefix retained',badprog['status']=='ready' and badprog['dag'].nodes[:len(badsource.nodes)]==badsource.nodes)
    check('unused generic invalid reciprocal still refuses evaluation',arithmetic.evaluate_dag(badprog['dag'],{'q':F(2)})['status']=='unresolved')

    # Actual optical source construction only, never numerical evaluation.
    forbidden=AssertionError('Optical numerical execution is prohibited')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden):
        graph=build_reduced_transfer_graph(5)
        compiled=rank.compile_optical_rank(graph,column_scales=(75,F(13,2),5,5))
        check('actual source symbolic compilation ready',compiled['status']=='ready')
        check('actual source fresh replay',rank.verify_optical_rank(graph,compiled,column_scales=(75,F(13,2),5,5)))
        src=compiled['source'];prg=compiled['program'];dec=compiled['declaration']
        check('all eighteen original coordinates retained',dec['all18_parameters_retained'] and len(dec['nonlinear_indices'])+len(dec['affine_indices'])==18)
        check('complete original source prefix retained',prg['dag'].nodes[:len(src['dag'].nodes)]==src['dag'].nodes)
        check('rank compiler introduces polynomial operations only',all(n.op in ('constant','add','neg','mul','square') for n in prg['dag'].nodes[len(src['dag'].nodes):]))
        check('no observation inputs constructed',prg['dag'].input_names==src['dag'].input_names and len(prg['dag'].input_names)==14)
        check('symbolic provenance is not rank or physical existence',not compiled['rank_proved'] and not compiled['physical_existence_proved'] and not dec['data_cap_verified'])
        check('different scale replay refused',not rank.verify_optical_rank(graph,compiled))
        f=deepcopy(compiled);f['declaration']['all18_parameters_retained']=1
        check('actual source Boolean alias refused',not rank.verify_optical_rank(graph,f,column_scales=(75,F(13,2),5,5)))
        sparsekeys=((4,1),(0,0),(2,1),(3,0))
        sparse=rank.compile_optical_rank(graph,row_keys=sparsekeys,data_radius=F(2))
        check('sparse selected rows retain original ordering and sample count',sparse['status']=='ready' and sparse['declaration']['row_keys']==sparsekeys and sparse['declaration']['sample_count']==5)
        check('sparse source replay binds caller rows',rank.verify_optical_rank(graph,sparse,row_keys=sparsekeys,data_radius=F(2)) and not rank.verify_optical_rank(graph,sparse,data_radius=F(2)))
        check('data agreement scope remains conditional',sparse['declaration']['required_root_margins'][1]>0 and not sparse['declaration']['data_cap_verified'])
        check('data radius mismatch refused',not rank.verify_optical_rank(graph,sparse,row_keys=sparsekeys,data_radius=F(3)))
        changed=deepcopy(graph);changed.dt=F(1,19)
        check('changed exact clock refused',rank.compile_optical_rank(changed)['status']=='unresolved')
        changed=deepcopy(graph);changed.rational_bounds[16]=(F(-1),F(1))
        check('narrowed source restriction retained',rank.compile_optical_rank(changed)['declaration']['source_affine_bounds'][2]==(F(-1),F(1)))
        check('narrowed source restriction changes replay',not rank.verify_optical_rank(changed,compiled,column_scales=(75,F(13,2),5,5)))
        fullgraph=build_reduced_transfer_graph(200)
        full=rank.compile_optical_rank(fullgraph)
        check('full native clock symbolic rank program ready',full['status']=='ready' and len(full['declaration']['row_keys'])==400)
        check('full source retains all four affine columns and fourteen nonlinear inputs',len(full['program']['dag'].input_names)==14 and full['declaration']['affine_bounds']==extension.NATIVE_AFFINE_BOX)

    sources=(
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'risley_lattice/hardware_weighted_affine_rank_v24_2026_09_27.py',
        'experiments/hardware_weighted_affine_rank_v24_2026_09_27.py',
        'paper/RAY_TRANSFER_ELIMINATION.md','paper/FINITE_SNELL_SECANTS_V23_2026_09_27.md',
        'paper/GLASS_SOURCE_PROJECTION_OBSTRUCTION_V23_2026_09_27.md',
        'paper/AFFINE_RMS_SOURCE_V23_2026_09_27.md','paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'tmp/hardware_weighted_affine_rank_v24_2026_09_27/source_index.json',
        'tmp/hardware_weighted_affine_rank_v24_2026_09_27/schur_read_excerpt.txt',
        'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt')
    report=dict(status='PASS',check_count=len(names),check_names=names,generic_dense_systems=generic_count,
        generic_partial_profile_comparisons=profile_count,rank_zero_branches_retained=True,
        original_separate_axis_RMS_budget_retained=True,source_projection_hardware_dependent=True,
        rank_polynomial_no_new_divisions=True,conditional_rank_floor_only=True,
        all18_native_unknowns_retained=True,one_active_prism_actual_affine_null_direction_proved=True,
        original_source_symbolic_binding_verified=True,numerical_optical_wrapper_implemented=False,
        symbolic_samples=5,full_symbolic_samples=200,full_symbolic_rows=400,
        full_source_nodes=len(full['source']['dag'].nodes),full_program_nodes=len(full['program']['dag'].nodes),
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        sources={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/hardware_weighted_affine_rank_v24.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(names),full_program_nodes=report['full_program_nodes'],
        report=path.relative_to(ROOT).as_posix(),sha256=sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
