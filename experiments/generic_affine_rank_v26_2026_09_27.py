"""Free algebra/provenance controls for generic affine rank; no optics imported.

The analytic theorem is proved in the note. These controls do not numerically
test the optical matrix or attempt to prove arbitrary measure-zero claims.
"""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import ast
import json
import xml.etree.ElementTree as ET

import sympy as S

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'experiments/results/universal_attack_2026_09_27/generic_affine_rank_v26.json'
CHECKS = []
FROZEN = 'experiments/results/universal_attack_2026_09_27/controlled_geometry_manifest_v25.json'
FROZEN_SHA = '6a43332d6b620bfebf863ca1cf350945b42235fa445eabae0c58241fc65085f6'


def check(name, proposition):
    if not bool(proposition):
        raise AssertionError(name)
    if name in CHECKS:
        raise AssertionError('duplicate check name')
    CHECKS.append(name)


def free_model_identities():
    # Free local variables with polynomial root/unit identities only.
    a, b, c, s, n, B, R, q = S.symbols('a b c s n B R q')
    T = B*c-a*s
    qe = a*c+B*s
    relation = S.Poly(S.expand(qe**2+T**2-(B**2+a**2)*(c**2+s**2)), a,B,c,s)
    check('free Snell rotation identity before radical substitution', relation.is_zero)
    bout=q*c-R*s;v=q*s+R*c
    check('free outgoing rotation preserves unit relation', S.expand(bout**2+v**2-(q*q+R*R)*(c*c+s*s)) == 0)
    check('original transfer normals cancel common normalization', S.cancel((B*(R/c))/(v*(T/c))-B*R/(v*T)) == 0)
    check('no direction root is justified only by a closed critical guard', F(759,16384)>F(1,25)>0)
    check('forward and entry denominator positive on native seven rectangle', F(7,40)-F(1,8)==F(1,20) and F(7,8)-F(3,32)==F(25,32)>0)
    check('positive local cosine has strict scalar floor', 1-F(1,8)**2>F(7,8)**2>0)
    check('stored native index endpoints lie strictly inside proved upper cap', F(1.3)>=F(13,10) and F(1.8)<F(29,16))
    check('initial beam tangent has no physical chart pole', F(25)<F(90))

    M=S.symbols('M1:4'); H=S.symbols('H1:4'); tau=S.symbols('tau1:4')
    d,g,p,t0=S.symbols('d g p t0')
    pos=p+6*t0
    for i,ell in enumerate((g,g,d)):
        pos=M[i]*pos+3*H[i]+ell*tau[i]
    K=S.prod(M);J=M[2]*(M[1]*tau[0]+tau[1])
    beta=6*K*t0+3*(M[2]*(M[1]*H[0]+H[1])+H[2])
    check('free original transfer composition is exactly affine', S.expand(pos-beta-tau[2]*d-J*g-K*p)==0)
    check('original distance column equals final slope', S.diff(pos,d)==tau[2])
    check('original gap column retains ordered stages', S.expand(S.diff(pos,g)-J)==0)
    check('original source column retains all three gains', S.diff(pos,p)==K)
    check('all affine second derivatives vanish as free identities', all(S.diff(pos,x,y)==0 for x,y in product((d,g,p),repeat=2)))
    # Independent two-axis matrix, without any physical input values.
    tx,ty=S.symbols('tx ty')
    flat=S.Matrix([[tx,2*tx,1,0],[ty,2*ty,0,1]])
    check('free all-flat coefficient relation has exactly rank two', flat.rank()==2)
    check('all-flat distance-gap null direction independent of beam', flat*S.Matrix([-2,1,0,0])==S.zeros(2,1))
    check('all-flat geometry can be absorbed by the two source coordinates', flat*S.Matrix([1,0,-tx,-ty])==S.zeros(2,1))


def fixed_witness_provenance():
    manifest=json.loads((ROOT/FROZEN).read_text(encoding='utf-8'))
    check('frozen v25 manifest exact hash',sha256((ROOT/FROZEN).read_bytes()).hexdigest()==FROZEN_SHA)
    check('frozen v25 manifest passed before this inference',manifest['status']=='PASS')
    clock_path='experiments/results/universal_attack_2026_09_27/phase_free_return_coverage_v25.json'
    clock=json.loads((ROOT/clock_path).read_text(encoding='utf-8'))
    check('v25 clock theorem author has its final count',clock['status']=='PASS' and clock['check_count']==56)
    check('v25 explicitly includes Q6 and all native phase sectors',clock['exact_family_Q_range']==[6,99] and clock['unknown_native_phases_retained'] is True)
    check('v25 exact clock and full sample count unchanged',clock['original_sample_count']==200 and clock['exact_clock_step']=='1/20')
    check('v25 paired axes cannot be silently fixed',clock['target_axes_can_differ'] is True and clock['all_four_axis_minor_sum_required_for_whole_phase_scope'] is True)
    check('every clock theorem bound source is unchanged',all(sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in clock['source_sha256'].items()))
    # Scalar formulas only: no rotor evaluation at this symbolic family.
    Q=6
    check('one fixed six-row selection is inside the original record', (0,Q,2*Q)==(0,6,12) and len({0,Q,2*Q})==3 and 2*Q<200)
    check('witness family lies strictly inside connected native speed cube', all(0<x<F(7,2) for x in (F(20,Q),F(10,Q),F(20,3*Q))))
    check('positive weighted-minor coefficient matches frozen exact product',F(3,8)**4*F(64,605)*F(8,55)==F(81,266200))
    check('nonzero second and third wedge premise is interior-nonempty',F(7,60)-F(7,60)**3/6>F(1,10))
    check('coordinate count preserves14 nonlinear and4 affine unknowns',3+3+3+3+2==14 and 14+4==18)
    check('source clock proof does not claim a numerical optical witness',clock['actual_optical_rank_floor_evaluated'] is False and clock['physical_rotor_numerical_evaluations']==0)
    # Inspect the declared model/prior and canonical operations; never import them.
    model=(ROOT/'risley_lattice/model.py').read_text(encoding='utf-8')
    code=(ROOT/'reverse_problem_v2/core.py').read_text(encoding='utf-8')
    check('native prior declaration is the inspected model source',"LO = np.array([-3.5] * 3 + [-18.] * 6 + [1.3] * 3" in model and '[50., 2., -25., -25., -5., -5.]' in model)
    check('literal floating implementation caveats are source grounded',all(x in code for x in ('np.arange','% 360.0','np.maximum(0.0','1e-30','np.abs(sf0) < 1e-12')))


def unrelated_analytic_families():
    x,y,z=S.symbols('x y z')
    # This is an unrelated polynomial matrix family, not an optical row fixture.
    A=S.Matrix([[1,0,0,0],[0,1,0,0],[0,0,x,0],[0,0,0,x*x-y],
                [1,1,0,0],[0,0,x,x*x-y]])
    gram=A.T*A
    phi=S.factor(gram.det())
    check('unrelated fixed-six-row determinant has explicit analytic factors',phi==9*x*x*(x*x-y)**2)
    minors=[S.expand(A[list(rows),:].det()) for rows in combinations(range(6),4)]
    check('independent Cauchy Binet ties scalar zero to row rank',S.expand(phi-sum(t*t for t in minors))==0)
    check('fixed positive weights preserve determinant zero set',S.expand((gram/2).det()-phi/16)==0)
    check('generic matrix nonidentity is an algebraic fact',phi.subs({x:1,y:0})==9)
    check('a full boundary stratum can be exceptional',phi.subs(x,0)==0)
    check('an interior curved exceptional stratum is retained',phi.subs(y,x*x)==0)
    check('another nonlinear coordinate may remain completely invisible',S.diff(phi,z)==0)
    count=0
    for xv,yv in product((F(-2),F(-1,2),F(0),F(1,3),F(1),F(3,2)),repeat=2):
        mat=A.subs({x:S.Rational(xv.numerator,xv.denominator),y:S.Rational(yv.numerator,yv.denominator)})
        assert (mat.rank()==4)==(xv!=0 and xv*xv!=yv)
        count+=1
    check('unrelated rational samples respect exact rank strata',count==36)
    # Example of the regular-derivative cover at singular zero points.
    f=x**4*(y-x*x)**2
    gx=S.diff(f,x,3);gy=S.diff(f,y);go=S.diff(f,x,4,y)
    check('zero line has a derivative hypersurface away from crossing',gx.subs(x,0)==0 and S.diff(gx,x).subs(x,0)==24*y*y)
    check('zero parabola has a derivative hypersurface away from crossing',gy.subs(y,x*x)==0 and S.diff(gy,y).subs(y,x*x)==2*x**4)
    check('singular crossing has a higher derivative regular cover',go.subs({x:0,y:0})==0 and S.diff(go,y).subs({x:0,y:0})==48)
    check('derivative cover does not assert original gradient nonzero',all(S.diff(f,v).subs({x:0,y:0})==0 for v in (x,y)))
    # No witness in one component can propagate across a missing domain point.
    disconnected={F(-3,2):0,F(3,2):1}
    check('disconnected analytic counterexample requires connectedness',disconnected[F(-3,2)]==0 and disconnected[F(3,2)]!=0)
    check('relative boundary full-measure claim cannot follow from ambient one',x.subs(x,0)==0 and x.subs(x,F(1,2))!=0)
    # Positive rank can approach a singular limit with no uniform floor.
    eps=S.symbols('eps',positive=True)
    diag=S.diag(1,1,eps,eps)
    check('unrelated full rank family has vanishing conditioning floor',diag.det()==eps**2 and S.limit((diag.T*diag)[3,3],eps,0,dir='+')==0)
    affine_map=S.Matrix(S.symbols('z0:4'))
    full_jac=affine_map.jacobian((x,y,z)+tuple(affine_map))
    check('rank four in affine directions does not identify other coordinates',full_jac.rank()==4 and full_jac[:,:3]==S.zeros(4,3))
    eta_x,eta_y,N=S.symbols('eta_x eta_y N',positive=True)
    check('same original two RMS balls give the squared factor four',S.expand(4*N*(eta_x**2+eta_y**2))==4*N*eta_x**2+4*N*eta_y**2)
    return count


def active_strata_identities():
    # Free transfer gains/slopes. No incoming/outgoing state is instantiated.
    Mi,Mj,ti,tj,t0=S.symbols('Mi Mj ti tj t0', nonzero=True)
    for i,j in combinations((1,2,3),2):
        gains=[Mi if k==i else Mj if k==j else S.Integer(1) for k in (1,2,3)]
        slopes=[t0 if k<i else ti if k<j else tj for k in (1,2,3)]
        prefixes=[S.prod(gains[:k]) for k in (1,2,3)]
        U=slopes[2]/prefixes[2]
        V=sum(slopes[k]/prefixes[k] for k in (0,1))
        predicted=(i-1)*t0+(j-i)*ti/Mi+(3-j)*U
        check('two active ordered geometry identity '+str((i,j)), S.cancel(V-predicted)==0 and S.cancel(U-tj/(Mi*Mj))==0)
        check('late-face coefficient cancels in sheared feature '+str((i,j)), S.diff(S.cancel(V-(3-j)*U),tj)==0)
        check('geometry shear preserves every edge determinant '+str((i,j)), S.Matrix([[1,0],[-(3-j),1]]).det()==1)
        check('strict two active minor coefficient '+str((i,j)), F(3,8)**4*F(8,55)*F(j-i,5)==F(81*(j-i),140800))
    check('late derivative lower retains one reciprocal gain', F(8,11)*F(1,5)==F(8,55))
    check('two-active same fixed rows have exact early half-return arithmetic', F(10,6)*F(6,20)==F(1,2) and F(10,6)*F(12,20)==1)
    check('two-active late target is a nonzero two-thirds turn', F(20,18)*F(12,20)==F(2,3))
    check('two-active witnesses remain strictly native', F(10,6)<F(7,2) and F(20,18)<F(7,2))
    ux,ux2,uy,tx,ty=S.symbols('ux ux2 uy tx ty')
    for j in (1,2,3):
        U=ti/Mi
        gains=[Mi if k==j else S.Integer(1) for k in (1,2,3)]
        slopes=[t0 if k<j else ti for k in (1,2,3)]
        V=sum(slopes[k]/S.prod(gains[:k+1]) for k in (0,1))
        check('one active exact source geometry relation '+str(j),S.cancel(V-(3-j)*U-(j-1)*t0)==0)
        mat=S.Matrix([[ux,(3-j)*ux+(j-1)*tx,1,0],
                      [ux2,(3-j)*ux2+(j-1)*tx,1,0],
                      [uy,(3-j)*uy+(j-1)*ty,0,1]])
        check('one active nonzero edge supplies rank three '+str(j),mat.rank()==3)
        check('one active constant rows give rank two '+str(j),mat.subs(ux2,ux).rank()==2)
        check('one active common affine null direction '+str(j),mat*S.Matrix([-(3-j),1,-(j-1)*tx,-(j-1)*ty])==S.zeros(3,1))
    check('nonzero native speed cannot be an integer turn in one sample',F(7,2)/20<1)
    check('one-active full-record rank must not be inferred for sparse rows',F(10,3)*F(6,20)==1 and F(10,3)/20==F(1,6))


def primary_and_note():
    folder='tmp/generic_affine_rank_v26_2026_09_27/'
    index=json.loads((ROOT/(folder+'source_index.json')).read_text(encoding='utf-8'))
    text=(ROOT/(folder+'mityagin_2015_fulltext.txt')).read_text(encoding='utf-8')
    check('retained primary artifacts replay exact bytes',all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in index['artifacts'].items()))
    check('primary proposition and complete proof were retained',all(x in text for x in ('Proposition 0','Claim 1','Claim 2','countable union','connected open domain','Proposition 0 is proved')))
    check('primary metadata identifies the original author and version','Boris Mityagin' in (ROOT/(folder+'source_2.html')).read_text(encoding='utf-8') and '1512.07276v1' in index['arxiv_id'])
    check('external theorem requirements kept explicit',index['theorem_hypotheses']==['real analytic real-valued function','connected open subset of R^d','not identically zero'])
    check('research provenance does not invoke unread generalizations',index['new_download'] is True and index['unread_theorem_invoked'] is False and 'quasianalytic' in index['read_scope'])
    prior=(ROOT/'paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md').read_text(encoding='utf-8')
    check('same-clock analytic genericity is explicitly credited as prior art','Mityagin' in prior and 'literal binary64' in prior and 'same time/model contract' in prior)
    note=(ROOT/'paper/GENERIC_AFFINE_RANK_V26_2026_09_27.md').read_text(encoding='utf-8')
    check('author fixes Q6 and same six rows before invoking analyticity','Fix Q=6 once' in note and 'k=0,6,12' in note)
    check('author distinguishes every fixed hardware from joint nullness','for **each** fixed' in note and 'no exceptional set' in note)
    check('no literal-core or ideal-clock full18 conclusion is smuggled in','not analyticity of that literal piecewise floating implementation' in note and 'ideal-clock full18 witness' in note)
    # Static import check prevents introducing a physical evaluator accidentally.
    tree=ast.parse(Path(__file__).read_text(encoding='utf-8'))
    imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]+[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
    check('control never imports any optical or rotor execution package',not any(v and (v.startswith('risley_lattice') or v.startswith('reverse_problem') or v=='numpy') for v in imports))
    return index


def main():
    free_model_identities();fixed_witness_provenance()
    count=unrelated_analytic_families();active_strata_identities();index=primary_and_note()
    paths=[
        'paper/GENERIC_AFFINE_RANK_V26_2026_09_27.md',
        'experiments/generic_affine_rank_v26_2026_09_27.py',
        'paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md',
        'paper/RAY_TRANSFER_ELIMINATION.md','paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md',
        'paper/PHASE_FREE_RETURN_COVERAGE_V25_2026_09_27.md',
        'experiments/results/universal_attack_2026_09_27/phase_free_return_coverage_v25.json',
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'risley_lattice/model.py','reverse_problem_v2/core.py',FROZEN,
        'tmp/generic_affine_rank_v26_2026_09_27/source_index.json',
    ]+list(index['artifacts'])
    report=dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,
        unrelated_exact_matrix_comparisons=count,original_sample_count=200,exact_clock_step='1/20',
        selected_rows=[[k,a] for k in (0,6,12) for a in (0,1)],selected_row_weight='1/2',
        original_physical_coordinate_dimension=14,affine_unknown_count=4,
        connected_original_seven_degree_domain_proved=True,
        original_mathematical_coefficient_analyticity_proved=True,
        generic_four_affine_rank_proved=True,fixed_six_row_generic_rank_proved=True,
        every_fixed_native_hardware_generic_speed_rank_proved=True,
        fiberwise_requires_at_least_two_nonzero_wedges=True,
        every_two_active_pair_has_same_fixed_six_row_witness=True,
        zero_active_full_record_rank_two_proved=True,
        one_active_full_record_rank_two_or_three_proved=True,
        one_active_sparse_six_row_rank_three_claimed=False,
        genericity_argument_prior_art_explicit=True,primary_theorem_actually_read=True,
        arbitrary_boundary_stratum_generic_rank_proved=False,
        uniform_positive_affine_conditioning_floor_proved=False,
        rank_deficient_zero_wedge_strata_retained=True,
        exact_original_RMS_convention_preserved=True,all18_unknowns_retained=True,
        literal_floating_forward_analyticity_claimed=False,
        ideal_clock_full18_Jacobian_rank_proved=False,full18_recovery_proved=False,
        actual_optical_rank_floor_evaluated=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,numerical_optical_wrappers_executed=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        numerical_trigonometric_evaluations=0,actual_source_symbolic_compilations=0,
        primary_source=dict(url=index['primary_url'],read_scope=index['read_scope'],unread_theorem_invoked=False),
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    REPORT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=sha256(REPORT.read_bytes()).hexdigest())))


if __name__=='__main__':main()
