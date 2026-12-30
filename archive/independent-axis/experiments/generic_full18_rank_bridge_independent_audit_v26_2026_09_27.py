"""Independent saved-scalar and free-matrix review; no optical imports/calls."""
import ast
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import math
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/lisa_2026_09_10'
CHECKS=[]
AUTHOR='experiments/results/universal_attack_2026_09_27/generic_full18_rank_bridge_v26.json'
REPORT=ROOT/'experiments/results/universal_attack_2026_09_27/generic_full18_rank_bridge_independent_audit_v26.json'

def check(name,value):
    if not bool(value):raise AssertionError(name)
    if name in CHECKS:raise AssertionError('duplicate check')
    CHECKS.append(name)

def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))

def archive():
    author=read(ROOT/AUTHOR);local=read(BASE/'local_identifiability_all.manifest.json')
    old=read(BASE/'local_identifiability_audit.json');classification=read(BASE/'classification_all/manifest.json')
    source=BASE/'local_identifiability_all.jsonl'
    check('archive hash matches older audit and current author',digest(source)==old['source_sha256']==author['witness']['archive_sha256'])
    check('all recorded local historical source hashes current',all(digest(ROOT/p)==h for p,h in local['source_hashes'].items()))
    check('all recorded classification historical source hashes current',all(digest(ROOT/p)==h for p,h in classification['source_hashes'].items()))
    check('classified input and weighted supplement edges independently replay',digest(BASE/'classification_all/cases.jsonl')==local['source_sha256'] and digest(BASE/'local_identifiability_weighted.json')==old['weighted_sha256'])
    check('local clock contract keeps all original samples',local['n_points']==200 and local['T']==10 and local['all_prefix_samples'] is True)
    check('classification runtime metadata is not local runtime metadata', 'numpy' not in local and 'python' not in local and classification['numpy']=='2.3.5')
    check('wildcard helper lacks historical local source binding','experiments/lisa_failure_probe.py' not in local['source_hashes'])
    row=None;total=0;within=0;line_sha=None
    with source.open(encoding='utf-8') as stream:
        for number,line in enumerate(stream,1):
            item=json.loads(line);total+=1
            box=item.get('explicit_box')
            if box:
                c=item['center'];rad=box['native_radii']
                if all(F(-7)<F(c[j])-F(rad[j]) and F(c[j])+F(rad[j])<7 for j in (3,4,5)):
                    within+=1
            if item['case']==386047:
                row=item;line_sha=sha256(line.encode('utf-8')).hexdigest()
                check('selected record occurs at saved line8963',number==8963)
    check('independent seven-degree inventory and total agree',within==619 and total==15759)
    check('selected raw line hash matches author',line_sha==author['witness']['line_sha256'])
    check('selected case was not among older independent replays',row['case'] not in {r['case'] for r in old['replays']})
    # Reconstruct only scalar native metadata, never a physical state evaluator.
    lower=list(map(F,[-3.5]*3+[-18.]*6+[1.3]*3+[50.,2.,-25.,-25.,-5.,-5.]))
    upper=list(map(F,[3.5]*3+[18.]*6+[1.8]*3+[200.,15.,25.,25.,5.,5.]))
    c=list(map(F,row['center']));r=list(map(F,row['explicit_box']['native_radii']))
    check('selected all18 intervals are strictly native',len(c)==len(r)==18 and all(rr>0 and lo<cc-rr<cc+rr<hi for cc,rr,lo,hi in zip(c,r,lower,upper)))
    check('selected full wedge intervals are strictly inside7',all(-7<c[j]-r[j]<c[j]+r[j]<7 for j in (3,4,5)))
    E=row['point_defect_matrix']
    check('saved error entries are finite nonnegative exact binary numbers',len(E)==18 and all(len(v)==18 and all(type(x)is float and math.isfinite(x) and x>=0 for x in v) for v in E))
    rowsums=[sum((F(x) for x in v),F(0)) for v in E]
    maximum=max(rowsums)
    check('independent saved row sum equals claimed rational fraction',maximum==F(6474699984411139729,19342813113834066795298816))
    check('outward saved scalar and actual saved sum both strict',0<maximum<=F(row['point_defect_bound'])<1)
    check('saved positive box and all physical margin metadata pass',0<F(row['explicit_box']['beta'])<1 and F(row['explicit_box']['scaled_radius'])>0 and all(F(v)>0 for margins in (row['point_margins'],row['explicit_box']['margins']) for v in margins.values()))
    check('essential replay matrices are actually absent',all(k not in row for k in ('C','preconditioner','Jm','Jr','box_defect_matrix')) and len(row['preconditioner_sha256'])==64)
    match=None
    for line in (BASE/'classification_all/cases.jsonl').open(encoding='utf-8'):
        item=json.loads(line)
        if item['case']==row['case']:match=item;break
    check('selected center is unmodified classification metadata',match is not None and match['truth']==row['center'] and match['seed0']==row['seed0'])
    gen=(ROOT/'experiments/local_identifiability_audit.py').read_text()
    fm=(ROOT/'risley_lattice/fmodel.py').read_text();iv=(ROOT/'risley_lattice/ivx.py').read_text()
    kernel=(ROOT/'risley_lattice/certify_det.py').read_text()
    check('source uses full18 defect after untrusted pinv proposal',all(t in gen for t in ('np.linalg.pinv','Em=C@J-np.eye(18)','point_defect_matrix=E.tolist()','mask=np.ones(200,bool)')))
    check('explicit box proof bounds same scaled Jacobian',all(t in kernel for t in ('Eabs >= |C [J_s](X) - I|','np.asarray(r_scaled) * RG','Jsm = Jm[rmask] * RG[None, :]')))
    check('clock constructor and zero radius are explicit source facts','np.arange(0, time_limit, time_limit / n_points)[:n_points]' in fm and 'tc = IvDual.const(t, K)' in fm)
    check('representation radius is not an automatic clock certificate','exact=False adds a 4-ulp representation radius (pi)' in fm and '# sample times: exact data' in fm)
    check('all three deterministic arithmetic assumptions retained',all(t in iv for t in ('A-fp','A-libm','A-blas','not formally verified')))
    check('author does not assert a self-contained replay',author['self_contained_optical_certificate_replayed'] is False and author['trusted_archived_computation_dependency_required'] is True)
    check('author refuses ideal grid transfer and global recovery',author['exact_rational_clock_full18_witness_verified'] is False and author['full18_recovery_proved'] is False)
    check('author source hashes replay freshly',all(digest(ROOT/p)==h for p,h in author['source_sha256'].items()))
    return author

def independent_matrix_controls():
    # Dense row shear plus affine overlap, not an optical or observation matrix.
    n=18
    u=S.ones(n,1);v=S.Matrix([1 if i%2==0 else -1 for i in range(n)])
    T=S.eye(n)+u*v.T
    check('independent dense row shear is invertible exactly', (v.T*u)[0]==0 and T*(S.eye(n)-u*v.T)==S.eye(n))
    W=S.diag(*[S.Rational(i%4+2,3) for i in range(n)])
    A=T[:,:4];C=T[:,4:]
    L=S.Matrix(4,14,lambda i,j:S.Rational(((i+3)*(j+2))%9-4,7))
    B=C+A*L;G=A.T*W*A
    P=S.eye(n)-A*G.inv()*A.T*W
    check('weighted projector kills the actual four affine columns',P*A==S.zeros(n,4))
    check('weighted projector idempotence and adjoint are exact',P*P==P and P.T*W==W*P)
    H=B.T*W*A;Q=B.T*W*B
    R=Q-H*G.inv()*H.T
    check('Schur complement equals independent projected residual Gram',R==(P*B).T*W*(P*B))
    check('affine overlap cancels but fourteen independent columns survive',R==(P*C).T*W*(P*C) and R.det()>0)
    tilde=G.det()*Q-H*G.adjugate()*H.T
    check('adjugate numerator has the required positive factor',tilde==G.det()*R)
    # det([B,A])=det(T) times an even column permutation and a unit shear.
    expected=S.prod(W[i,i] for i in range(n))
    check('independent full18 determinant from row shear agrees',G.det()*R.det()==expected)
    check('fourteen projected dimensions force denominator exponent13',tilde.det()==G.det()**13*expected)
    K=S.eye(n);K[14:18,:14]=-G.inv()*H.T
    J=B.row_join(A)
    check('independent full block congruence has exact signs',K.T*(J.T*W*J)*K==S.diag(R,G))
    E=S.eye(14);E[0,0]=0
    trap=C*E+A*L
    Rtrap=trap.T*W*trap-trap.T*W*A*G.inv()*A.T*W*trap
    check('hidden interior projected loss leaves affine Gram positive',G.det()>0 and Rtrap.rank()==13 and trap.row_join(A).rank()==17)
    blind=A*L
    check('full affine rank alone can leave all nonlinear information absent',blind.row_join(A).rank()==4 and blind.T*W*blind-blind.T*W*A*G.inv()*A.T*W*blind==S.zeros(14,14))
    badA=A.copy();badA[:,3]=S.zeros(18,1)
    check('missing affine column prevents full18 despite14 available derivatives',badA.rank()==3 and C.row_join(badA).rank()==17)
    check('positive determinant requires the PSD premise',S.diag(-1,-1).det()>0 and S.diag(-1,-1)[0,0]<0)
    D=S.diag(S.Rational(1,3),S.Rational(2,5),S.Rational(7,9),S.Rational(11,13))
    check('invertible native coordinate scales preserve affine rank', (A*D).rank()==4)
    # Generic defect facts, distinct from the saved optical computation.
    Esmall=S.Matrix([[S.Rational(1,8),S.Rational(1,16)],[S.Rational(1,32),S.Rational(1,4)]])
    check('generic contraction defect implies positive nonsingularity reserve',max(sum(abs(x) for x in Esmall.row(i)) for i in range(2))<1 and (S.eye(2)-Esmall).det()>0)
    check('strict defect threshold cannot include equality', (S.eye(2)-S.diag(1,0)).det()==0)
    return 18

def main():
    author=archive();size=independent_matrix_controls()
    note=(ROOT/'paper/GENERIC_FULL18_RANK_BRIDGE_V26_2026_09_27.md').read_text(encoding='utf-8')
    check('author states no local-to-global or clock equivalence inference','not global uniqueness' in note and 'self-contained replayable' in note and 'not asserted to be exactly uniform' in note)
    imports=[]
    tree=ast.parse(Path(__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):imports.extend(a.name for a in node.names)
        elif isinstance(node,ast.ImportFrom):imports.append(node.module)
    check('independent audit imports no optical or archive generator',not any(x and (x.startswith('risley') or x.startswith('reverse_problem') or x.startswith('experiments') or x=='numpy') for x in imports))
    paths=[
        'paper/GENERIC_FULL18_RANK_BRIDGE_INDEPENDENT_AUDIT_V26_2026_09_27.md',
        'experiments/generic_full18_rank_bridge_independent_audit_v26_2026_09_27.py',
        AUTHOR,
    ]+list(author['source_sha256'])
    report=dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,
        independent_dense_matrix_dimension=size,
        exact_archived_scalar_and_containment_checks_passed=True,
        historical_source_subset_binding_verified=True,
        historical_environment_and_unhashed_dependencies_still_trusted=True,
        self_contained_optical_certificate_replayed=False,
        same_stored_clock_conclusion_requires_archived_execution_contract=True,
        exact_k20_full18_witness_independently_verified=False,
        projected14_Schur_and_adjugate_algebra_verified=True,
        nonlinear_rank_not_inferred_from_affine_rank=True,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        full18_recovery_proved=False,numerical_optical_wrappers_executed=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        optical_certificate_kernel_calls=0,archived_audit_reruns=0,
        original_clock_arrays_reconstructed=0,
        source_sha256={p:digest(ROOT/p) for p in paths})
    REPORT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=digest(REPORT))))

if __name__=='__main__':main()
