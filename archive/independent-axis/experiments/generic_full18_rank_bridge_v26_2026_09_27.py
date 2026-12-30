"""Read-only archival provenance/scalar containment; free Schur algebra only.

No optical module is imported. No archived generator, certificate kernel,
Jacobian, clock array, rotor, observation or optical expression is evaluated.
Stored centers are read solely as certificate metadata for exact containment.
"""
import ast
from fractions import Fraction as F
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/lisa_2026_09_10'
REPORT=ROOT/'experiments/results/universal_attack_2026_09_27/generic_full18_rank_bridge_v26.json'
CHECKS=[]
EXPECTED_ARCHIVE='c78dbc0ed0654b2ded5a22988f3c230522819383d55acc55f8ad740d0229a793'
CASE=386047


def check(name,condition):
    if not condition:raise AssertionError(name)
    CHECKS.append(name)


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))


def literal(node):
    """Narrow AST reader for native literal lists, never a Python eval."""
    if isinstance(node,ast.Constant):return node.value
    if isinstance(node,ast.List):return [literal(x) for x in node.elts]
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return -literal(node.operand)
    if isinstance(node,ast.BinOp):
        if isinstance(node.op,ast.Add):return literal(node.left)+literal(node.right)
        if isinstance(node.op,ast.Mult):return literal(node.left)*literal(node.right)
    raise ValueError('unsupported metadata literal')


def native_metadata():
    tree=ast.parse((ROOT/'risley_lattice/model.py').read_text())
    values={}
    for node in tree.body:
        if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
        name=node.targets[0].id
        if name in ('LO','HI'):
            assert isinstance(node.value,ast.Call)
            values[name]=literal(node.value.args[0])
        elif name in ('T_PTS','T_OBS','SRC','THK','N_PAR','NAMES'):
            values[name]=literal(node.value)
    return values


def archive_checks():
    local_manifest=read(BASE/'local_identifiability_all.manifest.json')
    classification_manifest=read(BASE/'classification_all/manifest.json')
    audit=read(BASE/'local_identifiability_audit.json')
    archive=BASE/'local_identifiability_all.jsonl'
    check('entire archived certificate file matches recorded audit hash',digest(archive)==EXPECTED_ARCHIVE==audit['source_sha256'])
    check('weighted supplement still matches its saved independent audit hash',digest(BASE/'local_identifiability_weighted.json')==audit['weighted_sha256'])
    for label,m in (('local',local_manifest),('classification',classification_manifest)):
        check(label+' generation source hashes all current',all(digest(ROOT/p)==h for p,h in m['source_hashes'].items()))
    check('complete local manifest includes rigorous generator and interval kernels',set(local_manifest['source_hashes'])=={'experiments/local_identifiability_audit.py','risley_lattice/fmodel.py','risley_lattice/certify_det.py','risley_lattice/ivx.py'})
    check('classification provenance binds canonical model and physical implementation',{'risley_lattice/model.py','reverse_problem_v2/core.py'}<=set(classification_manifest['source_hashes']))
    check('local source dataset SHA equals actual prior classification file',digest(BASE/'classification_all/cases.jsonl')==local_manifest['source_sha256'])
    check('local certificate contract is full200 T10 with all prefix samples',local_manifest['n_points']==200 and local_manifest['T']==10 and local_manifest['all_prefix_samples'] is True)
    check('saved theorem specifies an outward defect rather than numerical rank heuristic','Outward-rounded' in local_manifest['criterion'] and 'C J_scaled - I' in local_manifest['criterion'])
    check('saved independent audit is full population plus eighteen selected replays',audit['total']==15759 and audit['explicit_injective_boxes']==15759 and len(audit['replays'])==18)
    meta=native_metadata()
    check('source metadata original coordinates and physical dimensions',meta['T_PTS']==200 and meta['T_OBS']==10 and meta['N_PAR']==18 and meta['SRC']==6 and meta['THK']==3 and len(meta['NAMES'])==18)
    lo=list(map(F,meta['LO']));hi=list(map(F,meta['HI']))
    check('glass endpoints are original binary rationals',lo[9]==F(5854679515581645,4503599627370496) and hi[9]==F(8106479329266893,4503599627370496))
    selected=None;line_hash=None;line_number=None;inside=0;total=0;ids=set()
    for number,line in enumerate(archive.open(encoding='utf-8'),1):
        r=json.loads(line);total+=1;ids.add(r['case']);box=r.get('explicit_box')
        if box:
            c=tuple(map(F,r['center']));rad=tuple(map(F,box['native_radii']))
            if all(abs(c[j])+rad[j]<7 for j in (3,4,5)):
                assert all(rad[j]>0 and lo[j]<c[j]-rad[j]<c[j]+rad[j]<hi[j] for j in range(18))
                assert len(r['point_defect_matrix'])==18 and all(len(row)==18 for row in r['point_defect_matrix'])
                assert max(sum(map(F,row)) for row in r['point_defect_matrix'])<1
                inside+=1
        if r['case']==CASE:
            selected=r;line_number=number;line_hash=sha256(line.encode()).hexdigest()
    check('archived population has no duplicate identity and expected total',total==len(ids)==15759)
    check('read-only seven-degree metadata inventory has 619 ordinary boxes',inside==619)
    check('selected original record identity and location',selected is not None and line_number==8963 and selected['seed0']==424242)
    check('selected archived certificate is not claimed independently replayed',CASE not in {r['case'] for r in audit['replays']})
    r=selected;c=tuple(map(F,r['center']));box=r['explicit_box'];radii=tuple(map(F,box['native_radii']))
    E=r['point_defect_matrix']
    check('saved defect matrix is eighteen by eighteen finite nonnegative',len(E)==18 and all(len(row)==18 and all(type(v) is float and isfinite(v) and v>=0 for v in row) for row in E))
    sums=tuple(sum(map(F,row)) for row in E);maximum=max(sums)
    check('exact binary defect maximum matches reported rational scalar',maximum==F(6474699984411139729,19342813113834066795298816))
    check('recorded outward scalar bound dominates exact E row sum',0<maximum<=F(r['point_defect_bound'])<1)
    check('saved nonzero box has strict defect below one',0<F(box['scaled_radius']) and 0<F(box['beta'])<1 and min(radii)>0)
    check('whole saved certificate box strictly inside all native priors',all(lo[j]<c[j]-radii[j]<c[j]+radii[j]<hi[j] for j in range(18)))
    check('whole saved certificate box strictly inside seven-degree wedge cube',all(-7<c[j]-radii[j]<c[j]+radii[j]<7 for j in (3,4,5)))
    check('saved point and box physical margin lower bounds strictly positive',all(F(v)>0 for margins in (r['point_margins'],box['margins']) for v in margins.values()))
    check('preconditioner hash preserved but preconditioner and Jacobian arrays absent',r['preconditioner_sha256']=='4567d4e9308d6d6c9dfea4b2d364962675d184c91259e8395e668afec0ace391' and all(k not in r for k in ('preconditioner','C','Jm','Jr','box_defect_matrix')))
    classified=None
    for line in (BASE/'classification_all/cases.jsonl').open(encoding='utf-8'):
        x=json.loads(line)
        if x['case']==CASE:classified=x;break
    check('selected center matches original classified metadata without regeneration',classified is not None and classified['seed0']==r['seed0'] and classified['truth']==r['center'] and classified['physical']['status']=='certified_admissible')
    generator=(ROOT/'experiments/local_identifiability_audit.py').read_text()
    fmodel=(ROOT/'risley_lattice/fmodel.py').read_text()
    kernel=(ROOT/'risley_lattice/certify_det.py').read_text()
    arithmetic=(ROOT/'risley_lattice/ivx.py').read_text()
    topology=(ROOT/'paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md').read_text()
    check('generation source explicitly saves E and invokes whole-box kernel','point_defect_matrix=E.tolist()' in generator and '_box_E(C,Ca,x,np.full(18,radius),mask,400)' in generator and 'mask=np.ones(200,bool)' in generator)
    check('source kernel asserts elementwise outward optical Jacobian contract','Eabs >= |C [J_s](X) - I|' in kernel and 'forward_iv(x18, np.asarray(r_scaled) * RG' in kernel)
    check('stored clock is inserted as exact data with no radius','np.arange(0, time_limit, time_limit / n_points)[:n_points]' in fmodel and 'tc = IvDual.const(t, K)' in fmodel and '# sample times: exact data' in fmodel)
    check('mathematical model explicitly separates original floating guard effects','fp guards of core, not' in fmodel and 'part of the mathematical model' in fmodel)
    check('deterministic arithmetic assumptions remain explicit',all(k in arithmetic for k in ('A-fp','A-libm','A-blas','closed-source libm is not formally verified')))
    check('same-clock analytic genericity and ideal-grid warning credited to prior','One full-rank witness propagates a generic statement' in topology and 'literal binary64' in topology and 'ideal k/20 grid' in topology)
    check('predecessor runtime metadata retained without local runtime attestation',classification_manifest['numpy']=='2.3.5' and '3.12.14' in classification_manifest['python'])
    check('local manifest does not record runtime versions','numpy' not in local_manifest and 'python' not in local_manifest)
    check('wildcard helper remains outside historical local source hash subset','lisa_failure_probe import *' in generator and 'experiments/lisa_failure_probe.py' not in local_manifest['source_hashes'])
    check('read-only process has not imported any optical execution module',not any(name.startswith(('risley_lattice','reverse_problem_v2')) for name in sys.modules))
    return dict(case=CASE,seed0=r['seed0'],line_number=line_number,line_sha256=line_hash,
        archive_sha256=EXPECTED_ARCHIVE,point_defect_exact_row_sum=str(maximum),
        saved_point_defect_upper_binary_rational=str(F(r['point_defect_bound'])),
        saved_box_defect_upper_binary_rational=str(F(box['beta'])),
        minimum_native_interior_slack=str(min(min(c[j]-radii[j]-lo[j],hi[j]-c[j]-radii[j]) for j in range(18))),
        minimum_seven_degree_wedge_slack=str(min(7-abs(c[j])-radii[j] for j in (3,4,5))),
        preconditioner_sha256=r['preconditioner_sha256'],separate_archived_replay_available=False,
        preconditioner_values_retained=False,jacobian_enclosure_retained=False,
        stored_clock_array_retained=False,clock_source='np.arange(0,10.0,10.0/200)[:200]',
        trusted_archived_computation_required=True,arithmetic_assumptions=['A-fp','A-libm','A-blas'])


def projected_controls():
    # Unrelated matrix families: no optical coefficients or parameter values.
    D=S.Matrix([[2,1,0,1],[0,3,1,0],[1,0,2,-1],[0,1,0,2]])
    L=S.Matrix(4,14,lambda i,j:S.Rational(((i+2)*(j+3))%7-3,5))
    q=S.symbols('q',real=True)
    A=D.col_join(S.zeros(14,4));tail=S.diag(q,*[S.Rational(i+2,3) for i in range(13)])
    B=(D*L).col_join(tail)
    weights=[S.Rational(2 if i%2==0 else 3,5) for i in range(18)]
    W=S.diag(*weights);G=A.T*W*A;H=B.T*W*A;Q=B.T*W*B
    R=(Q-H*G.inv()*H.T).applyfunc(S.cancel)
    expected=tail.T*S.diag(*weights[4:])*tail
    check('independent projected fourteen-column Schur identity',R==expected and R.shape==(14,14))
    Rtilde=(G.det()*Q-H*G.adjugate()*H.T).applyfunc(S.cancel)
    check('division-free projected numerator preserves shared columns',Rtilde==G.det()*expected)
    check('fourteen-dimensional determinant exponent is thirteen',S.cancel(Rtilde.det()/G.det()**13-G.det()*expected.det())==0)
    J=B.row_join(A)
    check('original full weighted Gram determinant matches projected criterion',S.cancel((J.T*W*J).det()-G.det()*expected.det())==0)
    check('free generic regular case has full eighteen-column rank',J.subs(q,S.Rational(2,3)).rank()==18)
    check('hidden projected rank loss persists despite positive affine Gram',G.det()>0 and J.subs(q,0).rank()==17 and R.subs(q,0).det()==0)
    Bblind=A*L
    check('affine rank alone does not supply any nonlinear rank',A.rank()==4 and Bblind.row_join(A).rank()==4 and (Bblind.T*W*Bblind-Bblind.T*W*A*G.inv()*A.T*W*Bblind)==S.zeros(14,14))
    deficient=A.copy();deficient[:,3]=S.zeros(18,1)
    check('lost affine coordinate precludes full eighteen-column rank',deficient.rank()==3 and B.subs(q,1).row_join(deficient).rank()==17)
    T=S.eye(18);T[14:18,0:14]=-G.inv()*H.T
    transformed=(T.T*(J.T*W*J)*T).applyfunc(S.cancel)
    check('block square completion gives projected Gram plus original affine Gram',transformed==S.diag(expected,G))
    check('no empirical data or observed record enters projected criterion',set().union(*(entry.free_symbols for entry in transformed))=={q})


def main():
    witness=archive_checks();projected_controls()
    paths=(
        'paper/GENERIC_FULL18_RANK_BRIDGE_V26_2026_09_27.md',
        'experiments/generic_full18_rank_bridge_v26_2026_09_27.py',
        'experiments/results/lisa_2026_09_10/local_identifiability_all.jsonl',
        'experiments/results/lisa_2026_09_10/local_identifiability_all.manifest.json',
        'experiments/results/lisa_2026_09_10/local_identifiability_all.summary.json',
        'experiments/results/lisa_2026_09_10/local_identifiability_audit.json',
        'experiments/results/lisa_2026_09_10/local_identifiability_weighted.json',
        'experiments/results/lisa_2026_09_10/classification_all/manifest.json',
        'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl',
        'experiments/local_identifiability_audit.py','experiments/audit_local_identifiability.py',
        'experiments/lisa_failure_probe.py','experiments/CLOSURE_WORK.md',
        'risley_lattice/fmodel.py','risley_lattice/certify_det.py','risley_lattice/ivx.py',
        'risley_lattice/model.py','reverse_problem_v2/core.py',
        'paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'paper/PHASE_FREE_RETURN_COVERAGE_V25_2026_09_27.md')
    check('original archive unchanged during metadata inspection',digest(BASE/'local_identifiability_all.jsonl')==EXPECTED_ARCHIVE)
    report=dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,witness=witness,
        archived_seven_degree_box_inventory=619,
        archived_rank_evidence_source_authenticated=True,
        historical_generation_dependencies_fully_hashed=False,
        local_runtime_versions_retained=False,
        classification_runtime_not_local_run_attestation=True,
        exact_saved_defect_condition_scalar_replayed=True,
        archived_optical_computation_reexecuted=False,
        self_contained_optical_certificate_replayed=False,
        trusted_archived_computation_dependency_required=True,
        same_stored_clock_generic_full18_local_rank_under_archive_contract=True,
        exact_rational_clock_full18_witness_verified=False,
        exact_rational_clock_generic_full18_conclusion_proved=False,
        new_generic_zero_set_theorem_claimed=False,
        projected14_actual_column_criterion_verified=True,
        full18_generic_rank_without_archived_dependency_proved=False,
        source_binding_verified=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        optical_certificate_kernel_calls=0,archived_audit_reruns=0,
        source_sha256={p:digest(ROOT/p) for p in paths})
    REPORT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=digest(REPORT))))


if __name__=='__main__':main()
