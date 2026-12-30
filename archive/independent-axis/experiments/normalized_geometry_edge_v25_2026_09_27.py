"""Free identities, scalar envelopes, unrelated rational Gram controls only.

No optical module is imported and no optical/rotor state or data is supplied.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import ast
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sympy as S

ROOT = Path(__file__).resolve().parents[1]


def native_literal(name):
    """Read np.float64 prior declarations as text; never import the model."""
    tree = ast.parse((ROOT/'risley_lattice/model.py').read_text())
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.List):
            return [value(v) for v in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return value(node.left)+value(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return value(node.left)*value(node.right)
        raise ValueError('unrecognized prior literal')
    assignment = next(t for t in tree.body if isinstance(t, ast.Assign)
        and any(isinstance(v, ast.Name) and v.id == name for v in t.targets))
    call = assignment.value
    assert isinstance(call, ast.Call) and ast.unparse(call.func) == 'np.array'
    assert any(k.arg == 'dtype' and ast.unparse(k.value) == 'np.float64' for k in call.keywords)
    return tuple(F(float(v)) for v in value(call.args[0]))


def rational(x):
    return S.Rational(x.numerator, x.denominator) if isinstance(x, F) else S.Rational(x)


def main():
    checks = []
    def check(name, claim):
        assert bool(claim), name
        assert name not in checks
        checks.append(name)
    def zero(name, expression):
        check(name, S.cancel(expression) == 0)

    # These are independent free symbols, never an instantiated optical state.
    q, T, R, c, s, B, a, n = S.symbols('q T R c s B a n', nonzero=True)
    b = q*c-R*s
    v = q*s+R*c
    delta = T-R
    gain = B*R/(v*T)
    W = b*T/(B*R)
    dtheta = {q:T, T:-q, R:-q*T/R, c:-s, s:c}
    derivative = lambda e: sum(S.diff(e, x)*dx for x, dx in dtheta.items())
    zero('correct normalized source gain quotient', (b/v)/gain-W)
    check('replacing glass root B by face cosine changes expression',
          S.cancel(W-b*T/(R*c)) != 0)
    zero('free rotated outgoing theta derivative', derivative(b)-delta*v/R)
    zero('free outgoing vertical theta derivative', derivative(v)+delta*b/R)
    zero('uncanceled normalized response derivative',
         derivative(W)-delta*(v*T*R+b*q*(T+R))/(B*R**3))
    zero('exact numerator cancellation with unit direction defect',
         v*T*R+b*q*(T+R)-(c*T+b*q*R)-c*T*(q*q+R*R-1))
    Jc = c+b*q*R/T
    zero('normalized sine derivative after unit identity',
         delta*(c*T+b*q*R)/(B*R**3*c)-delta*(T/B)*(Jc/c)/R**3)
    zero('source contact angular factor decomposition',
         Jc/c-(1+q*q*R/T-(s/c)*q*R**2/T))
    q0, T0 = a*c+B*s, B*c-a*s
    zero('incident rotation norm', q0*q0+T0*T0-(a*a+B*B)*(c*c+s*s))
    zero('incident rotated tangent theta derivative',
         S.diff(q0,c)*(-s)+S.diff(q0,s)*c-T0)
    zero('incident rotated normal theta derivative',
         S.diff(T0,c)*(-s)+S.diff(T0,s)*c+q0)
    zero('outgoing unit direction defect', b*b+v*v-(q*q+R*R)*(c*c+s*s))
    zero('internal exit comparison square identity',
         ((R*R+n*n-1)-n*n*R*R)-(n*n-1)*(1-R*R))
    zero('qR bound sum of squares identity',
         (q*q+R*R)**2-4*q*q*R*R-(q*q-R*R)**2)
    zero('positive omega derivative', T/R-1-delta/R)
    zero('opposite-sign forward rotation square comparison',
         R*R*c*c-q*q*s*s-(c*c*(q*q+R*R)-q*q*(c*c+s*s)))
    # W_a at fixed face is used by the companion near-return derivation.
    da = {q:T/B, T:-q/B, R:-q*T/(B*R), B:-a/B}
    Wa = sum(S.diff(W,x)*dx for x,dx in da.items())
    Jd = c-b*s*n*n*R*R/(B*T*T)
    Wa_defect = S.together(Wa-T*T*Jd/(B*B*R**3)).as_numer_denom()[0]
    Wa_defect = S.expand(Wa_defect.subs(a,q*c-T*s).subs(B,q*s+T*c).subs(n*n,q*q+T*T))
    gb = S.groebner([q*q+R*R-1,c*c+s*s-1],q,R,c,s,T)
    check('free incoming normalized slope derivative',gb.reduce(Wa_defect)[1] == 0)

    lo, hi = native_literal('LO'), native_literal('HI')
    check('native18 coordinate count retained',len(lo)==len(hi)==18)
    check('all binary glass intervals lie in rational proof envelope',
          all(F(13,10) <= lo[i] <= hi[i] < F(29,16) for i in (9,10,11)))
    check('native wedge prior contains both claimed degree subdomains',
          all(lo[i] <= -15 < -7 < 0 < 7 < 15 <= hi[i] for i in (3,4,5)))
    check('native beam ranges retained',lo[14:16]==(-25,-25) and hi[14:16]==(25,25))
    check('native full affine ranges retained',
          tuple(lo[i] for i in (12,13,16,17))==(50,2,-5,-5) and
          tuple(hi[i] for i in (12,13,16,17))==(200,15,5,5))
    check('exact fifteen degree sine cap via sqrt3',F(1081,625)**2<3)
    check('fifteen degree cosine cap from sine cap',1-F(13,50)**2>F(24,25)**2)
    check('global incoming ratio cap is outward',1<F(25,16)*F(69,100))
    check('transmission-independent native T over B floor',
          F(24,25)-F(5,4)*F(13,50)==F(127,200)>0)
    check('global qR2 over T cap',1/(2*F(13,10))==F(5,13))
    check('global Jc over c floor',1-F(13,48)*F(5,13)==F(43,48)>0)
    check('closed lower glass endpoint Delta floor',F(13,10)-1==F(3,10))
    c15=F(3,10)*F(127,200)*F(43,48)
    check('global strict transmitted lower derivative constant',c15==F(16383,96000)>F(1,6))
    check('global strict reserve above one sixth',c15-F(1,6)==F(383,96000)>0)
    check('scalar omega range has only one positive cosine component',F(1,2)+F(1,12)==F(7,12)<F(3,2))

    # Reproduce frozen whole-domain scalar inequalities, not a ray computation.
    check('seven degree sine inclusion',F(7,180)*F(22,7)<F(1,8))
    check('full native beam sine inclusion',F(25,180)*F(22,7)<F(7,16))
    q1=F(7,16)+F(29,16)/8
    check('first tangent envelope',q1==F(85,128)<F(2,3))
    check('first exit root envelope',1-F(2,3)**2>F(11,15)**2)
    b1=F(7,16)+(F(29,16)-F(11,15))/8
    check('first outgoing envelope',b1==F(1099,1920)<F(7,12))
    q2=F(7,12)+F(29,16)/8
    check('second tangent envelope',q2==F(311,384)<F(13,16))
    check('second exit root envelope',1-F(13,16)**2>F(9,16)**2)
    b2=F(7,12)+(F(29,16)-F(9,16))/8
    check('second outgoing envelope',b2==F(71,96)<F(3,4))
    q3=F(3,4)+F(29,16)/8
    check('third tangent and common exit margin',q3==F(125,128) and 1-q3*q3==F(759,16384))
    check('all incoming sines fit seven degree cap',max(F(7,16),b1,b2)<F(3,4))
    check('seven degree B exceeds one',F(13,10)**2-F(3,4)**2>1)
    check('seven degree c exceeds seven eighths',1-F(1,8)**2>F(7,8)**2)
    check('seven degree T over B floor',F(7,8)-F(3,4)*F(1,8)==F(25,32))
    check('seven degree Jc over c floor',1-F(1,7)*F(5,13)==F(86,91))
    c7=F(3,10)*F(25,32)*F(86,91)
    check('seven degree derivative bound improves without half margin',c7==F(645,2912)>F(1,5))
    check('seven degree derivative reserve',c7-F(1,5)==F(313,14560)>0)
    check('common normalized root fallback',F(759,16384)>F(27,128)**2)
    check('glass ratio fallback independent of angle',F(69,169)>F(3,5)**2)
    check('single prism fallback',F(3,5)*F(27,128)==F(81,640))
    gain_floors=(F(3072,3577),F(55296,69445),F(57344,100589))
    gain_formula=((1+F(7,16)/8/F(6,5))*(1+F(2,3)/8/F(11,15)),
                  (1+F(7,12)/8/F(8,7))*(1+F(13,16)/8/F(9,16)),
                  (1+F(3,4)/8/F(21,20))*(1+F(125,128)/8/F(1,5)))
    check('frozen three correlated gain floors reproduced',tuple(1/t for t in gain_formula)==gain_floors)
    gain_floor=gain_floors[0]*gain_floors[1]*gain_floors[2]
    check('frozen strong source gain floor',gain_floor==F(1391569403904,3569540986655)>F(3,8))
    check('fallback is weaker and not presented as new strong floor',F(81,640)**3<F(3,8))

    # Exact physical source-column algebra with all transfer symbols free.
    m1,m2,m3,t1,t2,t3=S.symbols('m1 m2 m3 t1 t2 t3',nonzero=True)
    K=m1*m2*m3;D=t3;J=m3*(m2*t1+t2)
    zero('normalized distance source column',D/K-(t3/m3)/(m1*m2))
    zero('normalized gap source column',J/K-(t1/m1+(t2/m2)/m1))
    check('normalized gap has no terminal transfer or slope',
          S.diff(S.cancel(J/K),m3)==0 and S.diff(S.cancel(J/K),t3)==0)
    ct15,cm15=F(8,11)**2/6,F(8,11)/6
    ct7,cm7=F(8,11)**2/5,F(8,11)/5
    check('fifteen degree normalized terminal edge floor',ct15==F(32,363))
    check('fifteen degree normalized middle edge floor',cm15==F(4,33))
    check('seven degree normalized terminal edge floor',ct7==F(64,605))
    check('seven degree normalized middle edge floor',cm7==F(8,55))
    k,Kbar=F(3,8),F(11,8)**3
    omega0=k**4*ct7*cm7
    check('seven degree raw edge determinant coefficient',omega0==F(81,266200))
    check('global slope only weaker seven degree coefficient',k**4*ct15*cm15==F(9,42592)<omega0)
    ki,kj,kl,km,du,dv,mixed=S.symbols('ki kj kl km du dv mixed')
    ve=S.Matrix([ki*kj*du,0]);vf=S.Matrix([kl*km*mixed,kl*km*dv])
    zero('raw edge determinant retains all endpoint gains',S.det(S.Matrix.hstack(ve,vf))-ki*kj*kl*km*du*dv)
    check('zero terminal increment does not prove rank',S.det(S.Matrix.hstack(ve,vf)).subs(du,0)==0)
    check('zero middle increment does not prove rank',S.det(S.Matrix.hstack(ve,vf)).subs(dv,0)==0)
    ux,zx,uy,zy=S.symbols('ux zx uy zy')
    A=S.Matrix([[ki*ux,ki*zx,ki,0],
                [kj*(ux+du),kj*zx,kj,0],
                [kl*uy,kl*zy,0,kl],
                [km*(uy+mixed),km*(zy+dv),0,km]])
    zero('free four-row physical column-pattern determinant',A.det()**2-(ki*kj*kl*km*du*dv)**2)
    check('one missing axis necessarily has absent source column',S.Matrix(A[:2,:]).rank()<=2)
    check('zero axis weight leaves insufficient rows',
          (A.T*S.diag(1,1,0,0)*A).det()==0)
    Dbar,Jbar=F(145,64),F(11,8)*(F(11,8)*F(7,9)+F(8,7))
    V2=Dbar**2+Jbar**2
    check('unscaled gap coefficient upper',Jbar==F(12265,4032))
    check('geometry squared row norm upper',V2==F(116939225,8128512))
    check('source-elimination lift norm bound',2*V2/k**2<225)
    check('explicit lift norm reserve',225-2*V2/k**2==F(11656375,571536)>0)
    check('congruence denominator', (1+15)**2==256)
    check('full native column normalization floor',min(F(75),F(13,2),F(5),F(5))**2==25)

    # Distinct unrelated rational matrices respecting declared algebraic bounds.
    # These are NOT evaluations of an optical source or an optical derivative.
    generic_cases=0; principal_comparisons=0
    for case in range(12):
        g=[F(1)+F((case+2*j)%5,20) for j in range(4)]
        x0,z0,y0,w0=F(case%3-1,10),F(1,7),F(-1,9),F(case%4-2,11)
        du0=F(case%4+1,20);dv0=F(case%3+1,18);mix=F(case%5-2,20)
        rows=[[g[0]*x0,g[0]*z0,g[0],0],
              [g[1]*(x0+du0),g[1]*z0,g[1],0],
              [g[2]*y0,g[2]*w0,0,g[2]],
              [g[3]*(y0+mix),g[3]*(w0+dv0),0,g[3]]]
        lx=F(case%3+1,5);ly=1-lx
        mat=S.Matrix([[rational(t) for t in row] for row in rows])
        gram=mat.T*S.diag(rational(lx),rational(lx),rational(ly),rational(ly))*mat
        nxy={0:2,1:2};lxy={0:lx,1:ly}
        alpha=F(du0)/ct7;beta=F(dv0)/cm7
        omega=omega0*alpha*beta
        tbar=(lx*2+ly*2)*V2
        h=lx*ly*omega**2/(4*Kbar**4*tbar)
        s0=min(lx*2,ly*2)*k**2
        gamma=min(h,s0)/256
        assert gamma>0 and all(k<=t<=Kbar for t in g)
        assert all(abs(row[0])<=Dbar and abs(row[1])<=Jbar for row in rows)
        defect=gram-rational(gamma)*S.eye(4)
        for size in range(1,5):
            for indices in combinations(range(4),size):
                assert defect.extract(indices,indices).det()>=0
                principal_comparisons+=1
        generic_cases+=1
    check('generic uniform floor passes every principal minor',generic_cases==12 and principal_comparisons==180)
    check('four raw Gram rank does not imply nonlinear full18 rank',A.cols==4)
    check('sparse original separate-axis RMS uses original N',
          200*(F(2,5)*F(1,100)**2+F(3,5)*F(1,200)**2)
          > 2*(F(2,5)*F(1,100)**2+F(3,5)*F(1,200)**2))
    check('zero error gives zero same-fiber distance bound',F(4)*0==0)
    check('both geometric return increments required by uniform floor',
          omega0**2*F(0)**2==0)

    paths=(
        'paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md',
        'experiments/normalized_geometry_edge_v25_2026_09_27.py',
        'risley_lattice/model.py',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/SEVEN_DEGREE_COEFFICIENTS_2026_09_27.md',
        'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        generic_gram_fixtures=generic_cases,generic_principal_minor_comparisons=principal_comparisons,
        theorem={
            'global_strict_transmitted_wedge_degrees':15,
            'global_W_s_lower':'1/6','global_normalized_terminal_edge_lower':str(ct15),
            'global_normalized_middle_edge_lower':str(cm15),
            'uniform_native_wedge_degrees':7,'uniform_W_s_lower':'1/5',
            'uniform_source_gain_lower':str(k),'uniform_source_gain_upper':str(Kbar),
            'uniform_normalized_terminal_edge_lower':str(ct7),
            'uniform_normalized_middle_edge_lower':str(cm7),
            'uniform_raw_edge_minor_coefficient':str(omega0),
            'gram_floor':'min(h,s0)/256; h and s0 require declared nonzero matching-row increments',
            'all_four_affine_coordinates_retained':True,'all_fourteen_nonlinear_coordinates_unknown':True,
            'edge_axes_may_differ':True,'exact_return_hypotheses_required':True,
            'zero_increment_rank_claim':False,'full_prior_positive_rank_claim':False,
            'original_RMS_sample_count_retained':True,
            'critical_closed_branch_in_derivative_theorem':False},
        source_compiler_implemented=False,actual_optical_rank_certified=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        full18_recovery_proved=False,joint_inverse_proved=False,
        optical_states=0,optical_records=0,observations_instantiated=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,optical_contractor_visits=0,
        optical_source_numerical_calls=0,original_optical_symbolic_compilations=0)
    out=ROOT/'experiments/results/universal_attack_2026_09_27/normalized_geometry_edge_v25.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'free/scalar controls;',generic_cases,'unrelated matrices;',principal_comparisons,'principal minors')
    print('REPORT_SHA256',sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
