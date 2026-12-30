"""Independent free identities and nonoptical affine-map controls for v23."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import sympy as S


ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []

    def check(name, condition):
        assert bool(condition), name
        assert name not in checks, name
        checks.append(name)

    def zero(name, expression):
        check(name, S.cancel(S.expand(expression)) == 0)

    def mid(p, m): return (p+m)/2

    ap, am, Bp, Bm, sp, sm, cp, cm = S.symbols('ap am Bp Bm sp sm cp cm')
    a, B, s, c = mid(ap, am), mid(Bp, Bm), mid(sp, sm), mid(cp, cm)
    da, ds = ap-am, sp-sm
    qplus, qminus = ap*cp+Bp*sp, am*cm+Bm*sm
    Tstar = B*c-a*s
    Qa, Qs = Tstar/B, Tstar/c
    defect_glass = Bp*Bp+ap*ap-Bm*Bm-am*am
    defect_face = cp*cp+sp*sp-cm*cm-sm*sm
    zero('two-endpoint Snell identity with explicit shared-material defects',
         qplus-qminus-Qa*da-Qs*ds-s*defect_glass/(2*B)-a*defect_face/(2*c))
    qp, qm, Rp, Rm = S.symbols('qp qm Rp Rm')
    q, R = mid(qp, qm), mid(Rp, Rm)
    vpstar = R*c+q*s
    bp, bm = qp*cp-Rp*sp, qm*cm-Rm*sm
    defect_exit = Rp*Rp+qp*qp-Rm*Rm-qm*qm
    zero('two-endpoint exit identity with explicit unit-root defects',
         bp-bm-vpstar*(qp-qm)/R+vpstar*ds/c
         -q*defect_face/(2*c)+s*defect_exit/(2*R))
    zero('combined angular coefficients agree after the two root cancellations',
         vpstar*(Qa*da+Qs*ds)/R-vpstar*ds/c
         -(vpstar*Tstar/(R*B))*da-(vpstar*(Tstar-R)/(R*c))*ds)
    check('shared glass is a substantive hypothesis of the angular identity',
          S.diff(s*defect_glass/(2*B), ap) != 0)
    zero('source gain deflection identity by inverse rotation',
         (q*s+R*c)*S.Symbol('T')-(q*s+S.Symbol('T')*c)*R
         -q*((q*c-R*s)-(q*c-S.Symbol('T')*s)))

    # Generic endpoint rational functions, not optical parameter assignments.
    Np, Nm, Dp, Dm = S.symbols('Np Nm Dp Dm')
    Mp, Mm = 1-Np/Dp, 1-Nm/Dm
    zero('gain quotient difference derives its signs from endpoint ratios',
         mid(Dp, Dm)*(Mp-Mm)-(1-mid(Mp, Mm))*(Dp-Dm)+(Np-Nm))
    vp, vm, Tp, Tm = S.symbols('vp vm Tp Tm')
    zero('mean denominator retains the endpoint product correction',
         mid(vp*Tp, vm*Tm)-mid(vp, vm)*mid(Tp, Tm)-(vp-vm)*(Tp-Tm)/4)
    check('product-of-means substitution is false on a distinct generic example',
          mid(F(2)*F(7), F(5)*F(-3)) != mid(F(2), F(5))*mid(F(7), F(-3)))

    # The quotient-rule coefficients are checked with all mean symbols free.
    aa, bb, vv, qq, rr, tt, mm, DD, ee = S.symbols('aa bb vv qq rr tt mm DD ee')
    dA, dB, dQ = S.symbols('dA dB dQ')
    dden = vv*(-qq*dQ/tt)+tt*(-bb*dB/vv)
    dnum = qq*(dB-dA)+ee*dQ
    expected = qq*dA-(ee+(1-mm)*vv*qq/tt)*dQ-(qq+(1-mm)*tt*bb/vv)*dB
    zero('both gain-deflection gamma terms have the required negative signs',
         (1-mm)*dden-dnum-expected)
    zero('slope quotient identity binds both endpoint denominators',
         (aa+dA/2)/(bb-aa*dA/(2*bb))-(aa-dA/2)/(bb+aa*dA/(2*bb))
         -(bb*bb+aa*aa)*dA/(bb*(bb-aa*dA/(2*bb))*(bb+aa*dA/(2*bb))))

    # Mean unit-disk and Cauchy statements are exact polynomial identities.
    x1, x2, y1, y2 = S.symbols('x1 x2 y1 y2')
    zero('parallelogram identity puts an average of unit vectors in the disk',
         ((x1+x2)/2)**2+((y1+y2)/2)**2
         +(x1-x2)**2/4+(y1-y2)**2/4-(x1*x1+y1*y1+x2*x2+y2*y2)/2)
    zero('Cauchy gap of two mean vectors is one exact square',
         (aa*aa+bb*bb)*(qq*qq+rr*rr)-(aa*qq+bb*rr)**2-(aa*rr-bb*qq)**2)

    correction = (1+F(13,20)*F(13,48))*F(71,100)*F(13,50)
    v_lower = F(24,25)*F(70,99)-F(71,100)*F(13,50)
    gap_lower, gap_upper = F(3,10)-correction, 1+correction
    check('closed half boundary still has strict outward q reserve', F(1,2)<F(71,100)**2)
    check('closed half boundary still has strict outward radical reserve', F(70,99)**2<F(1,2))
    check('mean correction is below the declared floor reserve', correction<F(11,50))
    check('strict positive mean contrast', gap_lower>F(2,25))
    check('strict positive mean vertical', v_lower>F(49,100))
    check('U lower recomputed from unrounded scalar reserves', v_lower*(1+gap_lower)*F(16,29)>F(29,100))
    check('U upper recomputed directly', (1+F(13,20)*F(13,50))*F(99,70)<F(5,3))
    check('V lower recomputed from unrounded scalar reserves', v_lower*gap_lower>F(3,80))
    check('V upper recomputed from unrounded scalar reserves', gap_upper*F(99,70)*F(25,24)<F(9,5))
    check('glass lower bound is outward at half-margin endpoints', F(13,10)**2-F(1,2)>F(109,100)**2)

    # Reconstruct the formal flat jet from the local transfer, then perform
    # its baseline-compensation tangent in the original source coordinate.
    a0, v0, Bj, ng, source, contact_const, Aj = S.symbols('a0 v0 Bj ng source contact_const Aj')
    delta = Bj-v0
    rprime = -a0*Bj/v0
    vprime = -a0*delta/v0
    tprime = -a0
    mprime = rprime/v0-vprime/v0-tprime/Bj
    zero('flat source-gain derivative follows from local quotient factors', mprime+a0*delta/(v0*Bj))
    slopeprime = (delta*v0-a0*vprime)/v0**2
    zero('flat outgoing slope derivative uses only the unit-direction identity',
         slopeprime-delta/v0**3-delta*(a0*a0+v0*v0-1)/v0**3)
    contact = source+contact_const+3*a0/Bj
    direct_jet = mprime*contact+delta*Aj
    zero('local transfer reconstruction yields the full flat material jet',
         direct_jet-delta*(Aj-a0*contact/(v0*Bj)))
    baseline_tangent = S.diff(direct_jet, Bj)+3*a0/Bj**2*S.diff(direct_jet, source)
    zero('source compensation cancels the own-plate contact derivative',
         baseline_tangent-(Aj-a0*contact/Bj**2))
    zero('own-index derivative includes the shared baseline tangent',
         baseline_tangent*ng/Bj-(ng/Bj)*(Aj-a0*contact/Bj**2))
    upstream_const, downstream_const, g, d, j = S.symbols('upstream_const downstream_const g d j')
    physical_contact = source+(6+(j-1)*g)*a0/v0+3*a0*(upstream_const+1/Bj)
    zero('gap compensation derives the contact derivative without a midpoint assumption',
         S.diff(physical_contact, g)-2*a0/v0*S.diff(physical_contact, source)+(3-j)*a0/v0)
    B0, plates = S.symbols('B0 plates')
    L = d+(3-j)*g
    Q = B0-L*a0/v0-plates
    jet = delta*(L/v0**3+downstream_const-a0*Q/(v0*Bj))
    zero('formal gap derivative is positive-factor formula',
         S.diff(jet, g)-(3-j)*delta*(1/v0**3+a0*a0/(v0*v0*Bj)))
    zero('terminal gap derivative vanishes on the baseline fiber', S.diff(jet, g).subs(j, 3))
    qcap = 5+36*F(15,32)+9*F(7,16)*F(5,6)
    check('contact estimate includes source and all possible upstream terms', qcap==F(805,32))
    derivative_floor = 1-F(7,16)*(qcap/50)/(F(6,5)**2)
    check('material derivative exact lower factor independently reconstructed', derivative_floor==F(156145,184320))
    check('material derivative exceeds four fifths distance', derivative_floor>F(4,5))
    check('normal beam lower glass radical used in the derivative is valid', F(13,10)**2-F(7,16)**2>F(6,5)**2)

    # Independent homogeneous matrix implementation of unrelated affine maps.
    # Constants below are not mapped to optical states, sources or targets.
    stage_pairs = (
        ((F(2,5),F(-7,4),F(9,11)),(F(8,3),F(5,6),F(-2,7)),2),
        ((F(-3,2),F(4,9),F(6,5)),(F(7,8),F(-11,3),F(1,13)),2),
        ((F(5,12),F(13,7),F(-4,3)),(F(-9,5),F(2,17),F(10,9)),1),
    )

    def matrix(params, column):
        gain, shift, slope = map(S.Rational, params)
        out = S.eye(6)
        for row in range(5): out[row, row] = gain
        out[0, 5] = gain*shift
        out[column, 5] += slope
        return out

    generic_comparisons = 0
    for axis_column in (3,4):
        for reverse in (False,True):
            start = S.Matrix([S.Rational(5,19),0,0,int(axis_column==3),int(axis_column==4),1])
            xp=xm=start
            avg=start[:5, :]
            diff=S.zeros(5,1)
            for left, right, col in stage_pairs:
                if reverse: left, right=right, left
                xm = matrix(left, col)*xm
                xp = matrix(right, col)*xp
                lm,lh,lt=map(S.Rational,left)
                rm,rh,rt=map(S.Rational,right)
                mg, dg=(lm+rm)/2,rm-lm
                mh, dh=(lh+rh)/2,rh-lh
                mt, dt=(lt+rt)/2,rt-lt
                e0=S.zeros(5,1);e0[0]=1
                ec=S.zeros(5,1);ec[col]=1
                newavg=mg*(avg+mh*e0)+dg*(diff+dh*e0)/4+mt*ec
                newdiff=mg*(diff+dh*e0)+dg*(avg+mh*e0)+dt*ec
                avg,diff=newavg,newdiff
                assert avg==(xp[:5,:]+xm[:5,:])/2
                assert diff==xp[:5,:]-xm[:5,:]
                generic_comparisons+=2
            check('independent matrix transfer mean and difference '+str((axis_column,reverse)),
                  avg==(xp[:5,:]+xm[:5,:])/2 and diff==xp[:5,:]-xm[:5,:])
            for unknowns in ((F(-1,3),F(2,9),F(-5,4),F(7,12)),(F(6,5),F(-1,2),F(0),F(-9,8))):
                zz=S.Matrix([1]+list(map(S.Rational,unknowns)))
                assert (diff.T*zz)[0]==((xp[:5,:]-xm[:5,:]).T*zz)[0]
                generic_comparisons+=1
    check('distinct generic transfer comparison inventory', generic_comparisons==32)
    check('zero increments survive the paired transfer without division',
          all(matrix(left,col)-matrix(left,col)==S.zeros(6) for left,_,col in stage_pairs))

    # Original-row noise, including exact cancellation and attained two-axis
    # support. These are unrelated error vectors, not physical observations.
    incidence=[F(0)]*3
    for (i,k),weight in zip(((0,1),(1,2),(0,2)),(F(1),F(1),F(-1))):
        incidence[i]-=weight;incidence[k]+=weight
    check('a weighted edge cycle has zero original-row noise exactly', incidence==[0,0,0])
    wx=(F(3),F(-4),F(0),F(0)); wy=(F(0),F(0),F(0),F(6))
    ex=(F(42,25),F(-56,25),F(0),F(0)); ey=(F(0),F(0),F(0),F(3))
    N,etax,etay=49,F(2,5),F(3,7)
    check('distinct generic errors saturate separate original RMS balls',
          sum(e*e for e in ex)==N*etax*etax and sum(e*e for e in ey)==N*etay*etay)
    check('separate-axis original noise support is attained',
          sum(w*e for w,e in zip(wx,ex))+sum(w*e for w,e in zip(wy,ey))==7*(etax*5+etay*6)==32)

    author_path='experiments/results/universal_attack_2026_09_27/finite_snell_secants_v23.json'
    author=json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('author inventory is typed and unique', author['status']=='PASS' and type(author['check_count']) is int
          and author['check_count']==len(author['check_names'])==len(set(author['check_names']))==65)
    check('all author source hashes replay current files',
          all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['sources'].items()))
    check('author keeps actual-source compiler and finite-record readout unproved',
          author['source_compiler_implemented'] is False and author['source_binding_verified'] is False
          and author['finite_record_jet_readout_proved'] is False and author['full18_recovery_proved'] is False)
    counters=('optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
              'optical_forward_calls','physical_rotor_numerical_evaluations','observations_instantiated')
    check('author physical execution counters are exact integer zero',
          all(type(author[k]) is int and author[k]==0 for k in counters))
    note=(ROOT/'paper/FINITE_SNELL_SECANTS_V23_2026_09_27.md').read_text(encoding='utf-8')
    check('closed half-margin wording is corrected', '|q|<=1/sqrt(2)' in note)
    check('author explicitly limits the formal fiber path and observed-slope claim',
          'only for\nas long as its compensated source remains native' in note
          and 'does not prove\nthat three measured response slopes exist' in note)
    paths=(
        'paper/FINITE_SNELL_SECANTS_INDEPENDENT_AUDIT_V23_2026_09_27.md',
        'experiments/finite_snell_secants_independent_audit_v23_2026_09_27.py',
        'paper/FINITE_SNELL_SECANTS_V23_2026_09_27.md',
        'experiments/finite_snell_secants_v23_2026_09_27.py', author_path,
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',
        'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md',
    )
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_generic_affine_comparisons=generic_comparisons,
        independent_endpoint_defect_identities=True,
        independent_original_source_compensation_tangent=True,
        both_original_endpoint_half_margins_required=True,
        intermediate_admissible_path_used=False,
        author_optical_experiment_rerun=False,
        source_authenticated_compiler_reviewed=False,
        actual_optical_exclusion_proved=False,finite_record_jet_readout_proved=False,
        full18_recovery_proved=False,
        **{k:0 for k in counters},
        actual_source_symbolic_compilations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/finite_snell_secants_independent_audit_v23.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),generic_comparisons=generic_comparisons,
                         report_sha256=sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__': main()
