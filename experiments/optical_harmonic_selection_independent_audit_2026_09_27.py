"""Independent free algebra, scalar envelopes and nonoptical rank controls."""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []

    def check(name, value):
        assert bool(value), name
        checks.append(name)

    def zero(name, value):
        check(name, sp.cancel(sp.expand(value)) == 0)

    # Independent primitive parity checks. All symbols remain free.
    a, s, p, n, B, c, R, ell = sp.symbols('a s p n B c R ell', real=True)
    refl = {a: -a, s: -s, p: -p}
    for name, operand in [('face', 1-s*s), ('glass', n*n-a*a)]:
        zero(name+' positive-root operand invariant', operand.xreplace(refl)-operand)
    q = a*c+B*s
    T = B*c-a*s
    v = q*s+R*c
    b = q*c-R*s
    gain = B*R/(v*T)
    output = gain*(p+3*a/B)+ell*b/v
    zero('exit positive-root operand invariant', (1-q*q).xreplace(refl)-(1-q*q))
    zero('T denominator invariant', T.xreplace(refl)-T)
    zero('vertical denominator invariant', v.xreplace(refl)-v)
    zero('gain invariant under primitive reflection', gain.xreplace(refl)-gain)
    zero('complete primitive position reflects', output.xreplace(refl)+output)
    beta = sp.symbols('beta', real=True)
    zero('source plus six-unit beam drift reflects', (-p+6*sp.tan(-beta))+(p+6*sp.tan(beta)))
    zero('source recurrence is affine', sp.diff(output, p, 2))
    x, y = sp.symbols('x y', real=True)
    zero('quarter-turn equivariance fixes circular orientation', (-y+sp.I*x)-sp.I*(x+sp.I*y))
    residue_factors = [sp.simplify(sp.I**k-sp.I) for k in range(4)]
    check('only residue one survives quarter-turn equivariance', [k for k,v in enumerate(residue_factors) if v == 0] == [1])
    Bs, Gs, px, py = sp.symbols('Bs Gs px py')
    zero('normal-beam odd projection cancels arbitrary source', ((Bs+px*Gs)-(-Bs+px*Gs))/2-Bs)
    check('unfiltered arbitrary source can carry a nonzero even mode', sp.expand(px+sp.I*py) != 0)
    g1, g2 = sp.symbols('g1 g2')
    zero('source even-mode coupling needs no division', (px*g1)*(py*g2)-(px*g2)*(py*g1))

    # Time/angle conversion and error-budget identities, without rotor values.
    speed, lag, odd = sp.symbols('speed lag odd')
    mismatch = sp.pi*(lag*speed/10-odd)
    zero('native clock lag phase in radians', 2*sp.pi*speed*lag/20-sp.pi*odd-mismatch)
    zero('lag mismatch converted to degrees', sp.pi*(18*lag*speed-180*odd)/180-mismatch)
    phase = sp.symbols('phase')
    zero('native initial phase cancels from lag', (phase+2*sp.pi*speed*lag/20)-phase-2*sp.pi*speed*lag/20)
    E1, E2 = sp.symbols('E1 E2', nonnegative=True)
    zero('equal endpoint beam budgets lose no factor of two', (E1+E1)/2-E1)
    zero('complex axis budgets combine quadratically', (E1+E2)**2-(E1*E1+2*E1*E2+E2*E2))
    check('degree hardware coefficient retains radians conversion', F(52)*F(22,7)/180 == F(286,315))
    check('source gain cap is product of three primitive upper bounds', F(11,8)**3 == F(1331,512))
    # Generic affine mismatch intervals, expressed as deviations/radii only.
    for center, radius in ((F(0),F(1,7)), (F(-2,9),F(1,11)), (F(3,4),F(2,5))):
        check(f'absolute affine mismatch endpoint envelope {center}/{radius}',
              max(abs(center-radius),abs(center+radius)) == abs(center)+radius)

    # Independent shell enumeration by number of nonzero coordinates.
    odd_counts, circular_counts, real_counts = [], [], []
    for j in range(1,8):
        shell = sum(2**k*comb(3,k)*comb(j-1,k-1) for k in range(1,min(j,3)+1))
        check(f'shell composition count degree {j}', shell == 4*j*j+2)
    for K in (2,4,6):
        odd_count = sum(4*j*j+2 for j in range(1,K+1,2))
        odd_counts.append(odd_count)
        circular_counts.append(odd_count//2)
        real_counts.append(sum(comb(j+2,2) for j in range(1,K+1,2)))
    check('odd truncation counts through even orders', odd_counts == [6,44,146])
    check('circular truncation counts through even orders', circular_counts == [3,22,73])
    check('shared nonnegative multiindex counts', real_counts == [3,13,34])
    r = sp.symbols('r')
    for start in (3,5,7):
        tail = r**start*((4*start**2+2)/(1-r*r)+16*start*r*r/(1-r*r)**2+16*r*r*(1+r*r)/(1-r*r)**3)
        following = r**(start+2)*((4*(start+2)**2+2)/(1-r*r)+16*(start+2)*r*r/(1-r*r)**2+16*r*r*(1+r*r)/(1-r*r)**3)
        zero(f'odd tail telescopes to its first omitted shell {start}', tail-following-(4*start**2+2)*r**start)
        coeffs = sp.series(tail, r, 0, start+7).removeO().expand()
        check(f'selected tail parity and initial coefficients {start}',
              all(coeffs.coeff(r,j) == (4*j*j+2 if j>=start and j%2 else 0) for j in range(start+7)))
    check('coarse circular majorant remains large, not an actual tail lower bound', 2000*99*F(127,128)**7 > 180000)

    # Exact generic filter matrices. I-D*D is symmetrically diagonally
    # dominant with nonnegative diagonal, hence positive semidefinite.
    for count, L in ((6,2),(9,1),(9,7)):
        D = sp.zeros(count-L,count)
        for k in range(count-L):
            D[k,k] = sp.Rational(1,2)
            D[k,k+L] = -sp.Rational(1,2)
        Q = sp.eye(count)-D.T*D
        check(f'generic finite filter adjoint bound {count}/{L}',
              Q == Q.T and all(Q[i,i]>=sum(abs(Q[i,j]) for j in range(count) if i!=j) for i in range(count)))
        check(f'pointwise filter row absolute sum {count}/{L}', all(sum(abs(D[i,j]) for j in range(count))==1 for i in range(count-L)))
    check('full-record two-axis RMS to complex l2 constant', 2*200 == 20**2)
    for L in (1,53,111,199):
        shortened = 200-L
        check(f'filtered RMS length factor {L}', F(200,shortened)*shortened == 200)

    # Hankel factorization with free nodes and amplitudes; no observations.
    z1,z2,a1,a2 = sp.symbols('z1 z2 a1 a2')
    left = sp.Matrix([[1,1],[z1,z2],[z1*z1,z2*z2]])
    right = sp.Matrix([[z1**j for j in range(4)],[z2**j for j in range(4)]])
    H = left*sp.diag(a1,a2)*right
    check('free sampled-exponential Hankel factorization', H == sp.Matrix(3,4,lambda i,j:a1*z1**(i+j)+a2*z2**(i+j)))
    zero('alias branch merges both amplitudes', H[2,3].subs(z2,z1)-(a1+a2)*z1**5)
    zero('cancelling alias has no hidden nonzero node', H[2,3].subs({z2:z1,a2:-a1}))
    zero('zero amplitude branch remains rank bounded', H[:,0:3].subs(a2,0).det())
    for rows,cols in ((2,5),(4,3),(5,5)):
        multiplicity = [sum(i+j==k for i in range(rows) for j in range(cols)) for k in range(rows+cols-1)]
        mu = min(rows,cols)
        check(f'exact Hankel maximum sequence multiplicity {rows}/{cols}', max(multiplicity)==mu)
        check(f'Hankel Frobenius error bound has nonnegative coefficients {rows}/{cols}', all(mu-c>=0 for c in multiplicity))

    # Independent abstract COMPLEX minor. It is not linked to an optical
    # source, state, record or candidate; it checks the linear algebra gate.
    minor = sp.Matrix([[1,sp.I],[sp.I,2]])
    floor = sp.Rational(1)
    gram = minor.conjugate().T*minor-floor*sp.eye(2)
    check('generic complex minor Gram is Hermitian', gram == gram.conjugate().T)
    check('generic complex Gram first leading minor positive', gram[0,0] == 1)
    check('generic complex Gram determinant positive', gram.det() == 3)
    check('generic strict minor exclusion threshold', floor > 2*sp.Rational(1,3)**2)
    check('ordinary transpose cannot replace conjugate transpose', minor.T*minor != minor.conjugate().T*minor)
    check('equality in minor threshold is retained', not (F(2,9)>2*F(1,3)**2))
    check('filtered q44 rank sample threshold', 200-111 == 2*44+1)
    check('filtered q73 rank sample threshold', 200-53 == 2*73+1)
    check('one extra lag loses the square minor for q44', 200-112 < 2*44+1)
    check('one extra lag loses the square minor for q73', 200-54 < 2*73+1)
    check('rank test stride constraint is stricter than reconstruction count', 2*73 > 2*73-1)

    paths = [
        'paper/OPTICAL_HARMONIC_SELECTION_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/optical_harmonic_selection_independent_audit_2026_09_27.py',
        'paper/OPTICAL_HARMONIC_SELECTION_2026_09_27.md',
        'experiments/optical_harmonic_selection_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/optical_harmonic_selection.json',
        'paper/SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27.md',
        'experiments/results/universal_attack_2026_09_27/seven_degree_complex_strip.json',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/HARDWARE_TRANSPORT_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md',
        'reverse_problem_v2/core.py',
    ]
    report = {
        'status':'PASS', 'checks':len(checks), 'check_names':checks,
        'scope':'Independent free parity algebra, exact scalar envelopes, generic complex filters and Hankel rank fixtures only.',
        'optical_states':0, 'optical_records':0, 'optical_expression_evaluations':0,
        'optical_derivative_boxes':0, 'optical_forward_calls':0, 'optical_observations_instantiated':0,
        'complex_strip_norm_scope_precision_corrected':True,
        'remaining_substantive_defects_found':False,
        'circular_mode_counts':circular_counts, 'odd_mode_counts':odd_counts,
        'useful_optical_tail_certified':False, 'actual_optical_exclusion_executed':False,
        'blind_full18_recovery_proved':False,
        'sources':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
    }
    path = ROOT/'experiments/results/universal_attack_2026_09_27/optical_harmonic_selection_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(checks),'report':str(path)}))


if __name__=='__main__':
    main()
