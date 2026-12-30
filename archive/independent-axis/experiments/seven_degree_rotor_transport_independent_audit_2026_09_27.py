"""Independent generic algebra/Gram/profile checks; never import optical code."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as s

ROOT = Path(__file__).resolve().parents[1]


def profile(h, r, target):
    """Distance to the interval image of a generic scalar family, v in [-1,1]."""
    assert h > -1
    offset = r+h*r
    lo, hi = offset-(1+h), offset+(1+h)
    return max(lo-target, F(0), target-hi)


def main():
    checks = []
    def check(label, condition):
        assert bool(condition), label
        checks.append(label)
    def zero(label, expression):
        check(label, s.simplify(expression) == 0)

    # An independent Gram congruence, with exact clock values only.
    count = 200
    mean = F(199,40)
    uncentered = s.zeros(2)
    for k in range(count):
        v = s.Matrix([1, 18*k])  # phase in degrees: 360*(k/20)
        uncentered += v*v.T/count
    transform = s.Matrix([[1,-1791],[0,1]])
    centered = transform.T*uncentered*transform
    check('centered phase Gram congruence', centered == s.diag(1,1079973))
    check('rational variance from Gram Schur complement',
          (uncentered[1,1]-uncentered[0,1]**2)/360**2 == s.Rational(13333,1600))
    check('center equals native mean', uncentered[0,1] == 360*mean)
    check('radian conversion upper factor', F(22,7)/180 == F(11,630))
    check('RMS witness-count multiplier squared', F(8,3)**2*F(200,12) == F(3200,27) < 121)

    # Six nonoptical discrepancy matrices. They merely satisfy |d|<=min(2,|x|).
    # They are not phase rows, trigonometric values, target observations or optics.
    fixtures = [
        [[F(1,3),F(1,4),F(2,5)],[-F(2,3),F(3,4),-F(1,5)],[F(1,2),-F(1,2),F(3,5)]],
        [[3,-4,1],[1,5,-3],[-6,1,4],[2,-2,2]],
        [[F(1,8),F(1,8),F(1,8)],[F(1,4),F(1,4),F(1,4)]],
        [[-8,7,-6],[-5,4,-3]],
        [[F(5,2),F(1,9),-F(7,3)],[-F(1,2),F(3,7),4],[1,-5,F(2,9)]],
        [[F(2,3),-F(2,3),F(2,3)],[-F(2,3),F(2,3),-F(2,3)]],
    ]
    weights = (s.Rational(3,2),s.Rational(2,3),s.Rational(5,4))
    for index, rows in enumerate(fixtures):
        n = len(rows)
        raw = s.Matrix(rows)
        clipped = raw.applyfunc(lambda x: min(s.Integer(2),max(s.Integer(-2),x)))
        gram = clipped.T*clipped/n
        raw_gram = raw.T*raw/n
        c = s.Matrix(weights)
        total_squared = (c.T*gram*c)[0]
        rotor_rms = [s.sqrt(gram[j,j]) for j in range(3)]
        caps = [min(s.Integer(2),s.sqrt(raw_gram[j,j])) for j in range(3)]
        check(f'per-column phase/range intersection {index}',
              all(s.simplify(caps[j]**2-gram[j,j]) >= 0 for j in range(3)))
        minkowski_squared = sum(weights[j]*rotor_rms[j] for j in range(3))**2
        cap_squared = sum(weights[j]*caps[j] for j in range(3))**2
        check(f'weighted Gram versus Minkowski {index}',
              s.simplify(minkowski_squared-total_squared) >= 0)
        check(f'intersected RMS bounds stay outward {index}',
              s.simplify(cap_squared-minkowski_squared) >= 0)
        check(f'range cap prevents unbounded transport {index}',
              s.simplify(4*sum(weights)**2-cap_squared) >= 0)

    # A generic family with a genuine hardware/rotor cross term.
    h,r,h0,r0,v = s.symbols('h r h0 r0 v', real=True)
    generic = lambda hh,rr: (1+hh)*v+rr+hh*rr
    zero('cross-coupled hardware leg', generic(h,r)-generic(h0,r)-(h-h0)*(v+r))
    zero('rotor leg evaluated at anchor hardware',
         generic(h0,r)-generic(h0,r0)-(1+h0)*(r-r0))
    zero('two-leg telescope retains cross term',
         generic(h,r)-generic(h0,r0)-((h-h0)*(v+r)+(1+h0)*(r-r0)))

    # Exact profiles of this unrelated affine family; no optical target is supplied.
    anchor_h,anchor_r = F(1,4),F(1,3)
    for index,(candidate_h,candidate_r,target) in enumerate([
        (F(0),F(-1,2),F(3,2)),(F(2,3),F(4,5),F(-7,4)),
        (F(1,4),F(1,3),F(5,2)),(F(1,8),F(-2,3),F(7,3)),
        (F(3,4),F(1,7),F(-9,4)),(F(1,2),F(1,2),F(4)),
    ]):
        first = abs(candidate_h-anchor_h)*(1+abs(candidate_r))
        second = (1+anchor_h)*abs(candidate_r-anchor_r)
        envelope = first+second
        p0 = profile(anchor_h,anchor_r,target)
        pc = profile(candidate_h,candidate_r,target)
        check(f'profile continuity exact interval image {index}', abs(pc-p0) <= envelope)
        check(f'transported profile lower bound {index}', pc >= p0-envelope)
        for endpoint in (F(-1),F(1)):
            value = lambda hh,rr: (1+hh)*endpoint+rr+hh*rr
            check(f'telescope endpoint bound {index}/{endpoint}',
                  abs(value(candidate_h,candidate_r)-value(anchor_h,anchor_r)) <= envelope)
    # Candidate residual can be positive while the exact profile is zero.
    target = F(1)
    candidate_residual = abs(F(-1)-target)
    check('anchor residual is not a profile lower bound',
          candidate_residual == 2 and profile(F(0),F(0),target) == 0)
    check('strict exclusion equality must survive', not (F(3,2) > F(1)+F(1,2)))
    allowance = F(1,8)
    check('positive error permits multiple inner points in injective generic map',
          F(1,2)-allowance != F(1,2)+allowance)
    check('zero wedge amplitude gives zero rotor bound',
          sum(F(u)*F(0)*2 for u in (49,44,56)) == 0)

    paths = [
        'paper/SEVEN_DEGREE_ROTOR_TRANSPORT_2026_09_27.md',
        'experiments/seven_degree_rotor_transport_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/seven_degree_rotor_transport.json',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/SEVEN_DEGREE_ROTOR_TRANSPORT_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_rotor_transport_independent_audit_2026_09_27.py',
    ]
    report = {
        'status': 'PASS', 'check_count': len(checks), 'checks': checks,
        'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths},
        'generic_gram_fixtures': len(fixtures), 'generic_profile_fixtures': 6,
        'optical_states': 0, 'optical_records': 0,
        'optical_expression_evaluations': 0, 'optical_derivative_boxes': 0,
        'optical_forward_calls': 0, 'observations_instantiated': 0,
        'scope': 'Source/math audit plus generic Gram and scalar-profile controls, not optical transport execution.',
        'defects_found': [],
    }
    target = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_rotor_transport_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS {len(checks)}; no optical execution')


if __name__ == '__main__':
    main()
