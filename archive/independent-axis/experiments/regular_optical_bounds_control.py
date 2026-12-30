"""Exact terminal-face proof controls; no optics/model evaluation or data input."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json


class Poly:
    size = 12

    def __init__(self, value=0):
        terms = value if isinstance(value, dict) else {(0,)*self.size: F(value)}
        self.terms = {e: v for e, v in terms.items() if v}

    @classmethod
    def var(cls, index):
        exponent = [0]*cls.size
        exponent[index] = 1
        return cls({tuple(exponent): F(1)})

    def __add__(self, other):
        other = other if isinstance(other, Poly) else Poly(other)
        result = dict(self.terms)
        for e, v in other.terms.items():
            result[e] = result.get(e, F(0))+v
        return Poly(result)

    __radd__ = __add__

    def __neg__(self):
        return Poly({e: -v for e, v in self.terms.items()})

    def __sub__(self, other):
        return self+(-other if isinstance(other, Poly) else -Poly(other))

    def __rsub__(self, other):
        return Poly(other)+(-self)

    def __mul__(self, other):
        other = other if isinstance(other, Poly) else Poly(other)
        result = {}
        for e, v in self.terms.items():
            for f, w in other.terms.items():
                exponent = tuple(a+b for a, b in zip(e, f))
                result[exponent] = result.get(exponent, F(0))+v*w
        return Poly(result)

    __rmul__ = __mul__

    def __pow__(self, power):
        assert isinstance(power, int) and power >= 0
        result = Poly(1)
        for _ in range(power):
            result = result*self
        return result


def main():
    checks = []

    def check(name, condition, kind='rational'):
        checks.append({'name': name, 'kind': kind, 'passed': bool(condition)})

    def identity(name, polynomial):
        check(name, not polynomial.terms, 'polynomial')

    n, z, h, chi, c, s, reverse_root = [Poly.var(i) for i in range(7)]
    identity('extra tangent sharp square inequality',
             (n+z)**2-4*n*(n+1)*z*(1-z)-(n-(2*n+1)*z)**2)
    identity('D at least n chi squared identity',
             n*n-h*h-n*n*(1-h*h)-(n*n-1)*h*h)
    u = c*h-s*chi
    t = s*h+c*chi
    x = c*h-s*reverse_root
    b = s*h+c*reverse_root
    norm = c*c+s*s
    identity('rotated positive first component',
             reverse_root*c+u*h*chi-c*(reverse_root+h*h*chi)+s*h*chi*chi)
    identity('rotated second component',
             reverse_root*s+t*h*chi-s*(reverse_root+h*h*chi)-c*h*chi*chi)
    identity('Snell slope difference numerator',
             b*u-x*t-norm*h*(reverse_root-chi))
    # Clearing fractions yields this remainder, zero for the unit normal.
    remainder = c*reverse_root*norm*h*(reverse_root-chi)*chi*(norm-1)
    identity('R formula modulo unit-normal identity',
             c*reverse_root*(b*u-x*t)*(c*t-s*u)
             -chi*h*(c*b-s*x)*(b-t)-remainder)

    m, q, g, G, Y, v, p, x, b = [Poly.var(i) for i in range(9)]
    den = 1-m*g
    source = p+3*g
    identity('terminal derivative cancellation after denominator clearing',
             (g-q-m*v*den)*(Y-G*q)+G*v*den*(1-m*q)
             -v*den*(G-m*Y)-(q-g)*(G*q-Y))
    W = Y*den-source
    L = G-m*(p+(G+3)*g)
    residual = (Y-G*q)*den-(1-m*q)*source
    identity('W and L recover signed position equation', W-L*q-residual)
    identity('automatic transmitted-root guard', L-m*W-(G-m*Y)*den)
    identity('L equals output leverage over source gain',
             L*(1-m*q)-(G-m*Y)*den-m*residual)
    quartic = (W+m*L)**2-(x+m*b)**2*(L*L+W*W)
    check('eliminated face equation degree at most four in m',
          max(e[0] for e in quartic.terms) <= 4, 'polynomial-degree')
    check('eliminated generic polynomial has degree four',
          max(e[0] for e in quartic.terms) == 4, 'polynomial-degree')

    nmin, nu = F(13, 10), F(181, 100)
    c2min, Cmin, Cmax = F(9, 10), F(24, 85), F(151, 100)
    check('strictly monotone transmitted h', F(4, 5)-F(1, 3) > 0)
    check('intersection positive prior', 1-F(1, 3)*F(5, 4) == F(7, 12) > 0)
    check('index lower product', nmin*(nmin+1) == F(299, 100))
    check('extra tangent less than 3/10', F(25, 299) < F(9, 100))
    extra_tangent = F(3, 10)
    face_tangent = F(1, 3)
    first_component = 1-face_tangent*extra_tangent
    ratio = (face_tangent+extra_tangent)/first_component
    check('rotated first component at least 9/10', first_component == F(9, 10))
    check('rotated ratio at most 19/27', ratio == F(19, 27))
    bracket = first_component*(1-ratio)
    check('positive derivative braces coefficient', bracket == F(4, 15))
    qderivative_factor = Cmin*c2min
    check('q derivative divided by normal factor', qderivative_factor == F(108, 425))
    twist_per_G = bracket*qderivative_factor
    check('positive twist per unit G', twist_per_G == F(144, 2125))
    twist_min = 50*twist_per_G
    check('positive twist for full distance prior', twist_min == F(288, 85))
    check('uniform inverse slope width coefficient', 1/twist_min == F(85, 288))
    check('deterministic two-sided inverse allowance coefficient', 2/twist_min == F(85, 144))
    check('critical output outside band', 1/face_tangent == 3 > 1)
    check('positive remaining path numerator', 1-face_tangent == F(2, 3) > 0)
    check('quartic leverage denominator bound', (1-face_tangent)/2 == F(1, 3))

    deflection = Cmax/3
    target = F(10, 11)
    x1lower = target-2*deflection
    x2lower = target-deflection
    check('full-prior per-prism deflection cap', deflection == F(151, 300))
    check('first output lower momentum', x1lower == F(-161, 1650))
    check('second output lower momentum', x2lower == F(1339, 3300) > 0)
    check('first output lower slope exceeds minus 1/10',
          x1lower*x1lower/(1-x1lower*x1lower) < F(1, 100))
    check('first output momentum exceeds minus 1/10', x1lower > F(-1, 10))
    check('second glass lower slope exceeds minus 1/8', F(1, 10)/F(4, 5) == F(1, 8))
    first_glass_sq = F(1, 5)/(nmin*nmin-F(1, 5))
    check('first glass squared bound', first_glass_sq == F(20, 149))
    check('first glass bound less than 3/8', first_glass_sq < F(3, 8)**2)
    check('first position lower cap', 5+6*F(1, 2) == 8)
    p2loss = F(11, 8)*(8+3*F(3, 8))+15*F(1, 10)
    check('second flat signed position loss', p2loss == F(899, 64))
    S3loss = 2*(p2loss+3*F(1, 8))
    check('third source offset signed loss', S3loss == F(923, 32))
    check('terminal slope bound exceeds 24/11', F(100, 21) > F(24, 11)**2)
    output_lower = 50*F(24, 11)-2*S3loss
    check('terminal large-angle contradiction value', output_lower == F(9047, 176))
    check('terminal large-angle contradiction exceeds 50', output_lower > 50)
    check('terminal large-angle contradiction rational slack', output_lower-50 == F(247, 176))
    check('conditioned vertical square', 1-target*target == F(21, 121))
    check('conditioned vertical exceeds 2/5', F(21, 121) > F(4, 25))
    check('conditioned slope below 11/5', F(100, 21) < F(121, 25))

    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__).resolve(),
        root/'paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md',
        root/'paper/RAY_TRANSFER_ELIMINATION.md',
        root/'paper/ATTACK_RAY_COORDINATES_2026_09_17.md',
        root/'paper/ATTACK_PRIOR_MARGINS_2026_09_17.md',
        root/'paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md',
    ]
    report = {
        'passed': all(c['passed'] for c in checks),
        'scope': 'Exact scalar and polynomial proof controls; no optical calls, model imports, trajectory construction, inverse decisions or observation inputs.',
        'check_count': len(checks),
        'polynomial_identity_count': sum(c['kind'] == 'polynomial' for c in checks),
        'polynomial_degree_count': sum(c['kind'] == 'polynomial-degree' for c in checks),
        'checks': checks,
        'constants': {
            'twist_per_G': str(twist_per_G),
            'minimum_terminal_twist': str(twist_min),
            'inverse_output_interval_width_coefficient': str(1/twist_min),
            'conditioned_terminal_horizontal_cap': str(target),
            'conditioned_terminal_vertical_squared_floor': str(1-target*target),
            'large_angle_output_contradiction_slack': str(output_lower-50),
        },
        'source_sha256': {str(s.relative_to(root)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
    }
    out = root/'experiments/results/regular_optical_bounds_2026_09_17/regular_optical_bounds_control_reviewed.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2)
        file.write('\n')
    print(json.dumps({'passed': report['passed'], 'check_count': len(checks), 'polynomial_identity_count': report['polynomial_identity_count'], 'polynomial_degree_count': report['polynomial_degree_count'], 'report': str(out)}, indent=2))
    if not report['passed']:
        raise AssertionError([c['name'] for c in checks if not c['passed']])


if __name__ == '__main__':
    main()
