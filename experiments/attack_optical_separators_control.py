"""Exact scalar/polynomial proof controls; no optical evaluation or model import."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json


# Tiny exact polynomial ring; no symbolic or numerical optics dependency.
class Poly:
    size = 8

    def __init__(self, value=0):
        self.terms = value if isinstance(value, dict) else {self.zero(): F(value)}
        self.terms = {e: v for e, v in self.terms.items() if v}

    @classmethod
    def zero(cls):
        return (0,) * cls.size

    @classmethod
    def var(cls, index):
        e = list(cls.zero())
        e[index] = 1
        return cls({tuple(e): F(1)})

    def __add__(self, other):
        other = other if isinstance(other, Poly) else Poly(other)
        result = dict(self.terms)
        for e, v in other.terms.items():
            result[e] = result.get(e, F(0)) + v
        return Poly(result)

    __radd__ = __add__

    def __neg__(self):
        return Poly({e: -v for e, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-other if isinstance(other, Poly) else -Poly(other))

    def __rsub__(self, other):
        return Poly(other) + (-self)

    def __mul__(self, other):
        other = other if isinstance(other, Poly) else Poly(other)
        result = {}
        for e, v in self.terms.items():
            for f, w in other.terms.items():
                exponent = tuple(a+b for a, b in zip(e, f))
                result[exponent] = result.get(exponent, F(0)) + v*w
        return Poly(result)

    __rmul__ = __mul__


def main():
    checks = []

    def check(name, condition, kind='rational'):
        checks.append({'name': name, 'kind': kind, 'passed': bool(condition)})

    def identity(name, polynomial):
        check(name, not polynomial.terms, 'polynomial')

    c, s, h, chi, reverse_root, x0, b0, m = (Poly.var(i) for i in range(8))
    x = c*h-s*reverse_root
    b = s*h+c*reverse_root
    u = c*h-s*chi
    t = s*h+c*chi
    normal_norm = c*c+s*s
    identity('normal transmitted-root identity', c*t-s*u-chi*normal_norm)
    identity('normal reverse-root identity', c*b-s*x-reverse_root*normal_norm)
    identity('positive deflection factor', b-t-c*(reverse_root-chi))
    identity('lateral deflection factor', u-x-s*(reverse_root-chi))
    identity('tangential deflection identity', c*(u-x)-s*(b-t))
    identity('gain identity after positive denominator clearing',
             reverse_root*(c*t-s*u)-chi*(c*b-s*x))
    # Independent formal symbols x0,b0,u,t,m: difference is B*Snell residual.
    residual = u-x0-m*(b0-t)
    identity('slope difference follows from Snell residual',
             b0*u-x0*t-(b0-t)*(x0+m*b0)-b0*residual)

    nu = F(181, 100)
    k1, k2, k3 = F(1, 5), F(3, 3250), F(1, 25)
    check('glass and reverse roots exceed 4/5', F(13, 10)**2-1 > F(4, 5)**2)
    check('normal c exceeds 16/17 from wedge prior', F(9, 10) > F(16, 17)**2)
    check('normal s below 1/3 from wedge prior', F(1, 10) < F(1, 3)**2)
    check('reciprocal c bound', 1/F(16, 17) == F(17, 16))
    check('intersection prior bound', 1-F(1, 3)*F(5, 4) == F(7, 12))
    check('first gain cap', 1+F(1, 3)/F(8, 9) == F(11, 8))
    p1 = F(8)
    p2 = F(11, 8)*(p1+F(15, 4))+15/F(1, 2)
    p3 = 2*(p2+F(15, 4))+15/F(1, 12)
    check('first flat position cap', 5+6*F(1, 2) == p1)
    check('second flat position cap', p2 == F(1477, 32))
    check('third flat position cap', p3 == F(4477, 16))
    check('second offset cap', p2+F(15, 4) == F(1597, 32))
    check('third offset cap', p3+F(15, 4) == F(4537, 16))
    check('linear momentum lower bound coefficient', F(16, 17)+F(1, 3) == F(65, 51))
    # sqrt(1-v^2)>=1-v: squared slack 2v(1-v)>=0 on [0,1].
    v = Poly.var(0)
    identity('square root chord squared slack',
             1-v*v-(Poly(1)-v)*(Poly(1)-v)-2*v*(Poly(1)-v))

    observation_cap = F(50)
    final_k = nu/F(4, 5)*(p3+F(15, 4))
    check('last source coefficient constant', final_k == F(821197, 1280))
    remaining = 50-observation_cap/3
    check('observation amplitude within general margin threshold', 0 <= observation_cap < 150)
    check('positive last output coefficient', remaining == F(100, 3) and remaining > 0)
    final_margin = F(16, 17)*remaining/(final_k+F(17, 16)*observation_cap+F(65, 51)*remaining)
    check('last exact root margin', final_margin == F(6144000, 144367141))
    check('last root margin exceeds 1/25', final_margin > k3)
    check('last critical output threshold', 50*3 == 150)

    horizontal_min = F(16, 17)-F(65, 51)*k2
    check('second critical threshold gives 47/50 horizontal', horizontal_min == F(47, 50))
    check('horizontal threshold lies in unit interval', 0 < horizontal_min < 1)
    check('second slope exceeds 11/4', horizontal_min**2/(1-horizontal_min**2) > F(11, 4)**2)
    gain_factor = nu/(F(1, 12)*F(4, 5))
    check('second root to gain factor', gain_factor == F(543, 20))
    second_k = gain_factor*(p2+F(15, 4))
    check('second source coefficient constant', second_k == F(867171, 640))
    p3_lower = F(11, 2)-second_k*k2
    check('signed third position lower bound exact', p3_lower == F(8838487, 2080000))
    check('signed third position lower bound positive', p3_lower > 0)
    check('last glass slope lower bound', horizontal_min/nu == F(94, 181))
    check('last glass slope exceeds 1/2', horizontal_min/nu > F(1, 2))
    check('last incoming deflection square root radicand', nu**2-horizontal_min**2 == F(957, 400))
    check('last incoming deflection root upper 31/20', nu**2-horizontal_min**2 < F(31, 20)**2)
    check('last deflection threshold exact', 3*horizontal_min-F(31, 20) == F(127, 100))
    check('u at most 2/3 would force larger t', F(5, 9) > F(73, 100)**2)
    check('incompatible last u threshold', 2-F(73, 100) == F(127, 100))
    check('last output slope exceeds 8/9', F(4, 5) > F(8, 9)**2)
    check('positive last face output contradiction', 50*F(11, 4) > observation_cap)
    check('negative last face slope difference positive', horizontal_min-nu/3 == F(101, 300) > 0)
    output_lower = F(463, 9)-second_k*k2
    check('negative last face combined output coefficient', F(11, 2)+F(3, 2)+F(400, 9) == F(463, 9))
    check('negative last face exact output lower', output_lower == F(939626383, 18720000))
    check('negative last face contradiction exceeds 50', output_lower > observation_cap)
    check('negative last face strict rational slack', output_lower-50 == F(3626383, 18720000))
    check('all conditioned margins positive', 0 < k1 < 1 and 0 < k2 < 1 and 0 < k3 < 1)

    root = Path(__file__).resolve().parents[1]
    paths = [
        Path(__file__).resolve(),
        root/'paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md',
        root/'paper/ATTACK_PRIOR_MARGINS_2026_09_17.md',
        root/'paper/ATTACK_STATE_CONTRACTION_2026_09_17.md',
        root/'paper/RAY_TRANSFER_ELIMINATION.md',
        root/'paper/ATTACK_RAY_COORDINATES_2026_09_17.md',
    ]
    report = {
        'passed': all(c['passed'] for c in checks),
        'scope': 'Exact scalar and polynomial proof controls only; no optical evaluations, model imports, physical parameter vectors, or archived observations.',
        'check_count': len(checks),
        'polynomial_check_count': sum(c['kind'] == 'polynomial' for c in checks),
        'checks': checks,
        'constants': {
            'conditioned_absolute_output_bound': str(observation_cap),
            'first_root_lower_bound': str(k1),
            'second_root_lower_bound': str(k2),
            'third_root_lower_bound': str(k3),
            'third_root_stronger_fraction': str(final_margin),
            'second_root_contradiction_slack': str(output_lower-50),
        },
        'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    out = root/'experiments/results/attack_optical_separators_2026_09_17/optical_separators_control.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'check_count': len(checks), 'polynomial_check_count': report['polynomial_check_count'], 'report': str(out)}, indent=2))
    if not report['passed']:
        raise AssertionError([c['name'] for c in checks if not c['passed']])


if __name__ == '__main__':
    main()
