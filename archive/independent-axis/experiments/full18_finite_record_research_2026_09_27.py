"""Exact counting/alias checks for the research transfer; no optical evaluations."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import hashlib
import json
import sympy as s

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    def check(label, condition):
        assert bool(condition), label
        checks.append(label)
    def zero(label, expression):
        check(label, s.simplify(expression) == 0)

    counts = []
    for order in range(1, 6):
        shell = sum(sum(abs(x) for x in v) == order
                    for v in product(range(-order, order + 1), repeat=3))
        ball = sum(sum(abs(x) for x in v) <= order
                   for v in product(range(-order, order + 1), repeat=3))
        check(f'shell {order}', shell == 4 * order**2 + 2)
        check(f'ball {order}', ball == (4*order**3+6*order**2+8*order+3)//3)
        counts.append(ball)
    check('declared potential counts', counts == [7, 25, 63, 129, 231])

    r = s.symbols('r', positive=True)
    # Derive the tail independently from r*d/dr applied to the geometric tail.
    for start in range(1, 7):
        geometric = r**start/(1-r)
        second_moment = r*s.diff(r*s.diff(geometric, r), r)
        derived = 4*second_moment + 2*geometric
        declared = r**start*(4*(start**2/(1-r)+2*start*r/(1-r)**2
                               +r*(1+r)/(1-r)**3)+2/(1-r))
        zero(f'tail from generating function {start}', derived-declared)
        following = (4*r*s.diff(r*s.diff(r**(start+1)/(1-r), r), r)
                     +2*r**(start+1)/(1-r))
        zero(f'one shell removed {start}', declared-following-(4*start**2+2)*r**start)

    stride_limits = []
    for count, expected in [(7, 15), (25, 4), (63, 1)]:
        stride = 199//(2*count-1)
        check(f'stride limit q={count}', stride == expected)
        check(f'stride fits q={count}', (2*count-1)*stride <= 199)
        check(f'next stride fails q={count}', (2*count-1)*(stride+1) > 199)
        stride_limits.append(stride)
    check('degree four exceeds raw count', 2*129 > 200)
    check('degree four after DC difference still exceeds count', 2*128 > 199)
    check('per-axis RMS combined squared factor', 2*200 == 20**2)

    # Free exact frequency constants only; no time series or optical values.
    n = s.Matrix([s.sqrt(10), s.sqrt(11), (20-s.sqrt(10)-2*s.sqrt(11))/3])
    check('sqrt10 rational enclosure', 3**2 < 10 < F(16,5)**2)
    check('sqrt11 rational enclosure', F(33,10)**2 < 11 < F(10,3)**2)
    low = (F(20)-F(16,5)-2*F(10,3))/3
    high = (F(20)-3-2*F(33,10))/3
    check('third enclosure declared', (low, high) == (F(152,45), F(52,15)))
    check('all speeds positive native distinct', 0 < 3 < F(16,5) < F(33,10)
          < F(10,3) < low < high < F(7,2))
    zero('exact sampling relation', (s.Matrix([[1,2,3]])*n)[0]-20)
    first = (1,2,0); second = (0,0,-3)
    check('aliased modes in degree three shell', sum(map(abs, first)) == 3
          and sum(map(abs, second)) == 3)
    zero('two sampled frequencies differ by one sample rate',
         sum((a-b)*c for a,b,c in zip(first, second, n))-20)
    basis = s.Matrix([[0,1,0],[0,0,1],[s.Rational(20,3),-s.Rational(1,3),-s.Rational(2,3)]])
    zero('basis coefficient determinant', basis.det()-s.Rational(20,3))
    check('biquadratic basis square classes distinct',
          all(s.integer_nthroot(v,2)[1] is False for v in (10,11,110)))
    check('no nonzero DC alias below order six by native magnitude', F(7,2)*5 < 20)

    index_path = ROOT/'tmp/full18_finite_record_research_2026_09_27/source_index.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    for name, expected in index['sha256'].items():
        check('primary evidence hash '+name,
              hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected)
    source_paths = [
        'paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md',
        'experiments/full18_finite_record_research_2026_09_27.py',
        'tmp/full18_finite_record_research_2026_09_27/source_index.json',
        *index['sha256'].keys(),
    ]
    report = {
        'status': 'PASS', 'check_count': len(checks), 'checks': checks,
        'source_sha256': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                          for name in source_paths},
        'potential_mode_counts': counts,
        'max_integer_strides_at_first_three_counts': stride_limits,
        'optical_states': 0, 'optical_records': 0,
        'optical_expression_evaluations': 0, 'optical_derivative_boxes': 0,
        'optical_forward_calls': 0, 'observations_instantiated': 0,
        'scope': 'Exact scalar counting/alias research controls only; conditional transfer, no optical recovery.',
    }
    target = ROOT/'experiments/results/universal_attack_2026_09_27/full18_finite_record_research.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'PASS {len(checks)}; no optical executions or observations')


if __name__ == '__main__':
    main()
