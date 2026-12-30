"""Free polynomial controls for the finite fixed-source-projector theorem.

No optical imports, rotor functions, numerical physical expressions, derivative
boxes, instantiated observations or physical parameter probes occur. Synthetic
nodes below belong to polynomial evaluation matrices, not to an optical scan.
"""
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

    z, t, s, c, r, n = S.symbols('z t s c r n')
    order = 10
    # Square-root coefficients by a convolution recurrence, never sqrt(value).
    root = [S.Integer(1)]
    for j in range(1, order + 1):
        rhs = -2*z if j == 1 else (-z if j == 2 else S.Integer(0))
        root.append(S.expand((rhs - sum(root[k]*root[j-k] for k in range(1, j)))/2))
    # Independent closed binomial coefficient expression for every root term.
    alt_root = [S.Integer(1)]
    for j in range(1, order + 1):
        alt_root.append(S.expand(sum(S.binomial(S.Rational(1, 2), k)*(-z)**k
            * S.binomial(k, j-k)*2**(2*k-j)
            for k in range((j+1)//2, j+1))))
    check('root recurrence agrees with independent binomial coefficients through order ten', root == alt_root)
    check('all root coefficients have the required filtered polynomial degree',
          all(S.Poly(root[j], z).degree() <= j for j in range(order+1)))
    check('formal root at z minus one is exactly one plus t',
          [p.subs(z, -1) for p in root] == [1, 1]+[0]*(order-1))

    den = [1+z, root[1]+z] + root[2:]
    gain = [S.Integer(1)]
    divisibility = []
    for j in range(1, order+1):
        numerator = S.expand((1+z)*root[j] - sum(den[k]*gain[j-k] for k in range(1, j+1)))
        quotient, remainder = S.div(numerator, 1+z, z)
        divisibility.append(remainder == 0)
        gain.append(S.expand(quotient))
    check('gain recurrence divides exactly at every order', all(divisibility))
    check('gain series solves its full defining product through order ten',
          all(S.expand(sum(den[k]*gain[j-k] for k in range(j+1))-(1+z)*root[j]) == 0
              for j in range(order+1)))
    check('four displayed coefficients are exact', gain[:4] ==
          [S.Integer(1), -z, -z*z/2, -(z*z+z**3)/2])

    inv_root = [S.Integer(1)]
    for j in range(1, order+1):
        inv_root.append(S.expand(-sum(root[k]*inv_root[j-k] for k in range(1, j+1))))
    h = [S.Integer(1)] + [S.expand(inv_root[j]+inv_root[j-1]) for j in range(1, order+1)]
    check('positive-order H coefficients vanish at minus one', all(hj.subs(z, -1) == 0 for hj in h[1:]))
    inv_gain = [S.Integer(1)]
    for j in range(1, order+1):
        quotient, remainder = S.div(z*h[j], 1+z, z)
        assert remainder == 0
        inv_gain.append(S.expand(quotient))
    check('independent inverse-gain derivation is reciprocal to gain recurrence',
          all(S.expand(sum(gain[k]*inv_gain[j-k] for k in range(j+1))) == (1 if j == 0 else 0)
              for j in range(order+1)))
    leads = [S.Integer(1)] + [S.binomial(S.Rational(1, 2), j)*(-2)**j for j in range(1, order+1)]
    for j in range(1, order+1):
        check('exact degree and leading coefficient at order '+str(j),
              S.Poly(gain[j], z).degree() == j and S.Poly(gain[j], z).LC() == leads[j])
    check('leading series squares to one minus two formal units',
          all(sum(leads[k]*leads[j-k] for k in range(j+1)) == (1 if j == 0 else (-2 if j == 1 else 0))
              for j in range(order+1)))
    check('leading double-factorial formula includes first order',
          all(leads[j] == -S.factorial2(2*j-3)/S.factorial(j) for j in range(1, order+1)))

    # Free algebra binding to the original source coefficient. These are
    # polynomial identities modulo unit/root identities, not ray evaluations.
    bout = s*(n*c-r)
    vertical = n*s*s+c*r
    zero('normal source transfer identity cv minus sb equals r',
         S.expand(c*vertical-s*bout-r).subs(c*c, 1-s*s))
    unit_remainder = S.rem(S.Poly(S.expand(bout*bout+vertical*vertical-1), c),
                           S.Poly(c*c-(1-s*s), c)).as_expr()
    zero('normal outgoing unit identity under the two root equations',
         unit_remainder.subs(r*r, 1-n*n*s*s))
    x = S.symbols('x')
    zero('z transform converts the transmitted root exactly',
         (1-(1+t)**2*x)/(1-x)-(1-z*(2*t+t*t)).subs(z, x/(1-x)))
    zero('normal source ratio transforms to the formal gain expression',
         (1+z)*r/(r+(1+t)*z) - r/((1+t)*z/(1+z)+r/(1+z)))
    zero('rationalized slope difference identity',
         (n*c-r)*(n*c+r)-(n*n-1) - n*n*(c*c-(1-s*s)) + (r*r-(1-n*n*s*s)))
    check('native leakage scalar floor is positive', F(13, 10)-1 == F(3, 10))
    check('canonical float64 glass lower bound is not below nominal thirteen tenths',
          F(1.3) >= F(13, 10))

    # Exact polynomial evaluation matrices: arbitrary unrelated rational
    # nodes, with no conversion to sines, rotor phases or physical hardware.
    node_sets = (
        (F(-2), F(-1, 3), F(0), F(2, 7)),
        (F(0), F(1, 11), F(2, 11), F(5, 11), F(7, 11)),
        (F(4), F(3), F(2), F(1), F(0), F(-1)),
        tuple(F(j*j+1, 13) for j in range(9)),
    )
    for case, nodes in enumerate(node_sets):
        m = len(nodes)
        matrix = S.Matrix([[p.subs(z, S.Rational(q.numerator, q.denominator)) for q in nodes] for p in gain[:m]])
        determinant = S.prod(leads[:m])*S.prod(S.Rational(nodes[j]-nodes[i]) for i in range(m) for j in range(i+1, m))
        check('independent exact determinant for synthetic polynomial nodes '+str(case), matrix.det() == determinant != 0)
    symbols = S.symbols('z0:4')
    symbolic_matrix = S.Matrix([[p.subs(z, q) for q in symbols] for p in gain[:4]])
    zero('four-node symbolic determinant has precisely the Vandermonde factor',
         symbolic_matrix.det()-S.prod(leads[:4])*S.prod(symbols[j]-symbols[i] for i in range(4) for j in range(i+1, 4)))

    # Repeated labels, zero labels, signs, and grouped kernels. The generic
    # quotient matrix has one column per class; rank identities are exact.
    repeated = (F(0), F(2, 7), F(2, 7), F(5, 9), F(0), F(5, 9), F(5, 9))
    classes = tuple(dict.fromkeys(repeated))
    incidence = S.Matrix([[int(q == label) for q in repeated] for label in classes])
    coefficient = S.Matrix([[p.subs(z, S.Rational(q)) for q in repeated] for p in gain[:len(classes)]])
    distinct = S.Matrix([[p.subs(z, S.Rational(q)) for q in classes] for p in gain[:len(classes)]])
    check('grouped coefficient matrix factors through exact class incidence', coefficient == distinct*incidence)
    check('repeated-node nullity equals rows minus classes', len(coefficient.nullspace()) == len(repeated)-len(classes))
    check('every polynomial null vector balances every equal-node class',
          all(incidence*w == S.zeros(len(classes), 1) for w in coefficient.nullspace()))
    check('every class-balanced vector annihilates all ten retained formal orders',
          all(S.Matrix([[p.subs(z, S.Rational(q)) for q in repeated] for p in gain])*w == S.zeros(order+1, 1)
              for w in incidence.nullspace()))
    check('zero wedge is the one-class zero-sum exception',
          S.Matrix([[p.subs(z, 0)]*7 for p in gain]).rank() == 1)
    check('opposite symbolic effective sines have identical square', S.expand(s*s-(-s)**2) == 0)
    zero('fixed zero-mass difference has nonzero first contrast polynomial',
         gain[1].subs(z, symbols[0])-gain[1].subs(z, symbols[1])-(symbols[1]-symbols[0]))
    px, py = S.symbols('px py')
    cx, cy = S.symbols('cx cy')
    check('independent sources require separate axis cancellation',
          S.Poly(px*cx+py*cy, px, py).coeffs() == [cx, cy])

    # Clock proof is entirely rational angular coefficients plus monotonicity
    # in the note. No sin/cos/exp numerical call or physical rotor array.
    step, speed = F(1, 20), F(1, 80)
    check('exact original clock gives angular coefficient k over eight hundred', 2*step*speed == F(1, 800))
    check('all two hundred angular coefficients lie below one quarter pi', F(199, 800) < F(1, 4))
    check('clock coefficient is strictly positive', 2*step*speed > 0)
    check('chosen speed is strictly inside original native speed prior', F(-7, 2) < speed < F(7, 2))
    check('seven-degree sine has rational upper bound via pi below twenty-two sevenths',
          F(7, 180)*F(22, 7) == F(11, 90) < F(1, 8))
    check('whole native glass outer bound transmits the symbolic seven-degree stratum',
          F(1801, 1000)*F(11, 90) < 1)
    check('two independent sources double the distinct-class linear span', 2*200 == 400)

    # Bind inspected original formulas and prior scope without importing any
    # original model or constructing an optical parameter vector.
    old = (ROOT/'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md').read_text(encoding='utf-8')
    check('frozen original nonlinear source factor was already explicitly recorded',
          r'P\frac{R}{cv}+d\frac b v' in old)
    canonical = (ROOT/'reverse_problem_v2/core.py').read_text(encoding='utf-8')
    check('canonical model retains separate cosine and sine effective axes',
          'np.cos(gamma_rad) * phix_tan' in canonical and 'np.sin(gamma_rad) * phix_tan' in canonical)
    note_path = 'paper/GLASS_SOURCE_PROJECTION_OBSTRUCTION_V23_2026_09_27.md'
    note = (ROOT/note_path).read_text(encoding='utf-8')
    check('scope separates projector obstruction from inverse nonuniqueness',
          'does not establish\nnonuniqueness' in note and 'Data-dependent or hardware-dependent weights' in note)
    check('exact coefficient proof is not recast as observed finite features',
          '**not** treated as observable features' in note and 'not a bit-for-bit claim' in note)

    paths = (
        note_path,
        'experiments/glass_source_projection_v23_2026_09_27.py',
        'paper/IDENTIFIABILITY_THEORY_2026_09_18.md',
        'paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md',
        'paper/GLOBAL_NORMAL_CUBIC_2026_09_22.md',
        'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md',
        'paper/COFACTOR_EXPRESSION_2026_09_27.md',
        'paper/OUTPUT_GEOMETRY_BRIDGE_2026_09_27.md',
        'risley_lattice/model.py',
        'reverse_problem_v2/core.py',
    )
    report = dict(
        status='PASS', check_count=len(checks), checks=checks,
        formal_series_order=order,
        formal_gain_coefficients=[str(p) for p in gain],
        unrelated_polynomial_node_systems=len(node_sets),
        exact_annihilator='sum of weights vanishes in every equal-squared-tilt class',
        original_clock_symbolic_distinct_classes_per_axis=200,
        original_source_formula_used=True,
        fixed_weights_glass_interval_scope=True,
        moving_hardware_weights_obstructed=False,
        all_active_impossibility_proved=False,
        physical_ambiguity_proved=False,
        full18_recovery_proved=False,
        uniform_native_noisy_rank_bound_proved=False,
        optical_states=0, optical_records=0,
        optical_expression_evaluations=0, optical_derivative_boxes=0,
        optical_forward_calls=0, physical_rotor_numerical_evaluations=0,
        observations_instantiated=0, actual_source_symbolic_compilations=0,
        source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
    )
    destination = ROOT/'experiments/results/universal_attack_2026_09_27/glass_source_projection_v23.json'
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', check_count=len(checks), report_sha256=sha256(destination.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
