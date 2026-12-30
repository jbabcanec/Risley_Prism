"""Exact supporting arithmetic for S_research_sharper_bounds.md.

No optical observations, sampled hardware, optimizer, or archive replay.
The continuum argument is in the note; these checks replay its rational
majorants and polynomial bookkeeping. External theorems are not verified
by this script, and the results are not Lean formalizations.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sympy as sp


def ceil_fraction(x):
    return -(-x.numerator // x.denominator)


def upper_decimal(x, digits=8):
    n = ceil_fraction(x * 10**digits)
    return f"{n // 10**digits}.{n % 10**digits:0{digits}d}"


def strip_majorants():
    # Each bound holds for every real tilt state in R5, before perturbation.
    ain = (F(1, 50), F(1, 6), F(1, 3))
    aout = (F(1, 6), F(1, 3), F(1, 2))
    bmin = (F(129, 100), F(128, 100), F(5, 4))
    vmin = (F(98, 100), F(94, 100), F(86, 100))
    hmin = (F(121, 100), F(116, 100), F(108, 100))
    qmax = (F(46, 100), F(61, 100), F(3, 4))
    rmin = (F(88, 100), F(79, 100), F(33, 50))
    W, A, nmax = F(19, 20), F(31, 100), F(7, 5)
    width = F(1, 20)
    ds = A * width / (1 - width)
    da, pos = F(0), F(9, 8)
    rows = []
    for j, distance in enumerate((15, 15, 200)):
        assert W**2 + A**2 < 1
        assert bmin[j]**2 + ain[j]**2 < F(13, 10)**2
        assert vmin[j]**2 + aout[j]**2 < 1
        assert bmin[j] * W - ain[j] * A > hmin[j]
        if j < 2:
            assert ain[j] + nmax * A < qmax[j]
        # The final |q|<3/4 is R6's sharper endpoint result.
        assert rmin[j]**2 + qmax[j]**2 < 1

        rw = ds * (2*A + ds)
        dw = rw / (F(3, 2)*W)
        rb = da * (2*ain[j] + da)
        db = rb / (F(3, 2)*bmin[j])
        dq = da + ain[j]*dw + da*dw + nmax*ds + A*db + db*ds
        rr = dq * (2*qmax[j] + dq)
        dr = rr / (F(3, 2)*rmin[j])
        dan = dq + qmax[j]*dw + dq*dw + ds + A*dr + dr*ds
        dv = dr + dw + dr*dw + qmax[j]*ds + A*dq + dq*ds
        dh = db + nmax*dw + db*dw + ain[j]*ds + A*da + da*ds

        # These strict tests prove holomorphic square-root continuation
        # with Re(sqrt(z)) > half its real lower bound.
        assert rw < F(3, 4)*W**2
        assert rb < F(3, 4)*bmin[j]**2
        assert rr < F(3, 4)*rmin[j]**2
        assert db < bmin[j] and dv < vmin[j] and dh < hmin[j]
        gain = (nmax+db)*(1+dr)/((vmin[j]-dv)*(hmin[j]-dh))
        pos = gain*(pos+3*(ain[j]+da)/(bmin[j]-db))
        pos += distance*(aout[j]+dan)/(vmin[j]-dv)
        rows.append({name: upper_decimal(value) for name, value in
                     zip(('dq', 'dR', 'da_out', 'dv', 'dh', 'abs_position'),
                         (dq, dr, dan, dv, dh, pos))})
        da = dan
    assert pos < 400
    return {'strip_half_width_radians': str(width),
            'complex_response_bound': 800,
            'rows_are_rounded_up': rows}


def tails():
    # x=exp(-1/20) < 20/21, and union over three cube complements.
    ratio = F(20, 21)
    constant = 6*800*21*41**2
    assert constant == 169444800
    answers = []
    for power in (3, 5, 8, 12):
        target = F(1, 10**power)
        q, bound = 0, F(constant)*ratio
        while bound > target:
            q += 1
            bound *= ratio
        assert bound <= target < bound/ratio
        answers.append({'tail_target': f'1e-{power}', 'cutoff_q': q,
                        'cube_lattice_points': (2*q+1)**3})
    return {'prefactor': constant, 'ratio': str(ratio), 'cutoffs': answers}


def e4_graph_bounds():
    A,n,d,sigma,Q,B,w,R,X = sp.symbols('A n d sigma Q B w R X')
    vv = (A,n,d,sigma,Q,B,w,R,X)
    max_degree, max_norm = 0, 0
    for j in range(33):
        u = sp.Rational(j,128)
        q = sigma*w+B*A*u
        b = q*w-R*A*u
        v = R*w+q*A*u
        h = B*w-sigma*A*u
        expressions = (B**2+sigma**2-n**2, w**2+A**2*u**2-1,
                       R**2+q**2-1, v*h*X-d*b*h-Q*B*R,
                       w-sp.Rational(9,10), R-sp.Rational(1,2),
                       v-sp.Rational(1,2), h-1)
        for expr in expressions:
            p = sp.Poly(expr,*vv)
            denominator = sp.ilcm(*(c.q for c in p.coeffs()))
            pp = sp.Poly(denominator*expr,*vv)
            max_degree = max(max_degree,int(pp.total_degree()))
            max_norm = max(max_norm,int(sum(abs(c) for c in pp.coeffs())))
    assert max_degree <= 6 and max_norm <= 2**26
    dimension = 2*(5+1+33*3)+1
    assert dimension == 211
    assert 2*(13+33*11)+1+66+2+10 == 831 < 1024
    # Audit the example's logarithmic size with integer inequalities,
    # without attempting to expand an astronomically small rational.
    a,m = 10,134000
    height = 2**26*(a+1)**2*(m+1)
    assert height > 2*dimension+2*1024
    exponent = dimension*12**dimension
    base = 16*height*6**dimension
    digits = len(str(base))
    assert 10**(digits-1) <= base < 10**digits
    # eta=base^(-exponent)/2, so these are strict sufficient brackets.
    assert exponent*(digits-1) > 10**232
    assert exponent*digits+1 < 2*10**232
    return {'dimension':dimension,'even_degree_bound':6,
            'actual_graph_degree':max_degree,'actual_graph_norm':max_norm,
            'formula':'eta_JPT(a,m) = (16 H 6^211)^(-211*12^211)/2',
            'H':'2^26 (a+1)^2 (m+1)',
            'example_log10_inverse_eta_between':['10^232','2*10^232']}


def dimension_and_graph_counts():
    # Dimension count for the 25-state reduction, not a node certificate.
    shape_dimension, state_dimension, states = 12,3,25
    bad_projection_dimension = 2*shape_dimension+(state_dimension-1)*states
    assert bad_projection_dimension == 74 < state_dimension*states == 75
    pair_graph_variables = 2*2*(3+3*10)
    total = 24+states*pair_graph_variables+1
    assert pair_graph_variables == 132 and total == 3325
    # Per node: 132 equalities, at most two bounds per variable plus
    # 4 comparison inequalities. Extra guards fit inside 100000.
    conservative_constraints = states*(132+2*132+100+4)+48+3+24+2
    assert conservative_constraints < 100000
    return {'states':states,'bad_selection_dimension_bound':74,
            'selection_space_dimension':75,'graph_dimension':total,
            'constraint_budget':100000,
            'node_list_constructed':False,
            'certificate_search_executed':False}


def fixed_three_prism_design():
    from itertools import permutations
    denominator = 960000
    single = tuple(5*j for j in range(193))
    upstream = tuple(12*j for j in range(81))
    terminal = tuple(30*j for j in range(33))
    states = set()
    for i in range(3):
        for u in single:
            point = [0,0,0]
            point[i] = u
            states.add(tuple(point))
    for i,j in permutations(range(3),2):
        for u in upstream:
            for v in terminal:
                point = [0,0,0]
                point[i],point[j] = u,v
                states.add(tuple(point))
    assert len(states) == 15361
    assert all(0 <= x <= denominator//1000 for p in states for x in p)
    assert all({tuple(p[i] for i in pi) for p in states} == states
               for pi in permutations(range(3)))
    # Uniform bounds for the ray entering the last prism, for every
    # native shape in B on the small normalized cube U.
    assert F(423,1000)+9*F(31,100000) < F(43,100)
    assert F(43,100)**2+F(9,10)**2 < 1
    assert F(43,100)**2+F(6,5)**2 < F(13,10)**2
    assert F(31,100000)/F(99,100) < F(1,3000)
    assert F(43,100)/F(6,5) < F(9,25)
    assert F(43,100)/F(9,10) < F(12,25)
    assert F(9,25)/3000 < F(1,8000)
    position = F(8)
    for cap in (F(82,5),F(25)):
        exit_position = (position+F(27,25))*F(8000,7999)
        position = (1+F(12,25)/3000)*exit_position+15*F(12,25)
        assert position < cap
        position = cap
    assert position+F(27,25) < 27 < 50
    assert F(13,10)**2 > F(43,100)+2*F(43,100)**2
    dimension = 24+132*len(states)+1
    assert dimension == 2027677
    assert len(states)*500+48+3+24+2 < 10**7
    assert 2**50*denominator**2 > 2*dimension+2*10**7
    # The five-point affine geometry argument uses a one-prism
    # nonconstant response with degree in squared tilt at most four.
    assert len(upstream) > 4
    f,t = sp.symbols('f t')
    tau = t/(f+1)
    assert sp.factor((1+t*t)*f-t*(tau-t)
                     -f*(1+t*t+t*t/(f+1))) == 0
    return {'common_denominator':denominator,'distinct_states':len(states),
            'graph_dimension':dimension,'constraint_budget':10**7,
            'design_is_explicit':True,
            'minimization_executed':False,
            'noise_formula':'Delta=(16 H 6^N)^(-N*12^N), epsilon_shape=Delta/4',
            'H':'2^50 * 960000^2 * (a+1)^2 * (m+1)',
            'N':dimension}


def main():
    report = {'status':'EXACT_SUPPORTING_ARITHMETIC_PASSED_NOT_LEAN_FORMALIZED',
              'scope':'Universal analytic majorants and algebraic bookkeeping; no recovery experiment.',
              'strip':strip_majorants(),'tail':tails(),
              'last_prism_jpt':e4_graph_bounds(),
              'fixed_three_prism_design':fixed_three_prism_design(),
              'three_prism_design_reduction':dimension_and_graph_counts()}
    root = Path(__file__).resolve().parents[2]
    path = root/'experiments/results/p3_broad_2026_09_29/sharper_bounds_checks.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
