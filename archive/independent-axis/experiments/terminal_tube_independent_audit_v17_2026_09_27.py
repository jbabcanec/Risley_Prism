"""Independent generic terminal-tube audit; no optical source is evaluated."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from itertools import product
from copy import deepcopy
import json
import sys
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import terminal_tube_v17_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as a


def rotate(vector, h, index):
    """Independent rational R(-index*omega), for generic planar vectors."""
    c, s = (1-h*h)/(1+h*h), -2*h/(1+h*h)
    x, y = map(F, vector)
    for unused in range(index):x, y = c*x-s*y, s*x+c*y
    return x, y


def main():
    checks = []
    def check(name, condition):
        assert bool(condition), name
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError, TypeError, KeyError, ArithmeticError):return True
    # Distinct four-row, two-axis nonlinear fixture with nonzero range distances.
    b = a.ExpressionBuilder();q = b.input('q');atom = (1+q.square()).sqrt()
    distance = q.square()+F(1, 4)
    centers = (atom+F(1, 2), 2*atom-F(1, 2), atom-F(1, 2), 2*atom+F(1, 2))
    dag = b.freeze(dict([('c'+str(i), c) for i, c in enumerate(centers)]+[('distance', distance)]))
    inputs = {'q': (F(-1, 2), F(1, 2))}
    rows = ((0, 0, 'c0', 'distance', 1), (0, 1, 'c1', 'distance', 2),
            (2, 0, 'c2', 'distance', 1), (2, 1, 'c3', 'distance', 2))
    dual = (-1, 1, 1, -1)
    opts = dict(original_sample_count=200, axis_rms=(F(1, 20), F(1, 20)),
                axis_multipliers=(2, 3), radius2=1,
                speed_interval=(F(-1, 100), F(1, 100)))
    cert = k.certify_terminal_tube(dag, inputs, rows, dual, **opts)
    check('distinct shared radical fixture excluded', cert['excluded'])
    check('outward dyadic enclosure of exact nonlinear minimum', F(83, 24)-F(1, 2**100) < cert['joint_functional_lower'] <= F(83, 24))
    check('separate axis multipliers charge original N', cert['weighted_rms_energy_budget'] == F(5, 2))
    check('nonzero projection distances retained', cert['projection_distance_intervals'] == (('distance', (F(1, 4), F(1, 2))),)*4)
    check('grouped expression is weaker', cert['evaluation']['output_intervals'][k.GROUPED][0] < cert['joint_functional_lower'])
    check('strict joint speed penalty is small enough', cert['weighted_residual_energy_lower'] > 3)
    check('actual fresh replay', k.verify_terminal_tube(dag, inputs, rows, dual, cert, **opts))
    check('complete source domain prefix retained', cert['program']['dag'].nodes[:len(dag.nodes)] == dag.nodes)
    check('all optical provenance remains false', all(cert[name] is False for name in (
        'optical_source_binding_verified', 'projection_premise_verified', 'slope_premise_verified',
        'original_candidate_coverage_verified', 'optical_exclusion_proved', 'physical_existence_proved', 'full18_recovery_proved')))
    # Independent symbolic completion-of-square and support identity.
    t, c, v, w, h = sp.symbols('t c v w h')
    check('Fenchel sign by independent exact identity', sp.cancel(w*(t-c)**2-2*v*(t-c)+v*v/w-(w*(t-c)-v)**2/w) == 0)
    cs, sn = (1-h*h)/(1+h*h), 2*h/(1+h*h)
    C2, S2 = cs*cs-sn*sn, 2*cs*sn
    # v0=(-1,1), v2=(1,-1): independent R(-2omega) convention.
    vx, vy = -1+C2-S2, 1-S2-C2
    check('two-axis second-lag norm identity', sp.cancel(vx*vx+vy*vy-32*h*h/(1+h*h)**2) == 0)
    check('support covers exact endpoint norm', cert['rotor_cut']['lower']**2 >= F(320000, 100020001))
    # Exact rational values of the shared radical; no optical function is used.
    points = ((F(0), F(1)), (F(7, 24), F(25, 24)), (F(-7, 24), F(25, 24)),
              (F(5, 12), F(13, 12)), (F(-5, 12), F(13, 12)))
    probes = 0
    for (qq, aa), hh, z in product(points, (F(-1, 100), F(-1, 300), F(0), F(1, 200), F(1, 100)),
                                   ((F(0), F(0)), (F(3, 5), F(4, 5)), (F(-5, 13), F(12, 13)))):
        assert aa*aa == 1+qq*qq
        cc = (aa+F(1, 2), 2*aa-F(1, 2), aa-F(1, 2), 2*aa+F(1, 2))
        delta = qq*qq+F(1, 4)
        # Independent forward rotation of a free disk point.
        point0 = z;point2 = rotate(z, -hh, 2)
        rr = (point0[0], point0[1], point2[0], point2[1])
        objective = sum(g*(delta*delta+m*m*(value-center)**2)
            for g, m, value, center in zip((2, 3, 2, 3), (1, 2, 1, 2), rr, cc))
        assert objective >= cert['weighted_residual_energy_lower'];probes += 1
    check('independent full disk and shared nuisance energy comparisons', probes == 75)
    # An implicit graph, not independent arbitrary center intervals.
    ib = a.ExpressionBuilder();iq = ib.input('q');ia = (1+iq.square()).sqrt()
    ic = [ib.input('c'+str(i)) for i in range(4)]
    expected = (ia+F(1, 2), 2*ia-F(1, 2), ia-F(1, 2), 2*ia+F(1, 2))
    io = {'c'+str(i): x for i, x in enumerate(ic)};io['distance'] = iq.square()+F(1, 4)
    for i in range(4):io['equation'+str(i)] = ic[i]-expected[i]
    idag = ib.freeze(io);ibox = {'q': inputs['q'], **{'c'+str(i): (F(-4), F(4)) for i in range(4)}}
    graph = dict(graph_equalities=tuple('equation'+str(i) for i in range(4)), graph_multipliers=tuple(2*vv for vv in dual))
    bare = k.certify_terminal_tube(idag, ibox, rows, dual, **opts)
    constrained = k.certify_terminal_tube(idag, ibox, rows, dual, **opts, **graph)
    check('independent centers cannot replace graph correlation', not bare['excluded'])
    check('actual zero equations restore exact shared radical cancellation', constrained['joint_functional_lower'] == cert['joint_functional_lower'] and constrained['excluded'])
    check('graph equality provenance not called optical', constrained['graph_zero_premises'] == graph['graph_equalities'] and not constrained['original_candidate_coverage_verified'])
    check('implicit graph replay', k.verify_terminal_tube(idag, ibox, rows, dual, constrained, **opts, **graph))
    check('wrong equality multiplier changes certificate', not k.verify_terminal_tube(idag, ibox, rows, dual, constrained, **opts,
        **dict(graph, graph_multipliers=(2, -2, -2, 2))))
    # Distinct generic norm with nonzero cross determinants tests rotation signs.
    nb = a.ExpressionBuilder();nd = nb.freeze({'center': nb.constant(0), 'distance': nb.constant(0)})
    vectors = ((1, (1, 2)), (4, (-3, 1)), (7, (2, -3)))
    nr = tuple((j, axis, 'center', 'distance', 1) for j, vec in vectors for axis in (0, 1))
    nv = tuple(F(x) for j, vec in vectors for x in vec)
    no = dict(original_sample_count=200, axis_rms=(1, 2), axis_multipliers=(1, 2),
              radius2=F(9, 16), speed_interval=(F(-1, 5), F(1, 4)))
    nc = k.certify_terminal_tube(nd, {}, nr, nv, **no)
    norm_probes = 0
    for hh in (F(-1, 5), F(-1, 9), F(0), F(1, 11), F(1, 4)):
        values = tuple(rotate(vec, hh, j) for j, vec in vectors)
        xx, yy = sum(p[0] for p in values), sum(p[1] for p in values)
        norm2 = xx*xx+yy*yy
        assert norm2 <= nc['rotor_cut']['norm_enclosure']['squared_norm_upper']
        assert F(9, 16)*norm2 <= nc['rotor_cut']['lower']**2
        norm_probes += 1
    check('independent generic complex support probes', norm_probes == 5)
    check('actual row axes grouped without sign reversal', nc['rotor_rows'] == tuple((j, F(vec[0]), F(vec[1]), F(0)) for j, vec in vectors))
    fallback = k.certify_terminal_tube(nd, {}, nr, nv, **no, rotor_max_degree=0)
    check('norm degree cap keeps sound whole-speed fallback', fallback['rotor_cut']['norm_enclosure']['termination'] == 'degree_limit' and not fallback['excluded'])
    # Scalar image topology and threshold-band premise.
    p = k.restricted_projection((-3, 2), (False, True), (-1, 4), -4)
    check('working-band interior endpoint is attained', p['projected_output'] == -1 and p['projection_is_attained'] and p['distance'] == 3)
    p = k.restricted_projection((-3, 2), (True, False), (2, 3), 2)
    check('open right endpoint touching band remains empty', p['status'] == 'empty')
    p = k.restricted_projection((-3, 2), (False, False), (-5, 3), 4)
    check('limiting inverse at open upper endpoint has no root assertion', p['projected_output'] == 2 and not p['projection_is_attained'] and not p['physical_root_existence_proved'])
    p = k.restricted_projection((-3, 2), (False, False), (-1, 1), F(1, 3))
    check('interior observation has zero range distance', p['distance'] == 0 and p['projected_output'] == F(1, 3))
    check('asymmetric working-band exact boundary', k.rms_working_band_guard(2, (-1, 5), 9, 1)['covered'])
    check('negative slack cannot survive squared test', not k.rms_working_band_guard(6, (-1, 5), 1, 0)['covered'])
    check('original N cannot be silently replaced', not k.rms_working_band_guard(2, (-1, 5), 200, F(1, 4))['covered'])
    # Equality, zero branches and required source domains.
    eb = a.ExpressionBuilder();ed = eb.freeze({'c': eb.constant(2), 'distance': eb.constant(0)})
    er = ((0, 0, 'c', 'distance', 3),);eo = dict(original_sample_count=1, axis_rms=(6, 0),
        axis_multipliers=(2, 0), radius2=0, speed_interval=(-10, 10))
    ec = k.certify_terminal_tube(ed, {}, er, (-36,), **eo)
    check('zero-radius exact Fenchel optimum boundary retained', ec['weighted_residual_energy_lower'] == 72 == ec['weighted_rms_energy_budget'] and not ec['excluded'])
    check('zero-multiplier nonzero dual refused', refuses(lambda: k.certify_terminal_tube(ed, {}, ((0, 1, 'c', 'distance', 3),), (1,), **eo)))
    check('duplicate actual residual refused', refuses(lambda: k.certify_terminal_tube(ed, {}, er+er, (0, 0), **eo)))
    check('Boolean sample index refused', refuses(lambda: k.certify_terminal_tube(ed, {}, ((False, 0, 'c', 'distance', 3),), (0,), **eo)))
    check('negative slope refused', refuses(lambda: k.certify_terminal_tube(ed, {}, ((0, 0, 'c', 'distance', -1),), (0,), **eo)))
    check('unknown equality output refused', refuses(lambda: k.certify_terminal_tube(ed, {}, er, (0,), **eo, graph_equalities=('foreign',), graph_multipliers=(1,))))
    neg = a.ExpressionBuilder();negd = neg.freeze({'c': neg.constant(2), 'distance': neg.constant(-1)})
    bad = k.certify_terminal_tube(negd, {}, er, (-36,), **eo)
    check('negative distance graph remains unresolved', not bad['excluded'] and bad['reason'] == 'projection_distance_nonnegativity_unresolved')
    db = a.ExpressionBuilder();x = db.input('x');unused = x.reciprocal()
    dd = db.freeze({'c': db.constant(2), 'distance': db.constant(0), 'canceled': unused-unused})
    dc = k.certify_terminal_tube(dd, {'x': (-1, 1)}, er, (-36,), **eo)
    check('canceled source reciprocal domain cannot disappear', not dc['excluded'] and dc['evaluation']['status'] == 'unresolved')
    for kwargs in ({'max_nodes': 0}, {'max_operations': 0}):
        limited = k.certify_terminal_tube(dag, inputs, rows, dual, **opts, **kwargs)
        check('resource refusal '+str(kwargs), not limited['excluded'] and limited['status'] == 'unresolved')
    limited = k.certify_terminal_tube(dag, inputs, rows, dual, **opts, max_polynomial_operations=0)
    check('collection failure leaves complete grouped expression', limited['program']['status'] == 'ready' and limited['program']['available_outputs'] == (k.GROUPED,))
    # Replay binds actual source/input/row/equality/radius and preserves typed flags.
    for key, value in (('excluded', 1), ('weighted_residual_energy_lower', F(100)),
                       ('optical_exclusion_proved', True)):
        tampered = deepcopy(cert);tampered[key] = value
        check('typed result corruption '+key, not k.verify_terminal_tube(dag, inputs, rows, dual, tampered, **opts))
    check('changed source box rejected', not k.verify_terminal_tube(dag, {'q': (0, 0)}, rows, dual, cert, **opts))
    check('changed radius rejected', not k.verify_terminal_tube(dag, inputs, rows, dual, cert, **dict(opts, radius2=0)))
    check('changed original budget rejected', not k.verify_terminal_tube(dag, inputs, rows, dual, cert, **dict(opts, original_sample_count=199)))
    check('changed speed interval rejected', not k.verify_terminal_tube(dag, inputs, rows, dual, cert, **dict(opts, speed_interval=(0, 0))))
    tampered = deepcopy(cert);tampered['rotor_cut']['lower'] = 0
    check('forged rotor support rejected', not k.verify_terminal_tube(dag, inputs, rows, dual, tampered, **opts))
    source_paths = (
        'risley_lattice/terminal_tube_v17_2026_09_27.py',
        'paper/TERMINAL_TUBE_V17_2026_09_27.md',
        'experiments/terminal_tube_v17_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/terminal_tube_v17.json',
        'paper/TERMINAL_TUBE_INDEPENDENT_AUDIT_V17_2026_09_27.md',
        'experiments/terminal_tube_independent_audit_v17_2026_09_27.py',
        'risley_lattice/rotor_bernstein_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths},
        independent_full_energy_probes=probes, independent_complex_norm_probes=norm_probes,
        generic_joint_lower='83/24', generic_energy_budget='5/2',
        author_source_unchanged=True, optical_source_binding_verified=False,
        physical_exclusion_proved=False, full18_recovery_proved=False,
        optical_states=0, optical_records=0, optical_expression_evaluations=0,
        optical_derivative_boxes=0, optical_forward_calls=0,
        rotor_expression_evaluations=0, observations_instantiated=0)
    path = ROOT/'experiments/results/universal_attack_2026_09_27/terminal_tube_independent_audit_v17.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({name: report[name] for name in ('status', 'check_count', 'independent_full_energy_probes', 'independent_complex_norm_probes')}))


if __name__ == '__main__':main()
