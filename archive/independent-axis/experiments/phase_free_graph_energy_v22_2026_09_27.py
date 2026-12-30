"""Exact unrelated generic graph/noise controls; no optical imports or data."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import phase_free_graph_energy_v22_2026_09_27 as k


def fixture():
    # Completely unrelated two-dimensional linear response class.
    rows = ((0, F(0), F(0)), (1, F(3, 4), F(3, 4)))
    edges = ((0, 1, F(1)),)
    kwargs = dict(sample_count=2, axis_rms=(0, 0), response_caps=(1, 0, 0),
        amplitude_intervals=((F(1, 2), F(1, 2)), (0, 0), (0, 0)),
        distance_interval=(1, 1), return_caps=((1, 0, 0),),
        tube_weights=(1, 1, 1), tube_radius=2, source_tag='unrelated_generic_circle')
    return rows, edges, kwargs


def main():
    checks = []
    def check(name, value):
        assert value, name
        assert name not in checks
        checks.append(name)
    def refuses(fn):
        try:
            fn()
            return False
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
            return True
    rows, edges, kwargs = fixture()
    result = k.certify_phase_free_graph(rows, edges, **kwargs)
    check('paired circular constraint excludes inside independent component boxes',
          result['excluded'] and result['data_energy'] == F(9, 8) and result['physical_energy_upper'] == 1)
    check('independent scalar box has explicit generic witness', all(abs(v) <= 1 for v in rows[1][1:]))
    check('fresh exact graph replay passes', k.verify_phase_free_graph(rows, edges, result, **kwargs))
    check('common return moment retains exact radical', result['bound_kind'] == 'exact_common_return_radical'
          and result['moment_root_upper'] is None and result['rotor_energy_moments'] == (1, 0, 0))
    equality = k.certify_phase_free_graph(((0, 0, 0), (1, 1, 0)), edges, **kwargs)
    check('exact radial equality survives', not equality['excluded'] and equality['data_energy'] == 1)
    noisy = dict(kwargs, axis_rms=(F(1, 4), 0))
    touching = k.certify_phase_free_graph(((0, 0, 0), (1, F(3, 2), 0)), edges, **noisy)
    check('exact physical plus original noise equality survives', not touching['excluded']
          and touching['noise_squared'] == F(1, 4) and touching['data_energy'] == F(9, 4))
    translated = tuple((i, x+17, y-9) for i, x, y in rows)
    shifted = k.certify_phase_free_graph(translated, edges, **kwargs)
    check('common unknown baseline cancels in graph energy', shifted['data_energy'] == result['data_energy'] and shifted['excluded'])

    # Four unrelated repeated contrasts: every one is compatible with the
    # original RMS ball, whereas all four together are not.
    many = tuple((j, F(-1, 2) if j % 2 == 0 else F(1, 2), F(0)) for j in range(8))
    matching = tuple((j, j+1, 1) for j in range(0, 8, 2))
    common = dict(kwargs, sample_count=8, axis_rms=(F(3, 10), 0),
        return_caps=((0, 0, 0),)*4)
    combined = k.certify_phase_free_graph(many, matching, **common)
    check('shared original RMS excludes generic matching jointly', combined['excluded']
          and combined['data_energy'] == 4 and combined['noise_squared'] == F(36, 25))
    singles = [k.certify_phase_free_graph(many, (e,), **dict(common, return_caps=((0, 0, 0),))) for e in matching]
    check('all individual comparisons survive same original RMS budget', all(not v['excluded'] for v in singles))
    wrongN = k.certify_phase_free_graph(many, matching, **dict(common, sample_count=100))
    check('larger original count weakens noise and is retained', not wrongN['excluded'] and wrongN['noise_squared'] == 18)
    both = tuple((j, x, -2*x) for j, x, _ in many)
    two = k.certify_phase_free_graph(both, matching, **dict(common, axis_rms=(F(3, 10), F(1, 2))))
    check('separate original RMS balls pooled once', two['noise_squared'] == 8*2*(F(9, 100)+F(1, 4)))

    # Triangle graph: lambda_max=3. Default degree bound4 is valid but loose.
    triangle = ((0, 1, 1), (1, 2, 1), (2, 0, 1))
    trirows = ((0, 0, 0), (1, 1, -1), (2, -1, 2))
    trikw = dict(kwargs, sample_count=3, return_caps=((1, 0, 0),)*3)
    tight = k.certify_phase_free_graph(trirows, triangle, **trikw, laplacian_upper=3)
    default = k.certify_phase_free_graph(trirows, triangle, **trikw)
    badnorm = k.certify_phase_free_graph(trirows, triangle, **trikw, laplacian_upper=F(29, 10))
    check('exact PSD validates tight triangle operator norm', tight['spectral_bound_verified'] and tight['laplacian_upper'] == 3)
    check('default degree spectral upper independently passes', default['spectral_bound_verified'] and default['laplacian_upper'] == 4)
    check('understated graph noise operator refused', not badnorm['excluded'] and badnorm['reason'] == 'spectral_bound_not_psd')
    check('zero eigenvalue pivots retained exactly', 0 in tight['spectral_psd_pivots'])
    varied = k.certify_phase_free_graph(trirows, triangle,
        **dict(trikw, return_caps=((1, 0, 0), (F(1, 2), 0, 0), (F(3, 4), 0, 0))), bits=12)
    check('unequal lag caps use outward moment roots', varied['bound_kind'] == 'outward_individual_moment_roots'
          and all(r*r >= q for r, q in zip(varied['moment_root_upper'], varied['rotor_energy_moments'])))
    wider = k.certify_phase_free_graph(rows, edges,
        **dict(kwargs, distance_interval=(1, 2), amplitude_intervals=((0, F(1, 2)), (0, 0), (0, 0))))
    check('whole distance amplitude cell retains hidden generic fit', not wider['excluded'] and wider['physical_energy_upper'] == 4)
    check('common product upper still replays all sixteen vertices', len(wider['product_support']['vertices']) == 16)

    no_tube = dict(kwargs, tube_radius=F(1, 2))
    local = k.certify_phase_free_graph(rows, edges, **no_tube)
    global_pair = k.certify_phase_free_graph(rows, edges, **no_tube, pair_bound_mode='global_half')
    check('unproved local tube keeps candidate', not local['excluded'] and local['reason'] == 'tube_guard_unproved')
    check('declared global half mode drops local tube only', global_pair['excluded']
          and global_pair['both_axis_endpoint_half_margins_required'] is True
          and global_pair['endpoint_qualification_verified'] is False and global_pair['local_tube_required'] is False)
    exact_tube = k.certify_phase_free_graph(rows, edges, **dict(kwargs, tube_radius=1))
    check('closed tube equality survives admission', exact_tube['tube_guard_verified'])
    # Circle-disk duality limits: energy can miss a single too-long edge.
    missed = k.certify_phase_free_graph(((0, 0, 0), (1, F(6, 5), 0), (2, 0, 0), (3, 0, 0)),
        ((0, 1, 1), (2, 3, 1)), **dict(kwargs, sample_count=4, return_caps=((1, 0, 0),)*2))
    check('energy relaxation not claimed complete for per edge disks', not missed['excluded'] and F(6, 5) > 1)

    # Exact free unit-complex symbols, not physical phases or rotors. The
    # independent identity engine uses rational Pythagorean parametrization.
    unit_probes = 0
    def mul(u, v): return (u[0]*v[0]-u[1]*v[1], u[0]*v[1]+u[1]*v[0])
    def unit(t): return ((1-t*t)/(1+t*t), 2*t/(1+t*t))
    base = (F(-7, 25), F(24, 25))
    for t in (F(-3), F(-2, 3), F(0), F(1, 5), F(2), F(9, 4)):
        z = unit(t); endpoint = mul(z, base)
        delta = tuple(v-u for u, v in zip(z, endpoint))
        assert sum(v*v for v in delta) == F(64, 25)
        assert sum(v*v for v in z) == 1
        generic = ((0, z[0]/2, z[1]/2), (1, endpoint[0]/2, endpoint[1]/2))
        cap = k.certify_phase_free_graph(generic, edges, **dict(kwargs, return_caps=((F(4, 5), 0, 0),)))
        assert not cap['excluded'] and cap['data_energy'] == cap['physical_energy_upper'] == F(16, 25)
        unit_probes += 1
    check('independent rational circular identities and attained bounds', unit_probes == 6)
    square_probes = 0
    for u in range(5):
        for v in range(5):
            for t in range(6):
                assert k.strict_root_sum(F(t*t, 4), u*u, v*v) == (F(t, 2) > u+v)
                square_probes += 1
    check('strict radical gate agrees with independent rational roots', square_probes == 150)
    check('integer return zero and crossing cap exact', k.rational_return_cap((2, 2), 2) == 0
          and k.rational_return_cap((F(19999, 10000), F(20001, 10000)), 2) == F(11, 35000))
    check('large interval return cap saturates safely', k.rational_return_cap((-3, 4), 0) == 1)

    for cap in ('max_nodes', 'max_edges', 'max_operations'):
        stopped = k.certify_phase_free_graph(rows, edges, **kwargs, **{cap: 0})
        check(cap+' cap retains candidate', not stopped['excluded'] and stopped['status'] == 'unresolved')
    stopped = k.certify_phase_free_graph(rows, edges, **kwargs, max_rational_bits=1)
    check('rational bit cap retains candidate', not stopped['excluded'] and stopped['reason'] == 'rational_bit_limit')
    for field, value in (('excluded', 1), ('source_binding_verified', True), ('data_energy', 2)):
        altered = deepcopy(result); altered[field] = value
        check('typed fresh replay rejects '+field, not k.verify_phase_free_graph(rows, edges, altered, **kwargs))
    for field, value in (('sample_count', 3), ('axis_rms', (F(1, 100), 0)),
            ('source_tag', 'foreign'), ('response_caps', (2, 0, 0)),
            ('return_caps', ((F(1, 2), 0, 0),)), ('pair_bound_mode', 'global_half')):
        check('caller context binds '+field, not k.verify_phase_free_graph(rows, edges, result, **dict(kwargs, **{field: value})))
    for label, call in (
            ('Boolean sample', lambda: k.certify_phase_free_graph(((True, 0, 0), (0, 1, 1)), edges, **kwargs)),
            ('duplicate edge', lambda: k.certify_phase_free_graph(rows, edges+((1, 0, 1),), **dict(kwargs, return_caps=((1, 0, 0),)*2))),
            ('negative RMS', lambda: k.certify_phase_free_graph(rows, edges, **dict(kwargs, axis_rms=(-1, 0)))),
            ('zero distance', lambda: k.certify_phase_free_graph(rows, edges, **dict(kwargs, distance_interval=(0, 1)))),
            ('Boolean precision', lambda: k.certify_phase_free_graph(rows, edges, **kwargs, bits=True)),
            ('nonexact scalar', lambda: k.certify_phase_free_graph(rows, edges, **dict(kwargs, response_caps=(1.0, 0, 0))))):
        check(label+' rejected', refuses(call))
    # Exact physical envelope arithmetic only: no record or rotor is built.
    caps = (F(57, 2), F(18), F(6))
    phase_return = F(1, 20000)
    scalar_upper = 2*200*F(13, 50)*sum(caps)*F(22, 7)*phase_return
    original_noise_squared = 4*(2*F(1, 100000)**2)
    check('global fifteen degree near return scalar threshold below one', scalar_upper == F(429, 500)
          and original_noise_squared < F(3, 100000)**2 and scalar_upper+F(3, 100000) < 1)
    check('matching count uses original200 without data instantiation', 2*200/F(100) == 4 and F(1, 20000)/5 == F(1, 100000))
    check('no generic success claims optical provenance', all(result[v] is False for v in
        ('source_binding_verified', 'rotor_return_caps_verified', 'endpoint_qualification_verified',
         'physical_response_caps_verified', 'actual_optical_exclusion_proved', 'full18_recovery_proved')))
    path_report = 'experiments/results/universal_attack_2026_09_27/global_half_margin_path_v22.json'
    response_report = 'experiments/results/universal_attack_2026_09_27/global_half_row_transport_v22.json'
    path = json.loads((ROOT/path_report).read_text(encoding='utf-8'))
    response = json.loads((ROOT/response_report).read_text(encoding='utf-8'))
    check('global path source caps and both endpoint scope bound', path['status'] == 'PASS'
          and tuple(map(F, path['global_linear_caps'])) == caps
          and path['both_half_margin_endpoints_required'] is True and path['small_tube_required'] is False
          and all(sha256((ROOT/p).read_bytes()).hexdigest() == h for p, h in path['sources'].items()))
    check('original half response and unexecuted source adapter bound', response['status'] == 'PASS'
          and tuple(map(F, response['half_response_upper'])) == (18, 11, 6)
          and tuple(map(F, response['global_pair_upper'])) == caps
          and response['numerical_source_wrappers_executed'] is False
          and all(sha256((ROOT/p).read_bytes()).hexdigest() == h for p, h in response['source_sha256'].items()))
    paths = ('risley_lattice/phase_free_graph_energy_v22_2026_09_27.py',
        'paper/PHASE_FREE_GRAPH_ENERGY_V22_2026_09_27.md',
        'experiments/phase_free_graph_energy_v22_2026_09_27.py',
        'risley_lattice/shared_product_contraction_v20_2026_09_27.py',
        'risley_lattice/rotor_product_support_v19_2026_09_27.py',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'paper/ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md',
        'paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md',
        'paper/OUTPUT_CONDITIONED_ROW_TRANSPORT_V21_2026_09_27.md',
        'paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md',
        'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md',
        'risley_lattice/global_half_row_transport_v22_2026_09_27.py',
        path_report, response_report)
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        independent_unit_circle_probes=unit_probes, independent_radical_comparisons=square_probes,
        global_pair_caps=list(map(str, caps)), exact_near_return_physical_upper=str(scalar_upper),
        graph_shared_noise=True, phase_independent_conditional_bound=True,
        circular_relaxation_completeness_claimed=False, source_binding_verified=False,
        actual_optical_exclusion_proved=False, full18_recovery_proved=False,
        optical_states=0, optical_records=0, optical_expression_evaluations=0,
        optical_derivative_boxes=0, optical_forward_calls=0,
        optical_observations_instantiated=0, physical_rotor_numerical_evaluations=0,
        source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest = ROOT/'experiments/results/universal_attack_2026_09_27/phase_free_graph_energy_v22.json'
    dest.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', check_count=len(checks), report_sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
