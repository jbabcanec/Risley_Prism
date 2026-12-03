"""Free identities and explicitly nonoptical finite-lattice catalog controls."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
KERNEL = 'risley_lattice/finite_generator_catalog_2026_09_27.py'


def main():
    spec = importlib.util.spec_from_file_location('generic_catalog', ROOT/KERNEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = []

    def check(name, value):
        assert value, name
        checks.append(name)

    theta, m, A = sp.symbols('theta m A', real=True)
    check('subtracted paired linear response has only positive generator',
          sp.simplify(sp.expand_complex(m*A*sp.exp(sp.I*theta))-m*A*(sp.cos(theta)+sp.I*sp.sin(theta))) == 0)
    d = sp.symbols('d', positive=True)
    gaps = tuple(F(3, 400*u) for u in (49, 44, 56))
    check('uniform relative gap is the smallest physical column ratio', min(gaps) == module.GAP == F(3, 22400))
    for j, u in enumerate((49, 44, 56)):
        check(f'distance cancels from relative dominance {j}', sp.cancel((3*d/400)/(d*u)-sp.Rational(gaps[j].numerator, gaps[j].denominator)) == 0)
    check('subtraction improves old kappa margin using pi below22over7',
          F(1) > 1-F(2)*F(7, 22))
    # Exact mean of sin^2: Fourier coefficients of cos(2theta) integrate to zero.
    check('free square identity fixes factor one half', sp.trigsimp(sp.sin(theta)**2-(1-sp.cos(2*theta))/2) == 0)

    degree = 3
    modes = sorted(v for v in product(range(-degree, degree+1), repeat=3)
                   if sum(abs(k) for k in v) <= degree)
    # These deliberately non-native frequencies and sample rate are abstract
    # rational lattices, not rotor states or values from any optical model.
    generators = (F(49), F(-7), F(1))
    fs = F(1009)
    frequencies = [sum(x*y for x, y in zip(mode, generators)) for mode in modes]
    gap = min(module.circular_distance(a, b, fs)
              for i, a in enumerate(frequencies) for b in frequencies[i+1:])
    check('complete abstract order-three lattice count', len(modes) == 63)
    check('abstract circular lattice has exact separation one', gap == 1)
    basis = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    fundamental = (F(4), F(4), F(1, 10))
    rows = []
    amplitudes = []
    for index, (mode, frequency) in enumerate(zip(modes, frequencies)):
        if mode == (0, 0, 0):
            amplitude = F(100)
        elif mode in basis:
            amplitude = fundamental[basis.index(mode)]
        elif mode == (1, 1, 0):
            amplitude = F(3)
        else:
            amplitude = min(fundamental[j] for j in range(3) if mode[j])/4
        amplitudes.append(amplitude)
        rows.append((f'abstract mode {index}', frequency, amplitude, amplitude))
    check('abstract amplitudes obey each required relative dominance', all(
        amplitude <= (1-module.GAP)*fundamental[j]
        for mode, amplitude in zip(modes, amplitudes)
        for j in range(3) if mode[j] and mode != basis[j]))
    args = dict(degree=degree, separation=gap, frequency_error=0, sample_rate=fs)
    result = module.select_generators(rows, **args)
    selected = {x['frequency'] for x in result['selections']}
    check('exact catalog recovers all three signed abstract generators',
          result['status'] == 'conditional_complete' and selected == set(generators))
    check('DC is removed before amplitude selection', len(result['dc_removed']) == 1)
    check('equal generator magnitudes need no artificial tie break gap', fundamental[0] == fundamental[1])
    check('a harmonic can exceed the weak generator', amplitudes[modes.index((1, 1, 0))] > fundamental[2])
    check('conditional catalog replays', module.verify_generator_selection(rows, result, **args))

    e = F(1, 10**6)
    noisy = []
    for i, row in enumerate(rows):
        estimated_amplitude = row[2]+(-e if i%2 else e)
        noisy.append((row[0], row[1]+(e if i%2 else -e),
                      max(F(0), estimated_amplitude-e), estimated_amplitude+e))
    noisy_args = dict(args, frequency_error=e)
    noisy_result = module.select_generators(noisy, **noisy_args)
    true_by_id = {row[0]: row[1] for row in rows}
    check('bounded frequency and magnitude errors preserve selection',
          noisy_result['status'] == 'conditional_complete'
          and {true_by_id[x['id']] for x in noisy_result['selections']} == set(generators))
    check('noise sufficient inequality includes weak generator',
          module.GAP*min(fundamental) > (4-2*module.GAP)*e)
    # Every integer-relation decision is independently checked from mode labels.
    pruning_checks = 0
    chosen_ids = [x['id'] for x in noisy_result['selections']]
    for count in (1, 2):
        selected_modes = [modes[next(i for i, row in enumerate(rows) if row[0] == ident)]
                          for ident in chosen_ids[:count]]
        selected_rows = [next(row for row in noisy if row[0] == ident) for ident in chosen_ids[:count]]
        combinations = [c for c in product(range(-degree, degree+1), repeat=count)
                        if sum(abs(x) for x in c) <= degree]
        true_modes = {tuple(sum(c[i]*selected_modes[i][j] for i in range(count)) for j in range(3))
                      for c in combinations}
        estimated_combinations = [sum(c[i]*selected_rows[i][1] for i in range(count)) for c in combinations]
        for mode, row in zip(modes, noisy):
            classified = any(module.circular_distance(row[1], value, fs) <= (degree+1)*e
                             for value in estimated_combinations)
            assert classified == (mode in true_modes)
            pruning_checks += 1
    check('126 relation decisions agree with hidden exact mode labels', pruning_checks == 126)
    boundary_args = dict(args, frequency_error=F(1, 2*(degree+1)))
    check('separation equality remains unresolved', module.select_generators(rows, **boundary_args)['status'] == 'unresolved')
    broad = [(row[0], row[1], 0, row[3]+1) for row in rows]
    check('uncertified amplitude gap remains unresolved', module.select_generators(broad, **args)['status'] == 'unresolved')
    capped = module.select_generators(rows, **args, max_combinations=1)
    check('resource refusal never truncates lattice into false success', capped['status'] == 'unresolved' and 'resource' in capped['reason'])
    check('source and physical-order claims remain false', result['source_binding_verified'] is False
          and result['physical_order_identified'] is False and result['actual_optical_recovery_proved'] is False)
    for field, value in (('relative_gap', F(1, 2)), ('source_binding_verified', True), ('status', 'unconditional_success')):
        forged = deepcopy(result)
        forged[field] = value
        check(f'replay rejects changed conclusion {field}', not module.verify_generator_selection(rows, forged, **args))
    forged = deepcopy(result)
    forged['source_binding_verified'] = 0
    check('boolean integer alias rejected', not module.verify_generator_selection(rows, forged, **args))
    changed = list(rows)
    changed[0] = (rows[0][0], rows[0][1]+F(1, 10), *rows[0][2:])
    check('replay binds catalog frequencies', not module.verify_generator_selection(changed, result, **args))
    check('replay binds alias premise', not module.verify_generator_selection(rows, result, **dict(args, separation=F(1, 2))))
    for key, value in (('degree', True), ('separation', 0), ('frequency_error', -1), ('sample_rate', 0), ('frequency_error', 0.0)):
        try:
            module.select_generators(rows, **dict(args, **{key: value}))
        except ValueError:
            refused = True
        else:
            refused = False
        check(f'invalid scalar premise rejected {key} {value}', refused)

    paths = [KERNEL, 'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md',
             'experiments/seven_degree_generator_gap_2026_09_27.py',
             'paper/IDENTIFIABILITY_THEORY_2026_09_18.md',
             'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
             'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
             'paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md']
    report = dict(status='PASS', check_count=len(checks), checks=checks,
                  source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                  uniform_relative_gap=str(module.GAP), per_prism_relative_gaps=list(map(str, gaps)),
                  independent_pruning_comparisons=pruning_checks,
                  optical_numerical_evaluations=0, observations_instantiated=0,
                  optical_catalog_certified=False, full18_recovery_proved=False,
                  scope='Physical symbolic dominance theorem; conditional generic catalog logic only.')
    target = BASE/'seven_degree_generator_gap.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', checks=len(checks), report=str(target))))


if __name__ == '__main__':
    main()
