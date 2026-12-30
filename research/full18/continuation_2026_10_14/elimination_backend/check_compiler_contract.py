"""Independent scope/branch/data audit of both complete-record graph encodings.

This complements the symbolic optical proof in check_backend_identities.py.
It is not a timed inverse solve and never reads generating hardware values.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

import compiler as c
z3 = c.z3
HERE = Path(__file__).resolve().parent
RECORD_PATH = HERE.parents[1] / 'continuation_2026_10_13/roundtrip_demo/scan_input.json'
IDENTITY_PATH = HERE.parents[1] / 'continuation_2026_10_13/analytic_rotor_lift'
sys.path.insert(0, str(IDENTITY_PATH))
import check_backend_identities as identities


def require_atom(atoms, expected):
    if not any(atom.eq(expected) for atom in atoms):
        raise AssertionError('Missing exact constraint: '+str(expected))


def prior_contract(problem):
    v = problem.variables
    prior = problem.constraints[:37]
    caps, _ = c.algebraic_caps()
    expected = []
    for prefix, count, cap in (('speed_', 3, 'speed_step'), ('wedge_', 3, 'wedge'),
                                ('phase_', 3, 'phase_half')):
        for i in range(1, count+1):
            expected.extend((v[prefix+str(i)] >= -caps[cap],
                             v[prefix+str(i)] <= caps[cap]))
    for name in ('beam_x', 'beam_y'):
        expected.extend((v[name] >= -caps['beam'], v[name] <= caps['beam']))
    for name, lo, hi in (('source_x', -5, 5), ('source_y', -5, 5),
                         ('gap', 2, 15), ('distance', 50, 200)):
        expected.extend((v[name] >= lo, v[name] <= hi))
    t2 = v['beam_x']*v['beam_x']+v['beam_y']*v['beam_y']
    Q = 1+t2
    h = v['index_h']
    expected.extend((h > 0, h*h >= c.rational('169/100')*Q-t2,
                      h*h <= c.rational('81/25')*Q-t2))
    for name in ('index_c2', 'index_c3'):
        expected.extend((v[name] >= (c.rational('169/100')-1)*Q,
                         v[name] <= (c.rational('81/25')-1)*Q))
    assert len(expected) == len(prior) == 37
    for atom in expected:
        require_atom(prior, atom)
    # The shared chart really has 18 independent hardware coordinates, with
    # refractive indices reconstructed from h,c2,c3 and the same beam slope.
    assert len(problem.physical) == 18
    return {'full_native_prior_atoms_checked': len(prior),
            'prior_endpoints_included': True,
            'exact_decimal_glass_bounds': ['13/10', '9/5']}


def record_and_guards(problem, record, raw):
    v = problem.variables
    counts = problem.metadata['constraint_counts']
    assert record.epsilon == F(raw['observation_error_per_coordinate_exact'])
    assert problem.metadata['complete_record'] is True
    assert problem.metadata['selected_samples'] == [s.k for s in record.samples]
    assert problem.metadata['record_sha256'] == hashlib.sha256(RECORD_PATH.read_bytes()).hexdigest()
    assert problem.query_constraints() == []
    offset = counts['prior']+counts['shared_rotor']
    observation_checks = guard_checks = root_checks = 0
    guard_set = []
    for sample, input_row in zip(record.samples, raw['samples']):
        assert sample.k == input_row['sample']
        assert F(input_row['time_exact']) == F(sample.k, 20)
        assert (sample.x, sample.y) == (F(input_row['x']), F(input_row['y']))
        k = sample.k
        if problem.metadata['variant'] == 'direct':
            rotor_atoms = 6
        else:
            m = problem.metadata['radix']
            q = (k+(m-1)//2)//m
            rotor_atoms = 12 if q % 2 else 6
        offset += rotor_atoms
        optical = problem.constraints[offset:offset+67]
        for j in range(1, 4):
            prefix = f'k{k}_p{j}_'
            for suffix in ('P', 'E', 'Z', 'remaining_distance_numerator'):
                atom = v[prefix+suffix] > 0
                require_atom(optical, atom)
                guard_checks += 1
            require_atom(optical, 3+v[prefix+'dot_u_p'] > 0)
            guard_checks += 1
            if j > 1:
                require_atom(optical, v[prefix+'H'] > 0)
                guard_checks += 1
            E, P, D, L2 = [v[prefix+suffix] for suffix in ('E','P','D','Lprev2')]
            index_c = v['index_h']*v['index_h']-1 if j == 1 else v['index_c'+str(j)]
            require_atom(optical, E*E == P*P-D*index_c*L2)
            root_checks += 1
            if j > 1:
                H = v[prefix+'H']; Zprev = v[f'k{k}_p{j-1}_Z']
                require_atom(optical, H*H == Zprev*Zprev+index_c*L2)
                root_checks += 1
        guard_set.extend(optical)
        offset += 67
        observations = problem.constraints[offset:offset+4]
        eps = c.rational(record.epsilon)
        for output, measurement in zip(problem.sample_outputs[k], (sample.x, sample.y)):
            require_atom(observations, output >= c.rational(measurement)-eps)
            require_atom(observations, output <= c.rational(measurement)+eps)
            observation_checks += 2
        offset += 4
    assert offset == len(problem.constraints)
    assert observation_checks == counts['observation'] == 4*record.sample_count
    assert root_checks == 5*record.sample_count
    assert guard_checks == 17*record.sample_count
    return ({'all_samples_checked': record.sample_count,
             'exact_observation_inequalities_checked': observation_checks,
             'strict_physical_guards_checked': guard_checks,
             'positive_root_equations_checked': root_checks,
             'default_feasibility_query_restrictions': 0,
             'measurement_allowance_exact': str(record.epsilon)}, guard_set)


def chart_contract(problem):
    if problem.metadata['variant'] == 'direct':
        assert problem.metadata['shared_rotor_real_variables'] == 0
        return {'extra_chart_constraints': 0}
    v = problem.variables
    m = problem.metadata['radix']
    atoms = problem.constraints[37:49]
    assert len(atoms) == 12
    # Independent coefficient construction, rather than importing rotor_lift.
    from math import comb
    for j in range(1, 4):
        speed = v['speed_'+str(j)]; w = v['giant_'+str(j)]
        bit = v['positive_chart_'+str(j)]
        ar = [comb(m,k)*(-1)**(k//2) if k % 2 == 0 else 0 for k in range(m+1)]
        ai = [comb(m,k)*(-1)**((k-1)//2) if k % 2 else 0 for k in range(m+1)]
        A = c.polynomial(ar, speed); B = c.polynomial(ai, speed)
        for atom in (w >= -1, w <= 1,
                     z3.Implies(bit, A*w-B == 0),
                     z3.Implies(z3.Not(bit), B*w+A == 0)):
            require_atom(atoms, atom)
    assert len(problem.metadata['variable_groups']['chart_bool']) == 3
    assert problem.metadata['chart_combinations_retained'] == 8
    return {'exact_link_atoms_checked': 12,
            'independent_boolean_chart_coordinates': 3,
            'circle_chart_combinations_retained': 8,
            'degenerate_wedge_or_speed_filter_added': False}


def main():
    raw = json.loads(RECORD_PATH.read_bytes())
    record = c.load_record(RECORD_PATH)
    assert record.sample_count == 200
    rows = []
    optical_graphs = []
    for variant in ('direct', 'lifted'):
        problem = c.build_problem(record, variant)
        contract, optics = record_and_guards(problem, record, raw)
        optical_graphs.append(optics)
        rows.append({'variant': variant, 'prior': prior_contract(problem),
                     'record_and_physical_branch': contract,
                     'charts': chart_contract(problem),
                     'real_variables': problem.metadata['real_variables'],
                     'assertions': problem.metadata['assertions']})
    assert len(optical_graphs[0]) == len(optical_graphs[1])
    assert all(a.eq(b) for a, b in zip(*optical_graphs))
    result = {'status': 'PASS', 'record_sha256': record.input_sha256,
              'rows': rows, 'direct_and_lifted_optical_graphs_identical': True,
              'independent_prior_minpoly_checks': identities.exact_prior_audit(),
              'independent_physical_equation_identities': identities.optical_identities(),
              'scope': 'whole-record compilation contract, not completed inverse elimination',
              'hidden_truth_read': False, 'near_answer_parameter_restrictions': False,
              'all_compatible_solutions_enumerated': False,
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (Path(__file__), Path(c.__file__))}}
    (HERE/'compiler_contract_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status': result['status'], 'variants': rows}, indent=2))


if __name__ == '__main__':
    main()
