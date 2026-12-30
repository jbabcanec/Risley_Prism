"""Symbolic graph and synthetic rational rotor-port controls; no optical calls."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Constraint, Prior, BoundValue
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.reduced_rotor_ports import (reduced_graph_rotor_problem,
    make_reduced_rotor_cut, rotor_cut_constraint_for_cell)
from risley_lattice.rotor_cell_exclusion import propose_cell_exclusion, verify_cell_exclusion, rows_at
from risley_lattice.rotor_disk_feasibility import solve_disk


def main():
    controls = []
    def check(name, okay, **details):
        if not okay:
            raise AssertionError(name)
        controls.append(dict(name=name, passed=True, **details))

    graph = build_reduced_transfer_graph(4)
    names = {name: i for i, name in enumerate(graph.variable_names)}
    base = dict(graph.rational_bounds)
    broad = reduced_graph_rotor_problem(graph, base)
    check('Broad whole graph cell supplies terminal ports without fixing upstream hardware',
          broad['status'] == 'ready' and broad['interval'] == (-F(2,3), F(2,3)) and
          broad['radius2'] == F(1,9) and broad['sign_branches'] == (-1,1) and
          broad['retained_physical_indices'] == tuple(range(18)) and
          broad['graph_constraint_count'] == len(graph.equalities)+len(graph.inequalities))
    check('Projected sine normals are explicitly distinguished from tangent rotor coordinates',
          broad['representation'] == 'homogeneous_tan_wedge_rotor' and
          broad['effective_sine_normal_map'] == '(U_i_k,W_i_k)/sqrt(1+a_i^2)')
    check('Exact sampled step and third physical prism coordinates are bound',
          broad['sampled_time_step'] == F(1,20) and broad['prism_index'] == 2 and
          (broad['half_tangent_index'], broad['wedge_tangent_index'], broad['phase_half_tangent_index']) == (2,5,8) and
          broad['port_indices'] == tuple((names[f'U_2_{k}'], names[f'W_2_{k}']) for k in range(4)))
    check('Reduced graph glass priors retain exact native binary endpoints',
          all(pair == (F.from_float(1.3), F.from_float(1.8)) for pair in broad['glass_prior_bounds']) and
          broad['glass_prior_bounds'][0] != (F(13,10), F(9,5)))
    check('Rational phase outer cap produces the exact outer tangent sector',
          broad['phase_tangent_interval'] == (-F(12,35), F(12,35)))
    for prism_index in range(3):
        chosen = reduced_graph_rotor_problem(graph, base, prism_index=prism_index)
        check('Physical-order prism selection '+str(prism_index), chosen['status'] == 'ready' and
              chosen['half_tangent_index'] == prism_index and chosen['wedge_tangent_index'] == 3+prism_index and
              chosen['phase_half_tangent_index'] == 6+prism_index and
              chosen['port_indices'] == tuple((names[f'U_{prism_index}_{k}'], names[f'W_{prism_index}_{k}']) for k in range(4)))

    # Only a symbolic rotor subgraph is assigned. No rays, glass propagation,
    # screen data, native 18-vector, or optical state is constructed/evaluated.
    compatible = []
    for h in (F(-1,10), F(0), F(1,10)):
        for a in (F(-1,5), F(0), F(1,5)):
            for p in (F(-1,10), F(0), F(1,10)):
                cell = dict(base)
                for name, value in [('h3', h), ('a3', a), ('p3', p), ('a2_2', a*a)]:
                    cell[names[name]] = (value, value)
                c, s = (1-h*h)/(1+h*h), 2*h/(1+h*h)
                u, w = a*(1-p*p)/(1+p*p), 2*a*p/(1+p*p)
                z = (u, w)
                rotor = []
                for k in range(4):
                    rotor.append((u, w))
                    cell[names[f'U_2_{k}']] = (u, u)
                    cell[names[f'W_2_{k}']] = (w, w)
                    u, w = c*u-s*w, s*u+c*w
                port = reduced_graph_rotor_problem(graph, cell)
                assert port['status'] == 'ready'
                for branch in port['branches']:
                    # Direct sample-space check is independent of rows_at's
                    # pullback implementation and uses no optical values.
                    assert all(cc*rotor[k][0]+ss*rotor[k][1] <= b for k,cc,ss,b in branch['rows'])
                    instantiated = rows_at(branch['rows'], h)
                    assert all(cc*z[0]+ss*z[1] <= b for cc,ss,b in instantiated)
                    assert z[0]*z[0]+z[1]*z[1] <= branch['radius2']
                    assert solve_disk(instantiated, branch['radius2'])['feasible']
                    assert propose_cell_exclusion(branch['rows'], branch['radius2'], branch['interval'])['status'] == 'unresolved'
                if a == 0:
                    assert port['sign_branches'] == (-1,1) and port['radius2'] == 0
                compatible.append((h,a,p))
    check('Signed, zero-speed, zero-phase and zero-amplitude synthetic rotor ports retained', True,
          exact_rotor_assignments=len(compatible))

    zero = dict(base)
    zero[names['a3']] = zero[names['a2_2']] = (F(0), F(0))
    for k in range(4):
        zero[names[f'U_2_{k}']] = zero[names[f'W_2_{k}']] = (F(0), F(0))
    zero_port = reduced_graph_rotor_problem(graph, zero)
    check('Zero wedge retains its entire uncertain speed and phase fiber',
          zero_port['interval'] == broad['interval'] and zero_port['phase_tangent_interval'] == broad['phase_tangent_interval'] and
          zero_port['sign_branches'] == (-1,1) and
          all(propose_cell_exclusion(b['rows'], b['radius2'], b['interval'])['status'] == 'unresolved'
              for b in zero_port['branches']))

    inconsistent = dict(base)
    inconsistent[names['h3']] = (-F(1,1000), F(1,1000))
    for k, (u,w) in enumerate(((F(1,5), F(0)), (F(0), F(1,5)))):
        inconsistent[names[f'U_2_{k}']] = (u,u)
        inconsistent[names[f'W_2_{k}']] = (w,w)
    excluded_port = reduced_graph_rotor_problem(graph, inconsistent)
    witnesses = []
    for branch in excluded_port['branches']:
        answer = propose_cell_exclusion(branch['rows'], branch['radius2'], branch['interval'])
        assert answer['status'] == 'excluded'
        assert verify_cell_exclusion(branch['rows'], branch['radius2'], branch['interval'], answer['certificate'])
        witnesses.append(dict(sign=branch['sign'], rows=branch['rows'], radius2=branch['radius2'],
                              interval=branch['interval'], certificate=answer['certificate']))
    check('Synthetic port inconsistency excludes the entire speed cell for both signs', True,
          speed_interval=excluded_port['interval'], retained_signs=excluded_port['sign_branches'])

    missing = dict(base); del missing[names['W_2_3']]
    check('Missing whole-cell bounds remain unresolved', reduced_graph_rotor_problem(graph, missing)['status'] == 'unresolved')
    floated = dict(base); floated[names['h3']] = (-0.1, 0.1)
    check('Unjustified floating endpoint conversion is refused', reduced_graph_rotor_problem(graph, floated)['status'] == 'unresolved')
    outside = dict(base); outside[names['p3']] = (-F(1), F(1))
    check('Uncertified phase chart is unresolved', reduced_graph_rotor_problem(graph, outside)['status'] == 'unresolved')
    bad = deepcopy(graph); bad.dt = F(1,19)
    check('Changed sampled-time contract is refused', reduced_graph_rotor_problem(bad, base)['status'] == 'unresolved')
    bad = deepcopy(graph)
    for j, constraint in enumerate(bad.equalities):
        if constraint.label == 'U_2_1:value':
            bad.equalities[j] = Constraint(constraint.label, constraint.polynomial+1, 'eq')
            break
    check('Altered recurrence is refused even when all variable names match', reduced_graph_rotor_problem(bad, base)['status'] == 'unresolved')
    bad = deepcopy(graph); bad.variable_names[2], bad.variable_names[0] = bad.variable_names[0], bad.variable_names[2]
    check('Physical prism order cannot be silently permuted', reduced_graph_rotor_problem(bad, base)['status'] == 'unresolved')
    bad = deepcopy(graph); bad.rational_bounds[9] = (F(13,10), F(9,5))
    decimal_cell = dict(base); decimal_cell[9] = bad.rational_bounds[9]
    check('Exact-decimal glass substitution cannot inherit native-binary metadata',
          reduced_graph_rotor_problem(bad, decimal_cell)['status'] == 'unresolved')
    bad = deepcopy(graph)
    for j, prior in enumerate(bad.priors):
        if prior.variable == 9:
            bad.priors[j] = Prior(9, BoundValue('rational', F(13,10)), BoundValue('rational', F(9,5)))
            break
    check('Mismatched declared glass prior is refused', reduced_graph_rotor_problem(bad, base)['status'] == 'unresolved')
    check('Absent surviving cell does not become an exclusion', reduced_graph_rotor_problem(graph, None)['status'] == 'unresolved')

    full = build_reduced_transfer_graph(200)
    full_port = reduced_graph_rotor_problem(full, full.rational_bounds)
    check('All 200 sample ports and all eighteen physical coordinates are retained',
          full_port['status'] == 'ready' and len(full_port['rectangles']) == 200 and
          full_port['retained_physical_indices'] == tuple(range(18)) and
          all(len(branch['rows']) == 803 for branch in full_port['branches']),
          variables=full_port['graph_variable_count'], graph_constraints=full_port['graph_constraint_count'],
          rotor_identities_checked=len(full_port['verified_rotor_identities']), rows_per_sign=803)
    check('Source graph and declared outer bounds are unchanged', graph.rational_bounds == base and
          len(graph.variable_names) == len(names) and graph.dt == F(1,20))

    # Feedback uses only symbolic graph ports. No contractor is run on the
    # actual optical graph. The exact returned inequality is inspected here.
    cut_cell = dict(base)
    cut_cell[names['h3']] = (-F(1,1000), F(1,1000))
    cut_cell[names['a3']] = (-F(1,10), F(1,10))
    cut_cell[names['a2_2']] = (F(0), F(1,100))
    cut_cell[names['p3']] = (-F(1,10), F(1,10))
    cut = make_reduced_rotor_cut(graph, cut_cell, ((3,F(1)), (8,F(1))), sign=1)
    gamma = -cut['proof']['lower']
    expected_terms = {(names['U_2_0'],): F(1), (names['U_2_1'],): F(-1), (): gamma}
    check('Rectangle RHS ports yield an exact sign-independent linear feedback cut',
          cut['status'] == 'ready' and cut['sign_independent'] and cut['required_sign'] is None and
          cut['constraint'].relation == 'ge' and cut['constraint'].polynomial.terms == expected_terms and 0 < gamma < F(1,1000))
    attached = rotor_cut_constraint_for_cell(graph, cut_cell, cut)
    check('Local cut can be attached after its scope is checked', attached is not None and attached.polynomial.terms == expected_terms)
    for name, widened in [('h3', (-F(1,500),F(1,500))), ('a3', (-F(1,5),F(1,5))),
                          ('p3', (-F(1,6),F(1,6))), ('a2_2', (F(0),F(1,9)))]:
        target = dict(cut_cell); target[names[name]] = widened
        check('Local cut refused after scope widening '+name, rotor_cut_constraint_for_cell(graph, target, cut) is None)
    sector_cut = make_reduced_rotor_cut(graph, cut_cell, ((0,F(1)),), sign=1)
    positive = dict(cut_cell); positive[names['a3']] = (F(0),F(1,10))
    check('A sector-supported cut retains its amplitude-sign obligation',
          sector_cut['required_sign'] == 1 and rotor_cut_constraint_for_cell(graph, cut_cell, sector_cut) is None and
          rotor_cut_constraint_for_cell(graph, positive, sector_cut) is not None)
    corrupted = dict(cut); corrupted['constraint'] = Constraint('corrupt', graph.equalities[0].polynomial, 'eq')
    corrupted['proof'] = dict(lower=F(1000))
    rebuilt = rotor_cut_constraint_for_cell(graph, cut_cell, corrupted)
    check('Cut attachment reconstructs rather than trusting claimed polynomial or proof',
          rebuilt is not None and rebuilt.polynomial.terms == expected_terms and rebuilt.relation == 'ge')
    bad = deepcopy(graph); bad.variable_names[0],bad.variable_names[1] = bad.variable_names[1],bad.variable_names[0]
    check('Cut cannot be reused after graph coordinate reordering', rotor_cut_constraint_for_cell(bad, cut_cell, cut) is None)

    sources = [ROOT/'risley_lattice/reduced_rotor_ports.py', ROOT/'risley_lattice/reduced_transfer_graph.py',
               ROOT/'risley_lattice/rotor_cell_exclusion.py', ROOT/'risley_lattice/rotor_disk_feasibility.py',
               ROOT/'risley_lattice/model.py', Path(__file__)]
    note = ROOT/'paper/REDUCED_ROTOR_PORTS_2026_09_27.md'
    if note.exists():
        sources.append(note)
    report = dict(status='PASS', controls=controls, exclusion_witnesses=witnesses,
                  feedback_cut=dict(terms=cut['constraint'].polynomial.export(), gamma=gamma,
                                    sign_independent=cut['sign_independent'], local_to_source_cell=True),
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  optical_record_evaluations=0, physical_state_evaluations=0,
                  optical_graph_contractor_visits=0, full18_recovery_claimed=False)
    output = ROOT/'experiments/results/universal_attack_2026_09_27/reduced_rotor_ports_control.json'
    output.write_text(json.dumps(report, indent=2, default=str)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', controls=len(controls), synthetic_rotor_assignments=len(compatible),
                         graph200_rows_per_sign=803, report=str(output))))


if __name__ == '__main__':
    main()
