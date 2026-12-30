"""Symbolic reduced-graph ports for exact whole-speed rotor exclusions.

No ray, record, state, contractor, or optical inverse is evaluated here.
The supplied box is a whole graph cell. Rows are necessary outer conditions
on that cell; the original graph constraints remain obligations of the caller.
"""
from fractions import Fraction as F

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph
from .model import LO, HI
from .rotor_cell_exclusion import supported_rhs_cut


def _exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Exact int/Fraction cell endpoints required')
    return F(value)


def reduced_graph_rotor_problem(graph, bounds, *, prism_index=2):
    """Return rows/radius/half-tangent interval for every retained sign branch.

    Coordinates U,W are the homogeneous TAN-wedge rotor, not normalized
    sine-normal components. The generic rotor-cell checker accepts either
    consistent scale. This representation avoids new square-root enclosures.
    Missing bounds or unrecognized symbolic identities return unresolved.

    ``bounds`` must enclose every compatible point of the graph cell the
    caller intends to exclude. A current sound contractor result's ``box``
    can be supplied directly. This function does not certify its provenance.
    """
    def unresolved(reason):
        return dict(status='unresolved', reason=reason, branches=(),
                    optical_record_evaluations=0, physical_state_evaluations=0,
                    graph_constraints_replaced=False, full18_recovery_claimed=False)

    try:
        if not isinstance(graph, ReducedTransferGraph):
            return unresolved('Only the bounded reduced-transfer graph encoding is recognized')
        if type(prism_index) is not int or not 0 <= prism_index < 3:
            return unresolved('Prism index must be its physical-order index 0, 1, or 2')
        if graph.dt != F(1, 20) or type(graph.n_samples) is not int or graph.n_samples < 1:
            return unresolved('Unsupported sampled-time contract')
        names = tuple(graph.variable_names)
        expected = ('h1','h2','h3','a1','a2','a3','p1','p2','p3','n1','n2','n3',
                    'd_W','gap','b_x','b_y','source_x','source_y')
        if names[:18] != expected or tuple(graph.physical_names) != expected or len(set(names)) != len(names):
            return unresolved('Missing or reordered full-eighteen physical coordinates')
        for j in range(9, 12):
            native_glass = (F(float(LO[j])), F(float(HI[j])))
            priors = [prior for prior in graph.priors if prior.variable == j]
            if (tuple(graph.rational_bounds[j]) != native_glass or len(priors) != 1 or
                    priors[0].lower.kind != 'rational' or priors[0].upper.kind != 'rational' or
                    priors[0].lower.sign != 1 or priors[0].upper.sign != 1 or
                    (priors[0].lower.value, priors[0].upper.value) != native_glass):
                return unresolved('Reduced graph glass endpoints do not match its native stored-binary contract')
        if bounds is None:
            return unresolved('No surviving whole-cell box supplied')
        pairs = [bounds[j] for j in range(len(names))] if isinstance(bounds, dict) else list(bounds)
        if len(pairs) != len(names) or any(len(pair) != 2 for pair in pairs):
            return unresolved('One whole-cell bound pair is required per graph coordinate')
        box = [tuple(_exact(x) for x in pair) for pair in pairs]
        for j, pair in enumerate(box):
            if pair[0] > pair[1]:
                return unresolved('Unordered cell interval')
            original = tuple(_exact(x) for x in graph.rational_bounds[j])
            if not original[0] <= pair[0] <= pair[1] <= original[1]:
                return unresolved('Cell interval leaves the declared reduced-graph outer bounds')

        index = {name: j for j, name in enumerate(names)}
        by_label = {}
        for constraint in graph.equalities:
            if constraint.label in by_label:
                return unresolved('Duplicate graph equality labels')
            by_label[constraint.label] = constraint
        checked = []

        def variable(name):
            return P.variable(index[name])

        def identity(label, polynomial):
            constraint = by_label[label]
            if constraint.relation != 'eq' or constraint.polynomial.terms != polynomial.terms:
                raise ValueError('Unrecognized rotor identity: '+label)
            checked.append(label)

        i = prism_index
        h, a, p = [variable(name) for name in (f'h{i+1}', f'a{i+1}', f'p{i+1}')]
        h2, p2, a2, c, s = [variable(name) for name in
                            (f'h2_{i}', f'p2_{i}', f'a2_{i}', f'cstep_{i}', f'sstep_{i}')]
        identity(f'h2_{i}:value', h2-h*h)
        identity(f'p2_{i}:value', p2-p*p)
        identity(f'a2_{i}:value', a2-a*a)
        identity(f'cstep_{i}:ratio', c*(1+h2)-(1-h2))
        identity(f'sstep_{i}:ratio', s*(1+h2)-2*h)
        identity(f'step_unit_{i}', c*c+s*s-1)
        U0, W0 = variable(f'U_{i}_0'), variable(f'W_{i}_0')
        identity(f'U_{i}_0:ratio', U0*(1+p2)-a*(1-p2))
        identity(f'W_{i}_0:ratio', W0*(1+p2)-2*a*p)
        rectangles, port_indices = [], []
        for k in range(graph.n_samples):
            U, W = variable(f'U_{i}_{k}'), variable(f'W_{i}_{k}')
            if k:
                Up, Wp = variable(f'U_{i}_{k-1}'), variable(f'W_{i}_{k-1}')
                identity(f'U_{i}_{k}:value', U-c*Up+s*Wp)
                identity(f'W_{i}_{k}:value', W-s*Up-c*Wp)
            identity(f'rotor_norm_{i}_{k}', U*U+W*W-a2)
            indices = (index[f'U_{i}_{k}'], index[f'W_{i}_{k}'])
            port_indices.append(indices)
            rectangles.append(tuple(box[j] for j in indices))

        hi, ai, pi, a2i = [index[name] for name in (f'h{i+1}', f'a{i+1}', f'p{i+1}', f'a2_{i}')]
        plo, phi = box[pi]
        if not -1 < plo <= phi < 1:
            return unresolved('Phase box does not certify the positive-cosine half-angle branch')
        lower_tangent, upper_tangent = 2*plo/(1-plo*plo), 2*phi/(1-phi*phi)
        alo, ahi = box[ai]
        if box[a2i][1] < 0:
            return unresolved('Squared-amplitude bound needs separate inconsistency handling')
        radius2 = min(box[a2i][1], max(alo*alo, ahi*ahi))
        signs = (1,) if alo > 0 else ((-1,) if ahi < 0 else (-1, 1))
        branches = []
        for sign in signs:
            # sign*U0 >= 0 and lower_tangent <= W0/U0 <= upper_tangent.
            # The sign row is explicit, retaining correctness at zero-width
            # phase intervals, including phase zero and zero amplitude.
            rows = [(0, -sign*upper_tangent, F(sign), F(0)),
                    (0, sign*lower_tangent, F(-sign), F(0)),
                    (0, F(-sign), F(0), F(0))]
            labels = ['phase:upper', 'phase:lower', 'amplitude:sign']
            rhs_polynomials = [P.constant(0), P.constant(0), P.constant(0)]
            for k, ((ul, uu), (wl, wu)) in enumerate(rectangles):
                rows.extend(((k, F(1), F(0), uu), (k, F(-1), F(0), -ul),
                             (k, F(0), F(1), wu), (k, F(0), F(-1), -wl)))
                labels.extend([f'U_{i}_{k}:upper', f'U_{i}_{k}:lower',
                               f'W_{i}_{k}:upper', f'W_{i}_{k}:lower'])
                U, W = variable(f'U_{i}_{k}'), variable(f'W_{i}_{k}')
                rhs_polynomials.extend((U, -U, W, -W))
            branches.append(dict(sign=sign, rows=tuple(rows), row_labels=tuple(labels),
                                 rhs_polynomials=tuple(rhs_polynomials),
                                 radius2=radius2, interval=box[hi]))
        return dict(status='ready', branches=tuple(branches), representation='homogeneous_tan_wedge_rotor',
                    prism_index=i, physical_order_preserved=True,
                    port_indices=tuple(port_indices), rectangles=tuple(rectangles),
                    half_tangent_index=hi, wedge_tangent_index=ai, phase_half_tangent_index=pi,
                    squared_amplitude_index=a2i, radius2=radius2, interval=box[hi],
                    phase_tangent_interval=(lower_tangent, upper_tangent),
                    sign_branches=signs, all_sign_branches_must_be_excluded=True,
                    sampled_time_step=graph.dt, sample_indices=tuple(range(graph.n_samples)),
                    speed_map='h_i=tan(pi*dt*N_i); omega_i=2*atan(h_i)',
                    effective_sine_normal_map='(U_i_k,W_i_k)/sqrt(1+a_i^2)',
                    verified_rotor_identities=tuple(checked),
                    retained_physical_indices=tuple(range(18)), graph_variable_count=len(names),
                    graph_constraint_count=len(graph.equalities)+len(graph.inequalities),
                    graph_constraints_replaced=False, graph_prior_bounds_unchanged=True,
                    glass_prior_bounds=tuple(graph.rational_bounds[j] for j in range(9, 12)),
                    glass_prior_semantics='exact stored-binary native bounds from reduced graph',
                    strict_physical_existence_claimed=False, optical_record_evaluations=0,
                    physical_state_evaluations=0, full18_recovery_claimed=False)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return unresolved(str(error))


def make_reduced_rotor_cut(graph, bounds, multipliers, *, prism_index=2, sign=1, sqrt_bits=80):
    """Build a LOCAL necessary linear graph inequality from selected rows.

    Rectangle row RHS polynomials are +/-U or +/-W, so the selected normal
    dot rotor equals that RHS exactly. Phase/sign RHS is zero. A positive
    sector multiplier makes the cut sign-branch-local. Use the guarded
    ``rotor_cut_constraint_for_cell`` when attaching the cut to a network.
    """
    try:
        problem = reduced_graph_rotor_problem(graph, bounds, prism_index=prism_index)
        if problem['status'] != 'ready':
            return problem
        if type(sign) is not int or sign not in problem['sign_branches']:
            return dict(status='unresolved', reason='Requested sign branch is not retained')
        branch = next(b for b in problem['branches'] if b['sign'] == sign)
        proof = supported_rhs_cut(branch['rows'], branch['radius2'], branch['interval'],
                                  multipliers, sqrt_bits=sqrt_bits)
        polynomial = P.constant(-proof['lower'])
        for j, weight in proof['multipliers']:
            polynomial = polynomial + weight*branch['rhs_polynomials'][j]
        required_sign = sign if any(j < 3 and weight > 0 for j, weight in proof['multipliers']) else None
        pairs = [bounds[j] for j in range(len(graph.variable_names))] if isinstance(bounds, dict) else bounds
        return dict(status='ready', constraint=Constraint(f'rotor_{prism_index}:local_supported_cut', polynomial, 'ge'),
                    source_cell=tuple(tuple(_exact(x) for x in pair) for pair in pairs),
                    source_variable_names=tuple(graph.variable_names), source_sample_count=graph.n_samples,
                    source_dt=graph.dt, prism_index=prism_index, selected_sign=sign,
                    required_sign=required_sign, multipliers=proof['multipliers'], sqrt_bits=sqrt_bits,
                    proof=proof, sign_independent=required_sign is None,
                    local_to_source_cell=True, optical_record_evaluations=0,
                    physical_state_evaluations=0, full18_recovery_claimed=False)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as error:
        return dict(status='unresolved', reason=str(error))


def rotor_cut_constraint_for_cell(graph, bounds, cut):
    """Rebuild the proof, bind graph names/identities, and check local scope.

    Return the reconstructed Constraint only when the target cell is contained
    in the source cell and any required amplitude sign is certified. Otherwise
    return None (unresolved). Reported constraint/proof fields are not trusted.
    A returned constraint must be discarded if that target cell is broadened.
    """
    try:
        if (cut['status'] != 'ready' or tuple(graph.variable_names) != tuple(cut['source_variable_names']) or
                graph.n_samples != cut['source_sample_count'] or graph.dt != cut['source_dt']):
            return None
        source = cut['source_cell']
        rebuilt = make_reduced_rotor_cut(graph, source, cut['multipliers'], prism_index=cut['prism_index'],
                                        sign=cut['selected_sign'], sqrt_bits=cut['sqrt_bits'])
        if rebuilt['status'] != 'ready':
            return None
        pairs = [bounds[j] for j in range(len(graph.variable_names))] if isinstance(bounds, dict) else list(bounds)
        if len(pairs) != len(source) or any(len(pair) != 2 for pair in pairs):
            return None
        target = [tuple(_exact(x) for x in pair) for pair in pairs]
        if any(not lo <= a <= b <= hi for (lo,hi), (a,b) in zip(source,target)):
            return None
        required = rebuilt['required_sign']
        alo, ahi = target[3+cut['prism_index']]
        if (required == 1 and alo < 0) or (required == -1 and ahi > 0):
            return None
        return rebuilt['constraint']
    except (AttributeError, KeyError, TypeError, ValueError, IndexError):
        return None
