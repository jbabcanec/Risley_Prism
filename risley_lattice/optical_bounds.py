"""Exact prior-derived optical bounds for the three-prism projective graph.

These Fraction recurrences hold for every exact closed-graph solution within
the stated rational prior domain, including every original admissible system.
They make implicit prior-derived bounds explicit to strengthen numerical
relaxations. Positive intermediate scales follow by induction through the
strictly positive derived intersection denominators, even when exit chi=0.
No positive lower bound on the tilted-exit Snell square root is asserted.
This module evaluates no optical model and runs no numerical optimizer.
"""
from fractions import Fraction as F
import re


def derive_optical_bounds():
    """Return exact scalar bounds, independent of observations/sample count.

    Requires |tan(wedge)| <= 1/3, |tan(beam)| <= 1/2, source magnitude <=5,
    13/10 <= n <=181/100, 2<=gap<=15 and 50<=d_W<=200. These are rational
    outer bounds on the original stored binary64 prior, not new restrictions.
    """
    delta = F(8, 9)
    entry = F(8)
    prisms = []
    for i, (gap_max, exit_height_max, flat_height_min, flat_height_max) in enumerate(
            zip((15, 15, 200), (9, 27, 45), (11, 16, 69), (24, 42, 245))):
        next_delta = F(50, 181)*delta*delta
        exit_position = (12*entry+45)/7
        next_entry = exit_position+(gap_max+exit_position/3)/next_delta
        exit_height = F(exit_height_max)+exit_position/3
        prisms.append(dict(prism=i, air_input_Z_lower=delta,
                           glass_Z_lower=F(8, 13), glass_X_abs_upper=F(10, 13),
                           entry_chi_lower=F(8, 13), exit_chi_lower=F(0),
                           air_output_Z_lower=next_delta,
                           air_output_X_abs_upper=1-next_delta*next_delta/2,
                           entry_position_abs_upper=entry,
                           exit_position_abs_upper=exit_position,
                           exit_height_abs_upper=exit_height,
                           next_flat_position_abs_upper=next_entry,
                           next_flat_height_lower=F(flat_height_min),
                           next_flat_height_upper=F(flat_height_max),
                           maximum_flat_step=F(gap_max)))
        entry, delta = next_entry, next_delta
    return dict(scope='All exact three-prism closed-graph solutions in the stated rational prior domain',
                length_scale=F(256), beam_Z_lower=F(8, 9),
                first_entry_position_abs_upper=F(8), first_entry_height=F(6),
                glass_slope_abs_upper=F(5, 4),
                tilted_graph_denominator_lower=F(14, 39),
                tilted_unit_normal_denominator_lower=F(224, 663),
                tilted_slope_denominator_lower=F(7, 12),
                glass_prior_outer=(F(13, 10), F(181, 100)),
                exit_chi_positive_margin_proved=False, prisms=prisms)


def projective_scale_lower(position_abs_upper, height_abs_upper, length_scale=F(256)):
    """1/v <= 1/sqrt(v), v=1+(P/L)^2+(H/L)^2 >=1; no sqrt rounding."""
    p, h, length = F(position_abs_upper), F(height_abs_upper), F(length_scale)
    if p < 0 or h < 0 or length <= 0:
        raise ValueError('Nonnegative position/height caps and positive scale required')
    return 1/(1+(p/length)**2+(h/length)**2)


def tighten_optical_bounds(graph, variable_bounds=None):
    """Intersect original graph, optional data bounds, and proved optical bounds.

    Returns a fresh index-keyed Fraction bounds dict; mutates neither input.
    Optional bounds must cover every graph coordinate. The original physical
    variables stay unknown. Inconsistent intersections raise ValueError; this
    interface does not automatically label such an error a verified exclusion.
    """
    if getattr(graph, 'length_scale', None) != F(256):
        raise ValueError('This proof uses the projective graph length scale 256')
    names = graph.variable_names
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError('Graph variable names must be unique')
    base = graph.rational_bounds
    if set(base) != set(range(len(names))):
        raise ValueError('Original graph bounds must cover all coordinates')
    bounds = {i: (F(lo), F(hi)) for i, (lo, hi) in base.items()}

    def narrow(i, lo, hi):
        lo, hi = max(bounds[i][0], F(lo)), min(bounds[i][1], F(hi))
        if lo > hi:
            raise ValueError('Empty optical-bound intersection for '+names[i])
        bounds[i] = lo, hi

    if variable_bounds is not None:
        if hasattr(variable_bounds, 'items'):
            supplied = {index[k] if isinstance(k, str) else k: value
                        for k, value in variable_bounds.items()}
        else:
            supplied = dict(enumerate(variable_bounds))
        if set(supplied) != set(base):
            raise ValueError('Supplied bounds must cover every coordinate')
        for i, (lo, hi) in supplied.items():
            narrow(i, lo, hi)

    requirements = {**{f'a{i}': (-F(1, 3), F(1, 3)) for i in (1, 2, 3)},
                    **{f'n{i}': (F(13, 10), F(181, 100)) for i in (1, 2, 3)},
                    'b_x': (-F(1, 2), F(1, 2)), 'b_y': (-F(1, 2), F(1, 2)),
                    'source_x': (-F(5), F(5)), 'source_y': (-F(5), F(5)),
                    'gap': (F(2), F(15)), 'd_W': (F(50), F(200))}
    for name, (lo, hi) in requirements.items():
        if name not in index or base[index[name]][0] < lo or base[index[name]][1] > hi:
            raise ValueError('Graph prior exceeds proved optical domain at '+name)

    proof = derive_optical_bounds()
    length = proof['length_scale']

    def point(prefix, pcap, hcap, flat_height=None):
        smin = projective_scale_lower(pcap, hcap, length)
        narrow(index[prefix+'_s'], smin, 1)
        narrow(index[prefix+'_p'], -pcap/length, pcap/length)
        if flat_height is None:
            narrow(index[prefix+'_h'], -hcap/length, hcap/length)
        else:
            low, high = flat_height
            narrow(index[prefix+'_h'], low*smin/length, high/length)

    for axis in (0, 1):
        narrow(index[f'beam_Z_{axis}'], proof['beam_Z_lower'], 1)
        # Entry names use entry_p_axis rather than the ray suffix convention.
        smin = projective_scale_lower(F(8), F(6), length)
        narrow(index[f'entry_s_{axis}'], smin, 1)
        narrow(index[f'entry_p_{axis}'], -F(8)/length, F(8)/length)
        narrow(index[f'entry_h_{axis}'], F(6)*smin/length, F(6)/length)
    pattern = re.compile(r'ray_([01])_(\d+)_([0-5])_Z\Z')
    for name in names:
        match = pattern.fullmatch(name)
        if match is None:
            continue
        axis, sample, interface = map(int, match.groups())
        prefix = f'ray_{axis}_{sample}_{interface}'
        row = proof['prisms'][interface//2]
        if interface % 2 == 0:
            narrow(index[prefix+'_Z'], row['glass_Z_lower'], 1)
            narrow(index[prefix+'_X'], -row['glass_X_abs_upper'], row['glass_X_abs_upper'])
            narrow(index[prefix+'_chi'], row['entry_chi_lower'], 1)
            point(prefix, row['exit_position_abs_upper'], row['exit_height_abs_upper'])
        else:
            narrow(index[prefix+'_Z'], row['air_output_Z_lower'], 1)
            narrow(index[prefix+'_X'], -row['air_output_X_abs_upper'], row['air_output_X_abs_upper'])
            point(prefix, row['next_flat_position_abs_upper'], row['next_flat_height_upper'],
                  (row['next_flat_height_lower'], row['next_flat_height_upper']))
    return bounds
