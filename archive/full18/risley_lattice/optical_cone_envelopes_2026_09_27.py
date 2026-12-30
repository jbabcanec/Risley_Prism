"""Exact source-checked linear envelopes of optical quadratic root blocks.

These are necessary inequalities for the supplied polynomial graph, not
physical existence certificates. No observations or optical states are used.
Lorentz support cuts are global; glass-root corner cuts are local to the
declared (index,incoming-direction) rectangle and must not escape it.
"""
from fractions import Fraction as F
from itertools import combinations
from math import isqrt

from .algebraic_graph import Polynomial as P, Constraint


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Exact integer/Fraction required')
    return F(value)


def _linear(graph, spec):
    """An index denotes a variable; ('constant',q) denotes an exact constant."""
    if type(spec) is int and 0 <= spec < len(graph.variable_names):
        return P.variable(spec)
    if isinstance(spec, tuple) and len(spec) == 2 and spec[0] == 'constant':
        return P.constant(_q(spec[1]))
    raise ValueError('Invalid affine coordinate descriptor')


def _nonnegative(graph, spec):
    if type(spec) is int:
        return _q(graph.rational_bounds[spec][0]) >= 0
    return _q(spec[1]) >= 0


def _source_identity(graph, label, expected):
    matches = [c for c in graph.equalities if c.label == label]
    return (len(matches) == 1 and matches[0].relation == 'eq'
            and matches[0].polynomial.terms == expected.terms)


def optical_ports(graph):
    """Discover canonical root identities; each cut subsequently checks coefficients."""
    index = {name: i for i, name in enumerate(graph.variable_names)}
    if len(index) != len(graph.variable_names):
        raise ValueError('Distinct graph variable names required')
    ports = []
    for axis in range(2):
        beam, norm = index[f'b_{"x" if axis == 0 else "y"}'], index[f'beam_norm_{axis}']
        ports.append(dict(kind='beam', label=f'beam_norm_{axis}:root',
                          w=norm, x=('constant', F(1)), y=beam))
        for k in range(graph.n_samples):
            incoming = index[f'beam_X_{axis}']
            for i in range(3):
                prefix = f'prism_{axis}_{k}_{i}'
                n, B = index[f'n{i+1}'], index[prefix+'_B']
                u, t, Q = (index[prefix+suffix] for suffix in ('_u', '_t', '_Q'))
                secondary = index[f'{"W" if axis == 0 else "U"}_{i}_{k}']
                # B²+x²−n²=0 is the stored glass root equation, with a
                # negative Lorentz residual. Preserve that explicit sign.
                ports.append(dict(kind='glass', label=prefix+'_B:root',
                                  w=n, x=incoming, y=B, identity_sign=-1))
                ports.append(dict(kind='air', label=prefix+':unit',
                                  w=('constant', F(1)), x=u, y=t, identity_sign=-1))
                ports.append(dict(kind='face', label=prefix+'_Q:root',
                                  w=Q, x=('constant', F(1)), y=secondary))
                incoming = u
    return tuple(ports)


def checked_port(graph, port):
    """Check actual polynomial coefficients and the positive cone branch."""
    try:
        w, x, y = (_linear(graph, port[key]) for key in ('w', 'x', 'y'))
        sign = _q(port.get('identity_sign', 1))
        if sign not in (-1, 1) or not _nonnegative(graph, port['w']):
            return None
        identity = w*w-x*x-y*y
        if not _source_identity(graph, port['label'], sign*identity):
            return None
        return w, x, y, identity
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return None


def support_cut(graph, port, direction):
    """Return w-c*x-s*y>=0 from w²=x²+y²,w>=0,c²+s²<=1."""
    checked = checked_port(graph, port)
    if checked is None:
        return None
    if len(direction) != 2:
        raise ValueError('Two exact direction coefficients required')
    c, s = map(_q, direction)
    if c*c+s*s > 1:
        return None
    w, x, y, identity = checked
    dot = c*x+s*y
    # Lagrange's identity certifies the Cauchy inequality without any
    # floating optimizer, sampled direction, or trusted reported margin.
    remainder = (1-c*c-s*s)*w*w+(c*y-s*x)*(c*y-s*x)
    if (w*w-dot*dot-(c*c+s*s)*identity-remainder).terms:
        raise ArithmeticError('Lorentz support identity failed')
    return Constraint(port['label']+f':rational_support:{c}:{s}', w-dot, 'ge')


def _sqrt_lower(value, bits):
    scale = 1 << bits
    return F(isqrt(value.numerator*scale*scale//value.denominator), scale)


def _plane(vertices):
    """Plane z=a*n+b*x+c through three noncollinear rectangle corners."""
    (n0, x0, z0), (n1, x1, z1), (n2, x2, z2) = vertices
    det = (n1-n0)*(x2-x0)-(n2-n0)*(x1-x0)
    if det == 0:
        return None
    a = ((z1-z0)*(x2-x0)-(z2-z0)*(x1-x0))/det
    b = ((n1-n0)*(z2-z0)-(n2-n0)*(z1-z0))/det
    return a, b, z0-a*n0-b*x0


def glass_corner_cuts(graph, port, bounds, *, sqrt_bits=80):
    """Affine lower hull of sqrt(n²-x²), valid on this entire source rectangle.

    Concavity, not optical-state sampling, makes corner inequalities global
    over that rectangle. All singleton cases retain their original variables.
    """
    if type(sqrt_bits) is not int or not 32 <= sqrt_bits <= 4096:
        raise ValueError('Square-root precision must be32..4096')
    checked = checked_port(graph, port)
    if checked is None or port.get('kind') != 'glass':
        return None
    if any(type(port[key]) is not int for key in ('w', 'x', 'y')):
        return None
    nidx, xidx, bidx = (port[key] for key in ('w', 'x', 'y'))
    if _q(graph.rational_bounds[bidx][0]) < 0:
        return None  # positive root required, not merely the squared equation
    nlo, nhi = map(_q, bounds[nidx])
    xlo, xhi = map(_q, bounds[xidx])
    for idx, lo, hi in ((nidx, nlo, nhi), (xidx, xlo, xhi)):
        original_lo, original_hi = map(_q, graph.rational_bounds[idx])
        if not original_lo <= lo <= hi <= original_hi:
            return None
    if nlo <= max(abs(xlo), abs(xhi)):
        return None
    corners = tuple((n, x, _sqrt_lower(n*n-x*x, sqrt_bits))
                    for n in sorted({nlo,nhi}) for x in sorted({xlo,xhi}))
    if len(corners) == 1:
        planes = [(F(0), F(0), corners[0][2])]
    elif len(corners) == 2:
        (n0,x0,z0),(n1,x1,z1) = corners
        a = (z1-z0)/(n1-n0) if n1 != n0 else F(0)
        b = (z1-z0)/(x1-x0) if x1 != x0 else F(0)
        planes = [(a,b,z0-a*n0-b*x0)]
    else:
        planes = []
        for triple in combinations(corners, 3):
            plane = _plane(triple)
            if plane is not None:
                a,b,c = plane
                if all(a*n+b*x+c <= z for n,x,z in corners) and plane not in planes:
                    planes.append(plane)
    w, x, B, _ = checked
    cuts = tuple(Constraint(port['label']+f':corner_lower:{i}', B-a*w-b*x-c, 'ge')
                 for i,(a,b,c) in enumerate(planes))
    return dict(constraints=cuts, planes=tuple(planes), corners=corners,
                source_rectangle=((nlo,nhi),(xlo,xhi)),
                source_coordinate_indices=(nidx,xidx), port=dict(port), sqrt_bits=sqrt_bits,
                optical_record_evaluations=0, physical_state_evaluations=0)


def corner_cuts_for_cell(graph, target_bounds, certificate):
    """Rebuild source equations/constants, and reject transfer to a larger cell."""
    try:
        port = certificate['port']
        indices = (port['w'], port['x'])
        source = certificate['source_rectangle']
        if len(source) != 2:
            return None
        bounds = dict(graph.rational_bounds)
        for idx, pair in zip(indices, source):
            lo, hi = map(_q, pair)
            a,b = map(_q, target_bounds[idx])
            if not lo <= a <= b <= hi:
                return None
            bounds[idx] = (lo,hi)
        rebuilt = glass_corner_cuts(graph, port, bounds, sqrt_bits=certificate['sqrt_bits'])
        return None if rebuilt is None else rebuilt['constraints']
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return None


def build_envelopes(graph, bounds=None, *, directions=None, sqrt_bits=80,
                    include_corner_lower=True, port_limit=None):
    """Build checked cuts; a cut budget omits work rather than dropping states."""
    if port_limit is not None and (type(port_limit) is not int or port_limit < 0):
        raise ValueError('Nonnegative port budget required')
    bounds = graph.rational_bounds if bounds is None else bounds
    ports = optical_ports(graph)
    selected = ports if port_limit is None else ports[:port_limit]
    constraints, local_certificates, rejected = [], [], []
    for port in selected:
        if checked_port(graph, port) is None:
            rejected.append(port['label']); continue
        selected_directions = directions
        if selected_directions is None:
            if port['kind'] in ('face','beam'):
                selected_directions = ((1,0),(F(12,13),F(5,13)),(F(12,13),-F(5,13)),
                                       (F(4,5),F(3,5)),(F(4,5),-F(3,5)))
            else:
                selected_directions = ((0,1),(F(5,13),F(12,13)),(-F(5,13),F(12,13)),
                    (F(3,5),F(4,5)),(-F(3,5),F(4,5)),(F(4,5),F(3,5)),(-F(4,5),F(3,5)),
                    (F(12,13),F(5,13)),(-F(12,13),F(5,13)))
        for direction in selected_directions:
            cut = support_cut(graph, port, direction)
            if cut is not None:
                constraints.append(cut)
        if include_corner_lower and port['kind'] == 'glass':
            result = glass_corner_cuts(graph, port, bounds, sqrt_bits=sqrt_bits)
            if result is not None:
                local_certificates.append(result)
                constraints.extend(result['constraints'])
    return dict(constraints=tuple(constraints), local_certificates=tuple(local_certificates),
                recognized_ports=len(ports), selected_ports=len(selected),
                rejected_ports=tuple(rejected), complete_port_sweep=len(selected)==len(ports),
                physical_existence_claimed=False, optical_record_evaluations=0,
                physical_state_evaluations=0)
