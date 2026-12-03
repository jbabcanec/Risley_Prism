"""Global four-coordinate geometry fitting at fixed rational optical settings.

propose_geometry uses floating arithmetic and requires independent replay.
inner_geometry solves an outward-rounded sufficient linear system at the
requested precision. exact_geometry uses exact real-algebraic coefficients
and includes closed-band contact. A miss is never a whole-prior NO.

The caller supplies the optical hardware prior. These routines retain the
supplied native phase chart, including phases outside the historical cap.
"""

from fractions import Fraction as Q
from math import lcm
from pathlib import Path
import sys

FULL18 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FULL18 / "practical_2026_11_18"), str(FULL18 / "total_decision_2026_11_18")]
import decision_backend as algebra
from optical_graph import NATIVE, exact
from timed_trace import DyadicContext, timed_rotors

GEOMETRY = ("bx", "by", "g", "d")
OPTICS = tuple(k for k in NATIVE if k not in GEOMETRY)
DEFAULT_BOUNDS = dict(zip(GEOMETRY, ((-5, 5), (-5, 5), (2, 15), (50, 200))))


def _input(times, pairs, epsilon, optics, bounds):
    if set(optics) not in (set(OPTICS), set(NATIVE)):
        raise ValueError("expected the fourteen native optics or a full scanner chart")
    optic = {name: exact(optics[name]) for name in OPTICS}
    bounds = DEFAULT_BOUNDS if bounds is None else bounds
    if set(bounds) != set(GEOMETRY):
        raise ValueError("geometry bounds must name bx, by, g and d")
    box = tuple(tuple(map(exact, bounds[k])) for k in GEOMETRY)
    if any(len(limits) != 2 or limits[0] > limits[1] for limits in box):
        raise ValueError("invalid geometry interval")
    eps = exact(epsilon)
    if eps < 0:
        raise ValueError("negative measurement tolerance")
    bands = {}
    for t, data in zip(times, pairs, strict=True):
        t = exact(t)
        x, y = map(exact, data)
        lx, hx, ly, hy = x-eps, x+eps, y-eps, y+eps
        if t in bands:
            a, b, c, d = bands[t]
            lx, hx, ly, hy = max(a,lx), min(b,hx), max(c,ly), min(d,hy)
        bands[t] = lx, hx, ly, hy
    return optic, box, bands


class _InvalidDirections(Exception):
    pass


def _plus(x, y):
    return tuple(a+b for a, b in zip(x, y))


def _scaled(x, s):
    return tuple(a*s for a in x)


def _constant(c):
    return (c, 0, 0, 0, 0)


def _ray_forms(optic, orient, sqrt, positive):
    """Coefficients (constant,bx,by,g,d); works on one ray or whole time arrays."""
    tx, ty = optic["tx"], optic["ty"]
    den = sqrt(1 + tx*tx + ty*ty)
    qx, qy = tx/den, ty/den
    x, y = (6*tx, 1, 0, 0, 0), (6*ty, 0, 1, 0, 0)
    one = tx*0 + 1
    flights, faces = [], []
    for j, (cosine, sine) in enumerate(orient, 1):
        faces.append((x, y))
        r, n = optic[f"r{j}"], optic[f"n{j}"]
        ux, uy = r*cosine, r*sine
        h2 = n*n-qx*qx-qy*qy
        if not positive(h2):
            raise _InvalidDirections
        h = sqrt(h2)
        incoming = h-ux*qx-uy*qy
        contrast = n*n-1
        discriminant = incoming*incoming-(1+r*r)*contrast
        if not positive(incoming) or not positive(discriminant):
            raise _InvalidDirections
        kick = contrast/(incoming+sqrt(discriminant))
        axial = h-kick
        if not positive(axial):
            raise _InvalidDirections
        tilt = _plus(_scaled(x, ux), _scaled(y, uy))
        glass_height = _plus(_constant(3), tilt)
        flights.append(glass_height)
        glass = _scaled(glass_height, one/incoming)
        x, y = _plus(x, _scaled(glass, qx)), _plus(y, _scaled(glass, qy))
        tilt = _plus(_scaled(x, ux), _scaled(y, uy))
        # Coordinates on the tilted exit face, measured from its axial vertex.
        # The height component is u dot hit, not the full axial coordinate.
        faces.append((x, y, tilt))
        gap = (0, 0, 0, int(j < 3), int(j == 3))
        air_height = tuple(a-b for a,b in zip(gap, tilt))
        flights.append(air_height)
        air = _scaled(air_height, one/axial)
        qx, qy = qx+kick*ux, qy+kick*uy
        x, y = _plus(x, _scaled(air, qx)), _plus(y, _scaled(air, qy))
    return x, y, flights, faces


def _inequalities(x, y, flights, bands):
    """Yield (strict, affine form); the feasible side has nonnegative sign."""
    lx, hx, ly, hy = bands
    for f in flights:
        yield True, f
    for f, lo, hi in ((x, lx, hx), (y, ly, hy)):
        yield False, (f[0]-lo, *f[1:])
        yield False, (hi-f[0], *(a*(-1) for a in f[1:]))


def _pack(optic, geometry):
    return {k: str(v) for k,v in optic.items()} | {
        k: algebra._serialize(value) for k,value in zip(GEOMETRY, geometry, strict=True)}


def _radius(value):
    if value is None:
        return None
    value = exact(value)
    if value <= 0:
        raise ValueError("aperture radius must be positive")
    return value


def propose_geometry(times, pairs, epsilon, optics, *, geometry_bounds=None, aperture_radius=None):
    """Return one numerical LP proposal on all bands and flights, or None.

    Geometry bounds are inclusive. Supply a dict keyed by GEOMETRY to
    restrict them. The returned rational chart requires full optical replay.
    """
    import numpy as np
    from scipy.optimize import linprog

    optic, box, bands = _input(times, pairs, epsilon, optics, geometry_bounds)
    radius = _radius(aperture_radius)
    if not bands:
        return _pack(optic, [(lo+hi)/2 for lo,hi in box])
    if any(lx>hx or ly>hy for lx,hx,ly,hy in bands.values()):
        return None
    try:
        t = np.asarray(tuple(bands), dtype=float)
        b = np.asarray(list(bands.values()), dtype=float).T
        numeric = {k: float(v) for k,v in optic.items()}
        positive = lambda v: bool(np.all(np.isfinite(v) & (v>0)))
        with np.errstate(all="ignore"):
            orient = []
            for j in (1,2,3):
                angle = 2*np.arctan(numeric[f"p{j}"]) + 40*t*np.arctan(numeric[f"v{j}"])
                orient.append((np.cos(angle), np.sin(angle)))
            x, y, flights, faces = _ray_forms(numeric, orient, np.sqrt, positive)
            rows = np.concatenate([np.column_stack([np.broadcast_to(a, t.shape) for a in f])
                                   for _, f in _inequalities(x,y,flights,b)])
        if not np.isfinite(rows).all():
            return None
        # Maximize the common slack over geometry. All coefficient rows
        # participate, including zero-width bands; the LP is a proposal only.
        matrix = np.column_stack((-rows[:,1:], np.ones(len(rows))))
        rhs = rows[:,0]
        surfaces = ([] if radius is None else
                    [np.stack([np.column_stack([np.broadcast_to(a, t.shape) for a in f])
                               for f in coords],axis=1) for coords in faces])
        for _ in range(12):
            result = linprog([0,0,0,0,-1], A_ub=matrix, b_ub=rhs,
                             bounds=[*box,(0,1)], method="highs")
            if not result.success:
                return None
            cuts = []
            for face in surfaces:
                hits = face @ np.r_[1, result.x[:4]]
                norms = np.linalg.norm(hits,axis=1)
                i = int(np.argmax(norms))
                if norms[i] > float(radius):
                    plane = (hits[i]/norms[i]) @ face[i]
                    cuts.append(np.r_[float(radius)-plane[0], -plane[1:]])
            if not cuts:
                coordinates = (min(hi, max(lo, Q(str(v)))) for v,(lo,hi) in zip(result.x,box))
                return _pack(optic, coordinates)
            coeff = np.array(cuts)
            matrix = np.vstack([matrix, np.column_stack([-coeff[:,1:],np.zeros(len(coeff))])])
            rhs = np.r_[rhs,coeff[:,0]]
        return None
    except (_InvalidDirections, OverflowError, FloatingPointError):
        return None


def _exact_orient(optic, t):
    # Use the sample's reduced denominator. Gate roots stay local to this
    # row, with the same native chart and phase origin as the joint graph.
    denominator = lcm(t.denominator, 20)
    tick_index = int(t*denominator)
    for j in (1,2,3):
        if not optic[f"r{j}"]:
            yield Q(1), Q(0)
            continue
        def cayley(v):
            return (1-v*v)/(1+v*v), 2*v/(1+v*v)
        v = optic[f"v{j}"]
        rotor = cayley(optic[f"p{j}"])
        if tick_index and v:
            power = algebra._tick(v, cayley(v), denominator//20)
            if tick_index < 0:
                power = (power[0], -1*power[1])
            count = abs(tick_index)
            while count:
                if count & 1:
                    rotor = algebra._product(rotor, power)
                count >>= 1
                if count:
                    power = algebra._product(power,power)
        yield rotor


def _center_error(form, box):
    mid = []
    radii = []
    for value in form:
        if isinstance(value, (int,Q)):
            mid.append(Q(value))
            radii.append(Q(0))
        else:
            lo, hi = value.lower, value.upper
            mid.append((lo+hi)/2)
            radii.append((hi-lo)/2)
    penalty = radii[0] + sum(r*max(abs(a),abs(b)) for r,(a,b) in zip(radii[1:],box))
    return tuple(mid), penalty


def _screen_rows(x, y, observed, box, direction, *, skip_equal=False, reserve=0):
    """Enclose the optical coefficients before adding exact data endpoints."""
    for form,(lo,hi) in zip((x,y),(observed[:2],observed[2:])):
        if lo == hi and skip_equal:
            continue
        mid,error = _center_error(form,box)
        padding = direction*error-reserve
        yield False, (mid[0]-lo+padding, *mid[1:])
        yield False, (hi-mid[0]+padding, *(-a for a in mid[1:]))


def _exact_number(z3, a):
    if isinstance(a, (Q,int)):
        a = Q(a)
        return z3.Q(a.numerator, a.denominator)
    if a.is_rational():
        return _exact_number(z3, a.as_fraction())
    return z3.AlgebraicNumRef(a.as_ast(), a.ctx)


def _expr(z3, variables, form):
    expr = _exact_number(z3,form[0])
    for a, x in zip(form[1:],variables):
        if a != 0:
            expr = expr + _exact_number(z3,a)*x
    return expr


def _value(form, point):
    return form[0] + sum(a*b for a,b in zip(form[1:],point))


def _valid(point, rows, box, faces=()):
    if not all(lo <= x <= hi for x,(lo,hi) in zip(point,box,strict=True)):
        return False
    for strict, form in rows:
        x = _value(form,point)
        if x < 0 or (strict and x == 0):
            return False
    return all(sum(_value(f,point)**2 for f in face) <= r*r for face,r in faces)


def _divide_exact(a, b):
    return (Q(a) if isinstance(a,int) else a) / b


def _substitute(form, basis):
    """Compose one affine form with four affine coordinate expressions."""
    result = _constant(form[0])
    for a, row in zip(form[1:],basis):
        if a != 0:
            result = _plus(result,_scaled(row,a))
    return result


def _parameterize(eq):
    """Return an exact affine parametrization of the common equality space."""
    pivots = {}
    for f in eq:
        row = list(f)
        for j,p in sorted(pivots.items()):
            if row[j] != 0:
                a = row[j]
                row = [c-a*v for c,v in zip(row,p)]
        j = next((i for i in range(1,5) if row[i] != 0),None)
        if j is None:
            if row[0] != 0:
                return None
            continue
        pivots[j] = [_divide_exact(c,row[j]) for c in row]
    # Inactive free coordinates of the returned five-column matrix stay at
    # zero, allowing reuse of the original four-variable LP.
    basis = [(Q(0),*(Q(j==k) for k in range(4))) for j in range(4)]
    for j,p in sorted(pivots.items(),reverse=True):
        p[j] = 0
        basis[j-1] = _scaled(_substitute(p,basis),-1)
    return basis, tuple(j-1 for j in pivots)


def _determined(eq, box):
    fiber = _parameterize(eq)
    if fiber is None:
        return True, None
    basis, constrained = fiber
    if len(constrained) == len(box):
        return True, [row[0] for row in basis]
    return False, None


def _aperture_cut(face, point, radius, cells):
    """Separate a point from the rational inscribed polytope for a face."""
    # On [-r,r] the maximum of the secant lines of the square on a
    # uniform partition is its piecewise-linear upper interpolant.
    sum_secants = _constant(-radius*radius)
    for f in face:
        v = _value(f, point)
        if v < -radius:
            return _plus(_constant(radius), f)
        if v > radius:
            return _plus(_constant(radius), _scaled(f,-1))
        j = min(cells-1, int(((v+radius)*cells)//(2*radius)))
        left, right = (radius*(2*k-cells)/cells for k in (j,j+1))
        secant = _plus(_scaled(f,left+right), _constant(-left*right))
        sum_secants = _plus(sum_secants, secant)
    if _value(sum_secants, point) > 0:
        return _scaled(sum_secants,-1)
    return None


def _linear_geometry(rows, box, *, rational, faces=(), cells=None):
    z3, _ = algebra._arithmetic()
    solver = z3.SolverFor("QF_LRA") if rational else z3.Tactic("qfnra-nlsat").solver()
    variables = [z3.Real("fiber_"+k) for k in GEOMETRY]
    for v,(lo,hi) in zip(variables,box):
        solver.add(v >= _exact_number(z3,lo), v <= _exact_number(z3,hi))
    for strict, form in rows:
        expr = _expr(z3, variables, form)
        solver.add(expr > 0 if strict else expr >= 0)
    if not rational:
        for face, radius in faces:
            coords = [_expr(z3,variables,f) for f in face]
            solver.add(z3.Sum([a*a for a in coords]) <= _exact_number(z3,radius*radius))
    while True:
        answer = solver.check()
        if answer == z3.unsat:
            return None
        if answer == z3.sat:
            model = solver.model()
            point = [algebra._decode(algebra._encode(model.eval(v,model_completion=True)))
                     for v in variables]
        elif not rational and faces:
            raise ArithmeticError("exact aperture solver: "+solver.reason_unknown())
        else:
            point = _eliminate(rows, box)
            if point is None:
                return None
        if not rational:
            return point
        cuts = [cut for f, r in faces if (cut := _aperture_cut(f,point,r,cells)) is not None]
        if not cuts:
            return point
        for cut in cuts:
            solver.add(_expr(z3,variables,cut) >= 0)
            rows.append((False,cut))


def _eliminate(rows, box):
    """Finite Fourier–Motzkin fallback over the real-algebraic coefficient field."""
    rows = list(rows)
    for j,(lo, hi) in enumerate(box):
        axis = [Q(int(k==j)) for k in range(len(box))]
        rows.append((False, (-lo,*axis)))
        rows.append((False, (hi,*(a*(-1) for a in axis))))

    def solve(original, dim):
        if dim == 0:
            return [] if all(f[0]>0 if s else f[0]>=0 for s,f in original) else None
        zero, lower, upper = [], [], []
        for strict, f in original:
            a = f[-1]
            if a == 0:
                zero.append((strict, f[:-1]))
            else:
                # x_last >= -rest/a for a>0, x_last <= -rest/a for a<0.
                fn = tuple(_divide_exact(v*(-1),a) for v in f[:-1])
                (lower if a>0 else upper).append((strict, fn))
        projected = zero + [(ls or hs, tuple(b-a for a,b in zip(l,h)))
                            for ls,l in lower for hs,h in upper]
        point = solve(projected, dim-1)
        if point is None:
            return None
        def val(f):
            return f[0] + sum(a*b for a,b in zip(f[1:],point))
        lo = max(val(f) for _,f in lower)
        hi = min(val(f) for _,f in upper)
        return [*point, _divide_exact(lo+hi,2)]
    return solve(rows,len(box))


def _enclosed_forms(optic, bands, bits):
    if type(bits) is not int or bits < 32:
        raise ValueError("expected at least 32 dyadic precision bits")
    ctx = DyadicContext(bits)
    enclosed = {k: ctx.interval(v) for k,v in optic.items()}
    directions = []
    for j in (1,2,3):
        if optic[f"r{j}"]:
            directions.append(timed_rotors(ctx, optic[f"p{j}"], optic[f"v{j}"], tuple(bands)))
        else:
            directions.append([(ctx.interval(1), ctx.interval(0))]*len(bands))
    for observed, orient in zip(bands.values(),zip(*directions)):
        yield observed, _ray_forms(enclosed, orient, lambda a:a.sqrt(), lambda a:a.lo>0)


def outer_geometry_possible(times, pairs, epsilon, optics, *, bits=64, geometry_bounds=None):
    """False proves a fixed-optics screen miss; True is inconclusive.

    Every physical geometry must satisfy the screen LP with each inequality's
    constant increased by its uniform coefficient enclosure error over the
    complete geometry box. Flight and aperture rows are discarded. Uncertain
    optical directions or divisions cannot exclude anything. For a parameter
    rectangle the caller must first enlarge epsilon by a valid bound on screen
    motion from the supplied optics, uniformly over the same geometry box.
    """
    optic, box, bands = _input(times,pairs,epsilon,optics,geometry_bounds)
    if any(lx > hx or ly > hy for lx,hx,ly,hy in bands.values()):
        return False
    rows = []
    try:
        for observed,(x,y,_,_) in _enclosed_forms(optic,bands,bits):
            rows.extend(_screen_rows(x,y,observed,box,1))
    except (_InvalidDirections, ArithmeticError):
        return True
    return _linear_geometry(rows,box,rational=True) is not None


def inner_geometry(times, pairs, epsilon, optics, *, bits=80, geometry_bounds=None,
                   aperture_radius=None, reserve=0):
    """A rational sufficient geometry LP with dyadic one-ray coefficients.

    On any fixed finite record and a fixed admissible rational optical point
    with positive slack in bands, travel and any sampled apertures, all
    sufficiently large precisions admit a rational geometry. A nonnegative
    reserve in length units tightens all three constraints to ease independent
    replay. With a specified reserve the same guarantee uses slack beyond it.
    A failed inner LP does not exclude its fiber.
    """
    optic, box, bands = _input(times,pairs,epsilon,optics,geometry_bounds)
    radius = _radius(aperture_radius)
    reserve = exact(reserve)
    if reserve < 0:
        raise ValueError("negative feasibility reserve")
    rows, surfaces = [], []
    try:
        for observed,(x,y,flights,faces) in _enclosed_forms(optic,bands,bits):
            rows.extend(_screen_rows(x,y,observed,box,-1,reserve=reserve))
            for form in flights:
                mid, error = _center_error(form, box)
                rows.append((True, (mid[0]-error-reserve, *mid[1:])))
            if radius is not None:
                for face in faces:
                    estimates = [_center_error(f,box) for f in face]
                    safe_radius = radius - reserve - sum(e for _,e in estimates)
                    if safe_radius <= 0:
                        return None
                    surfaces.append(([mid for mid,_ in estimates],safe_radius))
    except (_InvalidDirections, ArithmeticError):
        return None
    point = _linear_geometry(rows, box, rational=True, faces=surfaces, cells=1<<(bits//4))
    return None if point is None else _pack(optic,point)


def _coefficient_interval(a,ctx):
    if isinstance(a,(int,Q)):
        return a
    if a.is_rational():
        return a.as_fraction()
    digits = 1+ctx.bits//3
    return ctx.interval(a.lower(digits).as_fraction(),a.upper(digits).as_fraction())


def hybrid_geometry(times, pairs, epsilon, optics, *, bits=80, geometry_bounds=None,
                    aperture_radius=None, reserve=0):
    """Lift closed singleton output bands exactly and fit the remaining bands.

    Exact work is confined to singleton-band times with an undetermined
    affine coefficient. All other time rows, including non-singleton
    coordinates at an equality time, use rational sufficient restrictions.
    The optional reserve applies to non-singleton bands, flights and apertures.
    Independent stock replay is required to publish a witness. A miss is
    inconclusive, for example if another active inequality is also tight.
    """
    times, pairs = tuple(times),tuple(tuple(p) for p in pairs)
    optic, box, bands = _input(times,pairs,epsilon,optics,geometry_bounds)
    radius = _radius(aperture_radius)
    reserve = exact(reserve)
    if reserve < 0:
        raise ValueError("negative feasibility reserve")
    if any(lx>hx or ly>hy for lx,hx,ly,hy in bands.values()):
        return None
    equal = {t:r for t,r in bands.items() if r[0]==r[1] or r[2]==r[3]}
    if not equal:
        return inner_geometry(times,pairs,epsilon,optic,bits=bits,geometry_bounds=geometry_bounds,
                              aperture_radius=radius,reserve=reserve)
    eq = [(-lo,*(Q(i==j) for i in range(4))) for j,(lo,hi) in enumerate(box) if lo==hi]
    try:
        for t,(obs,(x,y,_,_)) in zip(equal,_enclosed_forms(optic,equal,bits)):
            precise = None
            for i,(form,(lo,hi)) in enumerate(zip((x,y),(obs[:2],obs[2:]))):
                if lo != hi:
                    continue
                mid,error = _center_error(form,box)
                if error == 0:
                    # Even a nonsingleton coefficient of a coordinate fixed
                    # to zero contributes exactly zero over this box.
                    f = mid
                else:
                    if precise is None:
                        precise = _ray_forms(optic,_exact_orient(optic,t),algebra._square_root,lambda a:a>0)
                    f = precise[i]
                eq.append((f[0]-lo,*f[1:]))
    except (_InvalidDirections, ArithmeticError):
        return None
    fiber = _parameterize(eq)
    if fiber is None:
        return None
    return _hybrid_fit(optic,box,bands,bits,radius,reserve,*fiber)


def _hybrid_fit(optic,box,bands,bits,radius,reserve,basis,constrained):
    # Each dependent coordinate q_i is now the exact affine expression
    # basis[i](z). Solve a rational inner LP on the free coordinates z.
    ctx = DyadicContext(bits)
    enclosed = [tuple(_coefficient_interval(c,ctx) for c in f) for f in basis]
    free_box = [(Q(0),Q(0)) if i in constrained else limits for i,limits in enumerate(box)]
    rows, surfaces = [], []
    for i in constrained:
        lo, hi = box[i]
        mid,error = _center_error(enclosed[i],free_box)
        rows.extend(((False,(mid[0]-lo-error,*mid[1:])),
                     (False,(hi-mid[0]-error,*(-c for c in mid[1:])))))
    def compose(f):
        return _substitute(f,enclosed)
    try:
        for obs,(x,y,flights,faces) in _enclosed_forms(optic,bands,bits):
            rows.extend(_screen_rows(compose(x),compose(y),obs,free_box,-1,
                                     skip_equal=True,reserve=reserve))
            for f in flights:
                mid,error = _center_error(compose(f),free_box)
                rows.append((True,(mid[0]-error-reserve,*mid[1:])))
            if radius is not None:
                for face in faces:
                    estimates = [_center_error(compose(f),free_box) for f in face]
                    safe_radius = radius-reserve-sum(e for _,e in estimates)
                    if safe_radius <= 0:
                        return None
                    surfaces.append(([mid for mid,_ in estimates],safe_radius))
    except (_InvalidDirections,ArithmeticError):
        return None
    point = _linear_geometry(rows,free_box,rational=True,faces=surfaces,cells=1<<(bits//4))
    return None if point is None else _pack(optic,[_value(f,point) for f in basis])


def exact_geometry(times, pairs, epsilon, optics, *, geometry_bounds=None, aperture_radius=None):
    """Fixed-optics mixed-strict feasibility over the real algebraics.

    A returned chart may contain encoded isolated algebraic roots. This routine
    can be extremely slow for high-degree rotations or composed refractions.
    An inconclusive exact aperture backend raises ArithmeticError.
    """
    optic, box, bands = _input(times,pairs,epsilon,optics,geometry_bounds)
    radius = _radius(aperture_radius)
    rows, surfaces = [], []
    eq = [(-lo, *(Q(i==j) for i in range(4))) for j,(lo,hi) in enumerate(box) if lo==hi]
    try:
        for t, observed in bands.items():
            x, y, flights, faces = _ray_forms(optic, _exact_orient(optic,t),
                                       algebra._square_root, lambda a:a>0)
            rows.extend(_inequalities(x,y,flights,observed))
            for f,(lo,hi) in zip((x,y),(observed[:2],observed[2:])):
                if lo == hi:
                    eq.append((f[0]-lo,*f[1:]))
            if radius is not None:
                surfaces.extend((face,radius) for face in faces)
    except _InvalidDirections:
        return None
    determined, point = _determined(eq,box)
    if not determined:
        point = _linear_geometry(rows, box, rational=False, faces=surfaces)
    if point is None:
        return None
    if not _valid(point,rows,box,surfaces):
        if determined:
            return None
        raise ArithmeticError("exact geometry model failed replay")
    return _pack(optic,point)
