"""Construct exact stock geometry as a small system of physical screen equalities.

The public chart_exact is a standalone scanner program. At the specified
optics, compute the affine screen forms at its listed times. Set the free
geometry coordinates to their rational values. Solve the listed square
system for the remaining geometry by Cramer's rule. Every coefficient is a
specified real algebraic value even at a nonstandard rational clock. The
check below proves the determinant nonzero and encloses the exact solution.
No symbolic expansion of a Snell square-root tower is needed.
"""

from fractions import Fraction as Q
from itertools import combinations

if __package__:
    from . import stock, geometry_witness as geo
else:
    import stock
    import geometry_witness as geo


KIND = "stock_implicit_geometry_v1"
RULE = "coupled_snell_affine_cramer_v1"
AXES = geo.GEOMETRY


def _det(matrix):
    if len(matrix) == 1:
        return matrix[0][0]
    total = 0
    for i, value in enumerate(matrix[0]):
        minor = [row[:i]+row[i+1:] for row in matrix[1:]]
        total += (-1)**i*value*_det(minor)
    return total


def _interval(value, ctx):
    return value if hasattr(value, "lower") else ctx.interval(value)


def _ray_data(times, pairs, eps, optics, profile, bits):
    if type(bits) is not int or bits < 32:
        raise ValueError("expected at least 32 precision bits")
    opts,box,bands = geo._input(times,pairs,eps,optics,None)
    if not stock._admits_rational_optics(opts,profile) or any(
            lx>hx or ly>hy for lx,hx,ly,hy in bands.values()):
        return None
    # Stationary stage normals give exactly the same affine screen and face
    # forms at every time, regardless of how many independent data rows occur.
    static = all(opts[f"r{j}"] == 0 or opts[f"v{j}"] == 0 for j in (1,2,3))
    if static and bands:
        t = next(iter(bands))
        values = list(bands.values())
        bands = {t:(max(a[0] for a in values), min(a[1] for a in values),
                    max(a[2] for a in values), min(a[3] for a in values))}
        if bands[t][0]>bands[t][1] or bands[t][2]>bands[t][3]:
            return None
    try:
        rays = {t:f for t,(_,f) in zip(bands,geo._enclosed_forms(opts,bands,bits),strict=True)}
    except (geo._InvalidDirections, ArithmeticError, ValueError):
        return None
    return opts, box, bands, rays


def _pinned(bands):
    return [(t,i,row[2*i]) for t,row in bands.items() for i in (0,1)
            if row[2*i] == row[2*i+1]]


def _basis(rays, pins, pivot, ctx):
    """Enclose the exact affine functions of the free geometry by determinants."""
    forms = [rays[t][a] for t,a,_ in pins]
    matrix = [[_interval(row[j+1],ctx) for j in pivot] for row in forms]
    denominator = _det(matrix)
    if denominator.lo <= 0 <= denominator.hi:
        return None
    basis = [list((Q(0),*(Q(i==j) for j in range(4)))) for i in range(4)]
    free = [j for j in range(4) if j not in pivot]
    for i,j in enumerate(pivot):
        basis[j] = [Q(0)]*5
        for k in (-1,*free):
            rhs = ([target-f[0] for (_,_,target),f in zip(pins,forms,strict=True)]
                   if k == -1 else [-f[k+1] for f in forms])
            replaced = [row[:i]+[v]+row[i+1:] for row,v in zip(matrix,rhs,strict=True)]
            basis[j][k+1] = _det(replaced)/denominator
    return basis


def _evaluate_point(data, pins, pivot, free, basis, ctx, times, pairs, eps, profile):
    opts,box,bands,rays = data
    if set(free) != {AXES[i] for i in range(4) if i not in pivot}:
        return None
    z = [Q(0) if i in pivot else free[AXES[i]] for i in range(4)]
    if any(not lo <= val <= hi for i,(val,(lo,hi)) in enumerate(zip(z,box)) if i not in pivot):
        return None
    # The representation of a free parameter is the exact rational in the
    # controller. Converting it to a dyadic outward box could widen a rational
    # hardware endpoint. Use the exact scalar for its admission.
    q = [_interval(geo._value(basis[i],z),ctx) if i in pivot else z[i] for i in range(4)]
    if any(q[i].lower < box[i][0] or q[i].upper > box[i][1] for i in pivot):
        return None
    solved = {(t,a) for t,a,_ in pins}
    for t,(x,y,flights,faces) in rays.items():
        target = bands[t]
        for a,row in enumerate((x,y)):
            if (t,a) not in solved:
                band = _interval(geo._value(row,q),ctx)
                if band.lower < target[2*a] or band.upper > target[2*a+1]:
                    return None
        if any(_interval(geo._value(row,q),ctx).lower <= 0 for row in flights):
            return None
        for face in faces:
            components = [_interval(geo._value(f,q),ctx) for f in face]
            if sum(max(abs(v.lower),abs(v.upper))**2 for v in components) > stock.RADIUS**2:
                return None
    chart = {"rule":RULE, "optics":{k:str(v) for k,v in opts.items()},
             "free_geometry":{k:str(v) for k,v in free.items()},
             "solved_geometry":[AXES[i] for i in pivot],
             "screen_equalities":[[str(t),"xy"[axis],str(y)] for t,axis,y in pins]}
    enclosures = {AXES[i]:[str(q[i].lower),str(q[i].upper)] if i in pivot else [str(q[i])]*2
                  for i in range(4)}
    approximate = opts | {AXES[i]:q[i].midpoint if i in pivot else q[i] for i in range(4)}
    return stock.header(times,pairs,eps,profile) | {
        "status":"YES", "chart_exact":chart, "geometry_enclosures":enclosures,
        "scanner_native_approximate":stock.timed_trace.native_display(approximate),
        "max_component_error_upper":str(eps), "certificate":{"kind":KIND, "bits":ctx.bits}}


def _inner_free(data,pins,pivot,basis,ctx):
    """Sufficient rational LP in at most three free coordinates, including aperture cuts."""
    _,box,bands,rays = data
    free_box = [(Q(0),Q(0)) if i in pivot else b for i,b in enumerate(box)]
    rows, surfaces = [], []
    # Leave room for the independent evaluation at the proposed scanner.
    reserve = Q(1,2**(ctx.bits//2))
    for i in pivot:
        mid,error = geo._center_error(basis[i],free_box)
        rows.extend(((False,(mid[0]-box[i][0]-error-reserve,*mid[1:])),
                     (False,(box[i][1]-mid[0]-error-reserve,*(-a for a in mid[1:])))))
    solved = {(t,a) for t,a,_ in pins}
    for t,(x,y,flights,faces) in rays.items():
        target = bands[t]
        for a,f in enumerate((x,y)):
            if (t,a) in solved:
                continue
            mid,error = geo._center_error(geo._substitute(f,basis),free_box)
            rows.extend(((False,(mid[0]-target[2*a]-error-reserve,*mid[1:])),
                         (False,(target[2*a+1]-mid[0]-error-reserve,*(-v for v in mid[1:])))))
        for f in flights:
            mid,error = geo._center_error(geo._substitute(f,basis),free_box)
            rows.append((True,(mid[0]-error-reserve,*mid[1:])))
        for face in faces:
            intervals = [geo._center_error(geo._substitute(f,basis),free_box) for f in face]
            radius = stock.RADIUS-reserve-sum(e for _,e in intervals)
            if radius <= 0:
                return None
            surfaces.append(([mid for mid,_ in intervals],radius))
    point = geo._linear_geometry(rows,free_box,rational=True,faces=surfaces,cells=1<<(ctx.bits//4))
    return None if point is None else {AXES[j]:point[j] for j in range(4) if j not in pivot}


def try_implicit(times, pairs, eps, profile, optics, *, bits=80):
    """Return a verified scanner on a regular pinned geometry fiber, or None.

    The routine covers one to four independent exact screen pins at the
    proposed rational optics. A nonzero minor must be separable at the chosen
    precision. Other bands and physical constraints use directed enclosure.
    """
    times,pairs,eps = stock.public.normalize(times,pairs,eps)
    data = _ray_data(times,pairs,eps,optics,profile,bits)
    if data is None:
        return None
    pins = _pinned(data[2])
    if not 1 <= len(pins) <= 4:
        return None
    ctx = geo.DyadicContext(bits)
    for pivot in combinations(range(4),len(pins)):
        basis = _basis(data[3],pins,pivot,ctx)
        if basis is None:
            continue
        free = {k:stock.graph.exact(optics[k]) if k in optics else sum(data[1][i])/2
                for i,k in enumerate(AXES) if i not in pivot}
        def evaluate(candidate):
            return _evaluate_point(data,pins,pivot,candidate,basis,ctx,times,pairs,eps,profile)
        if result := evaluate(free):
            return result
        candidate = _inner_free(data,pins,pivot,basis,ctx)
        if candidate is not None and (result := evaluate(candidate)):
            return result
    return None


def replay(times,pairs,eps,profile,result):
    """Reconstruct the exact controller from its four-dimensional Cramer rule; no optimizer."""
    chart = result["chart_exact"]
    bits = result["certificate"]["bits"]
    if (not isinstance(chart,dict) or chart["rule"] != RULE
            or not isinstance(chart["optics"],dict) or set(chart["optics"]) != set(geo.OPTICS)
            or not isinstance(chart["solved_geometry"],list) or not isinstance(chart["free_geometry"],dict)):
        return False
    data = _ray_data(times,pairs,eps,chart["optics"],profile,bits)
    if data is None:
        return False
    pins = _pinned(data[2])
    pivot = tuple(AXES.index(k) for k in chart["solved_geometry"])
    if not 1 <= len(pins) == len(pivot) <= 4 or tuple(sorted(set(pivot))) != pivot:
        return False
    ctx = geo.DyadicContext(bits)
    basis = _basis(data[3],pins,pivot,ctx)
    if basis is None:
        return False
    free = {k:stock.graph.exact(v) for k,v in chart["free_geometry"].items()}
    expected = _evaluate_point(data,pins,pivot,free,basis,ctx,times,pairs,eps,profile)
    if expected is None:
        return False
    return ({k:v for k,v in result.items() if k != "scanner_native_approximate"} ==
            {k:v for k,v in expected.items() if k != "scanner_native_approximate"})


def materialize(result, fractional_bits=80):
    """Enclose every geometry setting of a verified controller using only the receipt.

    Each interval is at most 2**(-fractional_bits) mm wide. The face rays
    use the controller's defining local times. An optional phase_origin_s on
    the receipt specifies when its native initial phases are to be applied.
    """
    if type(fractional_bits) is not int or fractional_bits < 1:
        raise ValueError("expected a positive integer number of fractional bits")
    chart = result["chart_exact"]
    if chart["rule"] != RULE or result["certificate"]["kind"] != KIND:
        raise ValueError("expected an implicit stock geometry receipt")
    opts = {k:stock.graph.exact(v) for k,v in chart["optics"].items()}
    pins = [(stock.graph.exact(t),"xy".index(a),stock.graph.exact(y)) for t,a,y in chart["screen_equalities"]]
    pivot = tuple(AXES.index(k) for k in chart["solved_geometry"])
    free = {k:stock.graph.exact(v) for k,v in chart["free_geometry"].items()}
    times = dict.fromkeys((t for t,_,_ in pins),(Q(0),)*4)
    z = [Q(0) if i in pivot else free[AXES[i]] for i in range(4)]
    bits = result["certificate"]["bits"]
    tolerance = Q(1,2**fractional_bits)
    validated = False
    while True:
        ctx = geo.DyadicContext(bits)
        try:
            rays = {t:ray for t,(_,ray) in zip(times,geo._enclosed_forms(opts,times,bits),strict=True)}
            basis = _basis(rays,pins,pivot,ctx)
        except (geo._InvalidDirections, ArithmeticError, ValueError):
            basis = None
        if basis is None:
            if not validated:
                raise ValueError("regular system could not be validated at its receipt precision")
            bits *= 2
            continue
        validated = True
        out = {}
        for i,k in enumerate(AXES):
            if i in pivot:
                enclosure = _interval(geo._value(basis[i],z),ctx)
                out[k] = (enclosure.lower,enclosure.upper)
            else:
                out[k] = (z[i],z[i])
        if all(hi-lo <= tolerance for lo,hi in out.values()):
            return out
        bits = max(2*bits, fractional_bits)
