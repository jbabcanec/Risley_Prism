"""Complete positive semidecision enumerating only the 18 native coordinates.

Each proposed scalar is real algebraic. The exact optical lift constructs the
time, direction and surface-intersection variables. Run native_worker in its
own process; individual algebraic field operations can be expensive.
"""

from fractions import Fraction as Q
from itertools import count, product
from math import gcd

if __package__:
    from . import decision_backend as backend, optical_graph as optics
else:
    import decision_backend as backend
    import optical_graph as optics


GROUPS = (("v1", "r1"), ("v2", "r2"), ("v3", "r3"), ("p1", "p2", "p3"),
          ("n1", "n2", "n3"), ("tx", "ty"), ("bx", "by"), ("g", "d"))
AXES = tuple(key for group in GROUPS for key in group)
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)


def domains():
    caps = optics.cap_descriptors()
    bounds = {key: (-caps[group].upper, caps[group].upper, caps[group])
              for group, keys in optics.CAP_GROUPS.items() for key in keys}
    for j in (1, 2, 3):
        bounds[f"n{j}"] = Q(13, 10), Q(9, 5), None
    for key, lo, hi in (("bx", -5, 5), ("by", -5, 5), ("d", 50, 200), ("g", 2, 15)):
        bounds[key] = Q(lo), Q(hi), None
    return bounds


def radical_inverse(index, base):
    weight, value = Q(1, base), Q(0)
    while index:
        index, digit = divmod(index, base)
        value += weight*digit
        weight /= base
    return value


def halton_charts(bounds):
    # The full-dimensional subsequence is dense. Earlier prefixes vary one
    # or more rotor groups at a time and have lower exact field degrees.
    center = {key: (lo+hi)/2 for key, (lo, hi, _) in bounds.items()}
    for n in count():
        index, prefix = divmod(n, len(GROUPS))
        chart = dict(center)
        for i, key in enumerate(k for g in GROUPS[:prefix+1] for k in g):
            lo, hi, _ = bounds[key]
            chart[key] = lo + (hi-lo)*radical_inverse(index+2, PRIMES[i])
        yield chart


def scalar_stream():
    """Enumerate every real algebraic number in [-1,1], including endpoints."""
    yield Q(0)
    z3, zn = backend._arithmetic()
    for level in count(1):
        # Reduced nonzero rationals in the unit interval have height denominator.
        for numerator in range(1, level+1):
            if gcd(numerator, level) == 1:
                yield Q(numerator, level)
                yield Q(-numerator, level)
        for degree in range(2, level+1):
            height = level+1-degree
            for tail in product(range(-height, height+1), repeat=degree):
                if tail[0] == 0:
                    continue  # An irrational's minimal polynomial has nonzero constant.
                for lead in range(1, height+1):
                    coeff = (*tail, lead)
                    if max(map(abs, coeff)) != height or gcd(*coeff) != 1:
                        continue
                    poly = backend._polynomial(coeff, z3.RealVar(0))
                    for root in zn.isolate_roots(poly):
                        if not root.is_rational() and -1 <= root <= 1:
                            yield root


def rank_vectors(total, dimension):
    """All weak compositions of a nonnegative integer, in finite time."""
    if dimension == 1:
        yield (total,)
        return
    for first in range(total, -1, -1):
        for rest in rank_vectors(total-first, dimension-1):
            yield (first, *rest)


def algebraic_charts(bounds):
    scalars, catalogue, axis_values = scalar_stream(), [], {}
    for height in count():
        catalogue.append(next(scalars))
        for ranks in rank_vectors(height, len(AXES)):
            chart = {}
            for key, rank in zip(AXES, ranks, strict=True):
                cache_key = key, rank
                if cache_key not in axis_values:
                    lo, hi, _ = bounds[key]
                    axis_values[cache_key] = (lo+hi)/2 + catalogue[rank]*((hi-lo)/2)
                chart[key] = axis_values[cache_key]
            yield chart


def admitted(chart, bounds):
    # Affine images already satisfy each rational outer interval. Decide
    # angular endpoints exactly, without an approximate inverse tangent.
    for key, (_, _, cap) in bounds.items():
        if cap is None:
            continue
        x = chart[key]
        if x < 0:
            x = -x
        if x <= cap.lower:
            continue
        result = 0
        for c in reversed(cap.polynomial):
            result = result*x+c
        if result*((-1)**(cap.positive_root_index-1)) < 0:
            return False
    return True


def native_worker(times, pairs, eps):
    """Return a full certified YES when found, or report an unavailable accelerator.

    A run with no compatible scanner continues searching. The caller races
    this positive search against independent global refutation search.
    """
    try:
        backend._arithmetic()
    except (ImportError, OSError) as exc:
        return {"status": "UNAVAILABLE", "reason": str(exc)}
    times = tuple(map(optics.exact, times))
    pairs = tuple(tuple(map(optics.exact, p)) for p in pairs)
    eps = optics.exact(eps)
    bounds = domains()
    exact, rational = algebraic_charts(bounds), halton_charts(bounds)
    for iteration in count():
        for source, stream in (("algebraic", exact), ("halton", rational)):
            chart = next(stream)
            if not admitted(chart, bounds):
                continue
            encoding = {key: backend._serialize(v) for key, v in chart.items()}
            result = backend.certify_chart(times, pairs, eps, encoding)
            if result["status"] == "YES":
                return result | {"native_search": {"sequence": source, "index": iteration}}
