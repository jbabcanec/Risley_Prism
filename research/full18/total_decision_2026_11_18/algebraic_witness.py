"""Exact primitive-element witnesses for a finite rational polynomial graph.

Univariate polynomials are tuples in ascending order. A missing coordinate
denotes zero. The verifier only uses integer and rational arithmetic.
"""

from fractions import Fraction as Q
from itertools import count
from math import lcm


def trim(coefficients):
    a = list(coefficients)
    while a and not a[-1]:
        a.pop()
    return tuple(a)


def add(a, b):
    result = list(a) + [0] * max(0, len(b)-len(a))
    for i, c in enumerate(b):
        result[i] += c
    return trim(result)


def multiply(a, b):
    if not a or not b:
        return ()
    result = [0] * (len(a)+len(b)-1)
    for i, c in enumerate(a):
        for j, d in enumerate(b):
            result[i+j] += c*d
    return trim(result)


def divide(a, b):
    if not b:
        raise ZeroDivisionError
    quotient = [0] * max(0, len(a)-len(b)+1)
    while a and len(a) >= len(b):
        shift = len(a)-len(b)
        factor = Q(a[-1]) / b[-1]
        quotient[shift] = factor
        a = add(a, [0]*shift + [-factor*c for c in b])
    return trim(quotient), a


def gcd(a, b):
    while b:
        a, b = b, divide(a, b)[1]
    return tuple(Q(c)/a[-1] for c in a)


def derivative(a):
    return trim(i*a[i] for i in range(1, len(a)))


def evaluate(a, x):
    value = Q(0)
    for c in reversed(a):
        value = value*x+c
    return value


def sturm(f):
    chain = [f, derivative(f)]
    while chain[-1]:
        r = divide(chain[-2], chain[-1])[1]
        chain.append(tuple(-c for c in r))
    return chain[:-1]


def variations(chain, x):
    signs = [v > 0 for p in chain if (v := evaluate(p, x))]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def root_count(chain, a, b):
    return variations(chain, a) - variations(chain, b)


def interval_evaluate(p, a, b):
    lo = hi = 0
    for c in reversed(p):
        products = (lo*a, lo*b, hi*a, hi*b)
        lo, hi = min(products)+c, max(products)+c
    return lo, hi


class IsolatedRoot:
    def __init__(self, f, a, b):
        if len(f) < 2 or a >= b or not evaluate(f, a) or not evaluate(f, b):
            raise ValueError("expected an open isolating interval with nonroot endpoints")
        if len(gcd(f, derivative(f))) != 1 or root_count(sturm(f), a, b) != 1:
            raise ValueError("expected one isolated root of a square-free polynomial")
        self.f, self.a, self.b = f, a, b

    def sign(self, p):
        if len(p) <= 1:
            c = p[0] if p else 0
            return (c > 0) - (c < 0)
        a, b = self.a, self.b
        shared = gcd(self.f, p)
        if len(shared) > 1 and root_count(sturm(shared), a, b):
            return 0
        left_positive = evaluate(self.f, a) > 0
        while True:
            lo, hi = interval_evaluate(p, a, b)
            if lo > 0 or hi < 0:
                self.a, self.b = a, b
                return 1 if lo > 0 else -1
            mid = (a+b)/2
            value = evaluate(self.f, mid)
            if not value:
                v = evaluate(p, mid)
                return (v > 0) - (v < 0)
            if (value > 0) == left_positive:
                a = mid
            else:
                b = mid


def rational(x):
    if type(x) not in (int, str, Q):
        raise TypeError("expected an exact number")
    return Q(x)


def approximate_chart(proof, names):
    """Give bounded-width rational approximations for native-unit display."""
    f = trim(proof["polynomial"])
    a, b = map(rational, proof["interval"])
    coords = {k: divide(trim(map(rational, proof["coordinates"].get(k, []))), f)[1] for k in names}
    left_positive = evaluate(f, a) > 0
    while True:
        bounds = {k: interval_evaluate(p, a, b) for k, p in coords.items()}
        if all(hi-lo <= Q(1, 10**18) for lo, hi in bounds.values()):
            return {k: str((Q(lo)+hi)/2) for k, (lo, hi) in bounds.items()}
        mid = (a+b)/2
        value = evaluate(f, mid)
        if not value:
            return {k: str(evaluate(p, mid)) for k, p in coords.items()}
        if (value > 0) == left_positive:
            a = mid
        else:
            b = mid


def verify_yes(graph, proof):
    try:
        if not isinstance(proof, dict) or proof.get("kind") != "primitive_element_v1":
            return False
        raw, interval, raw_coords = (proof[k] for k in ("polynomial", "interval", "coordinates"))
        if (not isinstance(raw, list) or any(type(c) is not int for c in raw)
                or not isinstance(interval, list) or len(interval) != 2
                or not isinstance(raw_coords, dict) or not raw_coords.keys() <= set(graph.variables)):
            return False
        f = trim(raw)
        root = IsolatedRoot(f, *map(rational, interval))
        coords = {}
        for name, cs in raw_coords.items():
            if not isinstance(cs, list):
                return False
            coords[name] = divide(trim(map(rational, cs)), f)[1]
        cache = {(): (Q(1),)}
        for relation, polynomial in graph.atoms:
            p = ()
            for mon, coeff in polynomial.items():
                if mon not in cache:
                    value = (Q(1),)
                    for name, exponent in mon:
                        base = coords.get(name, ())
                        while value and exponent:
                            if exponent & 1:
                                value = divide(multiply(value, base), f)[1]
                            exponent >>= 1
                            if exponent:
                                base = divide(multiply(base, base), f)[1]
                    cache[mon] = value
                p = add(p, tuple(coeff*c for c in cache[mon]))
            sign = root.sign(p)
            if not {"eq": sign == 0, "ge": sign >= 0, "gt": sign > 0}[relation]:
                return False
        return True
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return False


def integer_vector(n):
    """Bijection from natural numbers to finite lists of natural numbers."""
    result = []
    while n:
        bit = (n & -n).bit_length()-1
        result.append(bit)
        n >>= bit+1
    return result


def signed(n):
    return -(n//2)-1 if n % 2 else n//2


def candidate(names, data):
    if not data:
        return None
    degree = data[0]+1
    start = degree+6
    if len(data) < start or (len(data)-start) % 4:
        return None
    polynomial = [signed(x) for x in data[1:degree+2]]
    if polynomial[-1] == 0:
        return None
    al, ad, bl, bd = data[degree+2:start]
    a, b = Q(signed(al), ad+1), Q(signed(bl), bd+1)
    if a >= b:
        return None
    coordinates = {}
    for i in range(start, len(data), 4):
        axis, power, numerator, den = data[i:i+4]
        if axis >= len(names) or power >= degree:
            return None
        cs = coordinates.setdefault(names[axis], [])
        cs.extend(["0"] * max(0, power+1-len(cs)))
        cs[power] = str(Q(signed(numerator), den+1))
    return {"kind": "primitive_element_v1", "polynomial": polynomial,
            "interval": [str(a), str(b)], "coordinates": coordinates}


def univariate_candidates(graph):
    """Isolate all real roots of one nonconstant equality on a univariate graph."""
    if len(graph.variables) != 1:
        return
    name, = graph.variables
    for relation, poly in graph.atoms:
        if relation != "eq" or not any(poly):
            continue
        terms = {mon[0][1] if mon else 0: c for mon, c in poly.items()}
        p = trim(terms.get(i, 0) for i in range(max(terms)+1))
        if len(p) < 2:
            continue
        f = divide(p, gcd(p, derivative(p)))[0]
        den = lcm(*(Q(c).denominator for c in f))
        f = tuple(int(c*den) for c in f)
        bound = Q(2 + max(abs(c)//abs(f[-1]) for c in f[:-1]))
        pending, chain = [(-bound, bound)], sturm(f)
        while pending:
            a, b = pending.pop()
            number = root_count(chain, a, b)
            if number == 1:
                yield {"kind":"primitive_element_v1", "polynomial":list(f),
                       "interval":[str(a), str(b)], "coordinates":{name:["0","1"]}}
            elif number > 1:
                mid = (a+b)/2
                while not evaluate(f, mid):
                    mid = (a+mid)/2
                pending.extend([(a, mid), (mid, b)])
        return


def yes_search_steps(graph):
    for proof in univariate_candidates(graph):
        yield proof if verify_yes(graph, proof) else None
    for n in count():
        proof = candidate(graph.variables, integer_vector(n))
        yield proof if proof and verify_yes(graph, proof) else None
