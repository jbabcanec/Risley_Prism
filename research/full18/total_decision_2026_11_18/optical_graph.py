"""A rational quadratic graph of the ordered vector-Snell scanner at rational times.

All timestamps are seconds from the native phase origin (t=0). No temporal
rounding or resampling takes place. Atoms use zero on their right-hand side.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import lcm
from pathlib import Path
import importlib.util
import sys


NATIVE = tuple(f"{p}{i}" for p in ("v", "r", "p", "n") for i in (1, 2, 3)) + (
    "d", "g", "tx", "ty", "bx", "by")
Monomial = tuple[tuple[str, int], ...]
Polynomial = dict[Monomial, Fraction]
Atom = tuple[str, Polynomial]
CAP_GROUPS = {"wedge": ("r1", "r2", "r3"), "phase_half": ("p1", "p2", "p3"),
              "speed_step": ("v1", "v2", "v3"), "beam": ("tx", "ty")}


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise TypeError("expected an integer or an exact rational/decimal string")
    return Fraction(value)


@lru_cache(maxsize=1)
def cap_descriptors():
    filename = Path(__file__).resolve().parents[3] / "risley_lattice" / "exact_prior.py"
    spec = importlib.util.spec_from_file_location("_full18_total_angle_caps", filename)
    source = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = source
    spec.loader.exec_module(source)
    for cap in source.CAPS.values():
        cap.validate()
    return source.CAPS


class Expr(dict):
    """Sparse rational polynomial used while assembling graph atoms."""

    @staticmethod
    def of(value):
        if isinstance(value, Expr):
            return value
        return Expr({(): exact(value)}) if value else Expr()

    def __add__(self, other):
        result = Expr(self)
        for mon, coefficient in Expr.of(other).items():
            result[mon] = result.get(mon, 0) + coefficient
            if not result[mon]:
                del result[mon]
        return result

    __radd__ = __add__

    def __neg__(self):
        return Expr({mon: -c for mon, c in self.items()})

    def __sub__(self, other):
        return self + (-Expr.of(other))

    def __rsub__(self, other):
        return Expr.of(other) + (-self)

    def __mul__(self, other):
        right = Expr.of(other)
        result = Expr()
        for mon_a, a in self.items():
            for mon_b, b in right.items():
                powers = dict(mon_a)
                for name, exponent in mon_b:
                    powers[name] = powers.get(name, 0) + exponent
                mon = tuple(sorted(powers.items()))
                result[mon] = result.get(mon, 0) + a*b
                if not result[mon]:
                    del result[mon]
        return result

    __rmul__ = __mul__


def dot(left, right):
    return left[0]*right[0] + left[1]*right[1]


@dataclass(frozen=True)
class OpticalGraph:
    variables: tuple[str, ...]
    atoms: tuple[Atom, ...]
    labels: tuple[str, ...]
    native: tuple[str, ...]
    denominator: int
    outputs: tuple[tuple[str, str], ...]


class Build:
    def __init__(self):
        self.names = {}
        self.atoms = []
        self.labels = []

    def var(self, name):
        if name in self.names:
            raise ValueError("duplicate graph variable: " + name)
        x = Expr({((name, 1),): Fraction(1)})
        self.names[name] = x
        return x

    def atom(self, op, value, label):
        self.atoms.append((op, dict(Expr.of(value))))
        self.labels.append(label)

    def assign(self, name, value):
        x = self.var(name)
        self.atom("eq", x-value, name)
        return x

    def interval(self, x, lo, hi, label):
        self.atom("ge", x-lo, label + "_lower")
        self.atom("ge", hi-x, label + "_upper")

    def complex_variable(self, name):
        return self.var(name+"_re"), self.var(name+"_im")

    def cayley(self, name, t):
        c, s = self.complex_variable(name)
        # (c+i s)(1-i t) = 1+i t: two bilinear equations, unique at real t.
        self.atom("eq", c+t*s-1, name+"_cos")
        self.atom("eq", s-t*c-t, name+"_sin")
        return c, s

    def multiply(self, name, z, w):
        c, s = z
        a, b = w
        return (self.assign(name+"_re", c*a-s*b),
                self.assign(name+"_im", c*b+s*a))

    def angular_bound(self, spec, chart):
        name = "limit_"+spec.name
        # Clip the largest squared chart coordinate to the isolating window
        # from below. Only the intended conjugate occurs in this window.
        largest = Expr.of(spec.lower**2)
        for key in CAP_GROUPS[spec.name]:
            square = self.assign(name+"_"+key+"_squared", chart[key]*chart[key])
            tag = name+"_"+key+"_max"
            m = self.var(tag)
            self.atom("ge", m-largest, tag+"_previous")
            self.atom("ge", m-square, tag+"_current")
            self.atom("eq", (m-largest)*(m-square), tag+"_choice")
            largest = m
        self.atom("ge", spec.upper**2-largest, name+"_window")
        coefficients = spec.polynomial[::2]
        accumulator = Expr.of(coefficients[-1])
        for power in range(len(coefficients)-2, 0, -1):
            accumulator = self.assign(f"{name}_h{power}", accumulator*largest+coefficients[power])
        # Simple positive roots alternate sign starting at P(0)=1.
        left_sign = (-1)**(spec.positive_root_index-1)
        self.atom("ge", left_sign*(accumulator*largest+coefficients[0]), name+"_closed_cap")


def prior_lift(chart):
    """Uniquely complete the angular bound gates at an exact chart point.

    All results stay in its ordered field. The caller checks their polynomial
    sign conditions to decide membership in the prior.
    """
    result = {}
    for name, spec in cap_descriptors().items():
        tag = "limit_"+name
        largest = spec.lower**2
        for key in CAP_GROUPS[name]:
            square = chart[key]*chart[key]
            result[tag+"_"+key+"_squared"] = square
            largest = max(largest, square)
            result[tag+"_"+key+"_max"] = largest
        coefficients = spec.polynomial[::2]
        accumulator = coefficients[-1]
        for power in range(len(coefficients)-2, 0, -1):
            accumulator = accumulator*largest+coefficients[power]
            result[f"{tag}_h{power}"] = accumulator
    return result


class Rotor:
    def __init__(self, build, index, speed, phase, denominator, max_tick):
        self.b = build
        self.name = f"s{index}"
        self.phase = build.cayley(self.name+"_phase", phase)
        step20 = build.cayley(self.name+"_standard", speed)
        m = denominator//20
        if m == 1:
            tick = step20
        else:
            tick = build.complex_variable(self.name+"_tick")
            build.atom("eq", dot(tick,tick)-1, self.name+"_tick_unit")
        self.powers = [tick]
        # All sample powers and the clock link share these square gates.
        for level in range(1, max(m, max_tick).bit_length()):
            self.powers.append(build.multiply(f"{self.name}_sq{level}", self.powers[-1], self.powers[-1]))
        if m > 1:
            powered = self.power(m, self.name+"_link")
            build.atom("eq", powered[0]-step20[0], self.name+"_standard_cos_match")
            build.atom("eq", powered[1]-step20[1], self.name+"_standard_sin_match")
            for level in range(m.bit_length()):
                build.atom("gt", self.powers[level][0], f"{self.name}_principal_{level}")

    def power(self, k, name):
        result = None
        remainder = abs(k)
        while remainder:
            bit = remainder & -remainder
            level = bit.bit_length()-1
            term = self.powers[level]
            result = term if result is None else self.b.multiply(f"{name}_b{level}", result, term)
            remainder -= bit
        if result is None:
            return Expr.of(1), Expr.of(0)
        return (result[0], -result[1]) if k < 0 else result

    def orientation(self, k, name):
        if not k:
            return self.phase
        return self.b.multiply(name+"_oriented", self.phase, self.power(k, name))


def build_graph(times, pairs, epsilon, *, angular_prior=None):
    """Return the exact graph on every supplied row, sharing duplicate-time rays.

    A polynomial key is a sorted tuple of (variable name, positive integer
    exponent) entries. The empty tuple denotes 1. All coefficients are exact
    Fractions. Each atom is (relation, polynomial), with relation eq/ge/gt.
    The i-th entry of outputs contains the two screen names for input row i.
    """
    times = tuple(map(exact,times))
    pairs = tuple(tuple(map(exact, pair)) for pair in pairs)
    eps = exact(epsilon)
    if len(times) != len(pairs) or any(len(pair) != 2 for pair in pairs) or eps < 0:
        raise ValueError("expected a timed planar record and nonnegative epsilon")
    D = 20
    for t in times:
        D = lcm(D, t.denominator)
    ticks = [t.numerator*(D//t.denominator) for t in times]
    b = Build()
    x = {name: b.var(name) for name in NATIVE}
    if angular_prior is None:
        for spec in cap_descriptors().values():
            b.angular_bound(spec, x)
    else:
        angular_prior(b, x)
    for j in (1,2,3):
        b.interval(x[f"n{j}"], Fraction(13,10), Fraction(9,5), f"n{j}")
    for name, lo, hi in (("bx",-5,5),("by",-5,5),("d",50,200),("g",2,15)):
        b.interval(x[name], lo, hi, name)
    if not ticks:
        return OpticalGraph(tuple(b.names), tuple(b.atoms), tuple(b.labels), NATIVE, D, ())
    max_tick = max(map(abs, ticks))

    z0 = b.var("incident_z")
    q0 = (b.assign("incident_x", x["tx"]*z0), b.assign("incident_y", x["ty"]*z0))
    b.atom("eq", dot(q0,q0)+z0*z0-1, "incident_unit")
    b.atom("gt", z0, "incident_axial")
    p0 = (x["bx"]+6*x["tx"], x["by"]+6*x["ty"])
    rotors = [Rotor(b,j,x[f"v{j}"],x[f"p{j}"],D,max_tick) for j in (1,2,3)]
    output_by_tick, outputs = {}, []
    for row, (tick, pair) in enumerate(zip(ticks, pairs)):
        if tick not in output_by_tick:
            q, p = q0, p0
            for j, rotor in enumerate(rotors, start=1):
                tag = f"k{row}_j{j}"
                phase = rotor.orientation(tick, tag)
                u = tuple(b.assign(tag+"_u"+a, w*x[f"r{j}"]) for a, w in zip("xy",phase))
                H = b.var(tag+"_H")
                n = x[f"n{j}"]
                b.atom("eq", H*H+dot(q,q)-n*n, tag+"_glass_norm")
                b.atom("gt", H, tag+"_glass_axial")
                qout = (b.var(tag+"_X"), b.var(tag+"_Y"))
                Z = b.var(tag+"_Z")
                b.atom("eq", dot(qout,qout)+Z*Z-1, tag+"_air_unit")
                for a, new, old, m in zip("xy",qout,q,u):
                    b.atom("eq", new-old+m*(Z-H), tag+"_snell_"+a)
                b.atom("gt", H-dot(u,q), tag+"_incoming_normal")
                b.atom("gt", Z-dot(u,qout), tag+"_outgoing_normal")
                b.atom("gt", Z, tag+"_forward_air")
                glass, air = b.var(tag+"_glass_flight"), b.var(tag+"_air_flight")
                b.atom("gt", glass, tag+"_glass_forward")
                b.atom("gt", air, tag+"_air_forward")
                hit = tuple(b.assign(tag+"_exit_"+a, y+glass*v) for a,y,v in zip("xy",p,q))
                tilt_height = dot(u,hit)
                b.atom("eq", glass*H-3-tilt_height, tag+"_exit_plane")
                b.atom("eq", air*Z+tilt_height-x["d" if j==3 else "g"], tag+"_next_plane")
                p = tuple(b.assign(tag+"_next_"+a, y+air*v) for a,y,v in zip("xy",hit,qout))
                q = qout
            output_by_tick[tick] = (tag+"_next_x", tag+"_next_y")
        names = output_by_tick[tick]
        outputs.append(names)
        for a, name, y in zip("xy", names, pair):
            b.interval(b.names[name], y-eps, y+eps, f"reading_{row}_{a}")
    return OpticalGraph(tuple(b.names), tuple(b.atoms), tuple(b.labels), NATIVE, D, tuple(outputs))
