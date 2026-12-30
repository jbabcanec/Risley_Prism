"""Uniform physical margins and a quantitative forward cover for the stock bench.

Wedge slope is signed.  The half-angle phase chart [-1,1] on either signed
branch covers a whole revolution.  f = (20/pi)*atan(v) Hz.  Distances use
the benchtop model's millimetre scale. All returned errors and margins are
exact rationals, with outward integer rounding for transcendental bounds.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
import argparse
import json
from math import ceil, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "practical_2026_11_18"))
from timed_trace import DyadicContext, exact


INDEX = Q(151509, 100000)
SLOW_CAP = Q(5, 72)
FAST_CAP = Q(2)
APERTURE_RADIUS = Q(251, 25)
WEDGE_DEGREES = Q(233, 60)
WEDGE_TOLERANCE = Q(1, 120)
GEOMETRY = ("bx", "by", "g", "d")
_NATIVE = {f"{prefix}{j}" for prefix in "vrpn" for j in (1, 2, 3)} | set(GEOMETRY) | {"tx", "ty"}


def _stages(active):
    stages = tuple(sorted(active))
    if (len(stages) not in (2, 3) or any(type(j) is not int or j not in (1, 2, 3) for j in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError("expected two or three distinct active slots in {1,2,3}")
    return stages


@lru_cache(maxsize=64)
def _tan_turns(turns, bits):
    """Rational bounds for tan(2*pi*turns) in this first-quadrant chart."""
    ctx = DyadicContext(bits)
    if turns == 0:
        return Q(0), Q(0)
    s, c = ctx.sincos_turns(turns)
    if c.lo <= 0:
        raise ArithmeticError("tangent denominator not proven positive")
    out = s / c
    return out.lower, out.upper


@dataclass(frozen=True)
class Axis:
    """The true interval contains [inner_lo,inner_hi] and lies in [outer_lo,outer_hi]."""
    outer_lo: Q
    inner_lo: Q
    inner_hi: Q
    outer_hi: Q

    @classmethod
    def rational(cls, lo, hi):
        lo, hi = exact(lo), exact(hi)
        return cls(lo, lo, hi, hi)

    def __post_init__(self):
        if not self.outer_lo <= self.inner_lo <= self.inner_hi <= self.outer_hi:
            raise ValueError("invalid enclosure of a stock interval")

    def reflected(self):
        return Axis(-self.outer_hi, -self.inner_hi, -self.inner_lo, -self.outer_lo)

    @property
    def edge_error(self):
        return max(self.inner_lo - self.outer_lo, self.outer_hi - self.inner_hi)

    def midpoint(self, index, count):
        if type(count) is not int or count < 1 or type(index) is not int or not 0 <= index < count:
            raise ValueError("expected a valid zero-based cell index and positive count")
        return self.inner_lo + (self.inner_hi - self.inner_lo) * Q(2*index + 1, 2*count)

    def covering_radius(self, count):
        if type(count) is not int or count < 1:
            raise ValueError("expected a positive cell count")
        return self.edge_error + (self.inner_hi - self.inner_lo) / (2*count)

    def cells(self, radius):
        """Sufficient subdivisions for this coordinate, including both true endpoints."""
        radius = exact(radius)
        if self.outer_lo == self.outer_hi and radius >= 0:
            return 1
        if radius <= 0 or 2*self.edge_error > radius:
            raise ValueError("increase endpoint precision before requesting this radius")
        return max(1, ceil((self.inner_hi - self.inner_lo) / (2*(radius - self.edge_error))))


@dataclass(frozen=True)
class StockDomain:
    active: tuple
    signs: tuple
    speed_cap: Q
    axes: dict

    def chart_at(self, indices=None, counts=None):
        """Return a stock-admissible rational chart. Unspecified axes use one midpoint."""
        indices = {} if indices is None else indices
        counts = {} if counts is None else counts
        if (set(indices) | set(counts)) - set(self.axes):
            raise ValueError("unknown native axis")
        return {key: axis.midpoint(indices.get(key, 0), counts.get(key, 1))
                for key, axis in self.axes.items()}

    def radii(self, counts):
        if set(counts) - set(self.axes):
            raise ValueError("unknown native axis")
        return {key: axis.covering_radius(counts.get(key, 1)) for key, axis in self.axes.items()}

    def grid(self, counts):
        """Yield full rational charts without materializing any axis or product."""
        radii = self.radii(counts)  # validate counts before iteration
        names = tuple(radii)
        index = {}

        def generate(level):
            if level == len(names):
                yield self.chart_at(index, counts)
                return
            name = names[level]
            for value in range(counts.get(name, 1)):
                index[name] = value
                yield from generate(level + 1)
        yield from generate(0)


def stock_domain(active=(1, 2, 3), signs=None, speed_cap=None, bits=128):
    """One signed coordinate rectangle of the stock family.

    signs is a sequence in ascending active-slot order. Enumerating all sign
    choices covers all initial rotor orientations, including phase chart seams.
    An inactive slot is a parallel N-BK7 plate. Its rotation is a gauge.
    """
    active = _stages(active)
    signs = (1,)*len(active) if signs is None else tuple(signs)
    if len(signs) != len(active) or any(type(s) is not int or s not in (-1, 1) for s in signs):
        raise ValueError("expected one wedge sign per active slot")
    if speed_cap is None:
        speed_cap = SLOW_CAP if len(active) == 2 else FAST_CAP
    speed_cap = exact(speed_cap)
    if not 0 <= speed_cap <= FAST_CAP:
        raise ValueError("stock motor cap must lie between zero and two Hz")
    # atan(v)=pi*f/20. The factor in turns is f/40.
    vlo, vhi = _tan_turns(speed_cap / 40, bits)
    tlo, thi = _tan_turns(Q(25, 360), bits)
    outer_lo, inner_lo = _tan_turns((WEDGE_DEGREES-WEDGE_TOLERANCE) / 360, bits)
    inner_hi, outer_hi = _tan_turns((WEDGE_DEGREES+WEDGE_TOLERANCE) / 360, bits)
    raxis = Axis(outer_lo, inner_lo, inner_hi, outer_hi)
    zero, phase = Axis.rational(0, 0), Axis.rational(-1, 1)
    speeds = Axis(-vhi, -vlo, vlo, vhi)
    launch = Axis(-thi, -tlo, tlo, thi)
    axes = {"tx": launch, "ty": launch, "bx": Axis.rational(-5, 5), "by": Axis.rational(-5, 5),
            "g": Axis.rational(2, 15), "d": Axis.rational(50, 200)}
    for j in (1, 2, 3):
        axes[f"n{j}"] = Axis.rational(INDEX, INDEX)
        axes[f"p{j}"] = phase if j in active else zero
        axes[f"v{j}"] = speeds if j in active else zero
        axes[f"r{j}"] = zero
        if j in active:
            axes[f"r{j}"] = raxis if signs[active.index(j)] == 1 else raxis.reflected()
    return StockDomain(active, signs, speed_cap, axes)


@dataclass(frozen=True)
class StageBounds:
    slope: Q
    q_in: Q
    q_out: Q
    entry_radius: Q
    exit_radius: Q
    tilt_factor: Q
    glass_axial: Q
    incoming_normal: Q
    incoming_upper: Q
    outgoing_normal: Q
    air_axial: Q
    kick: Q
    glass_flight_abs: Q
    air_flight_abs: Q
    glass_height_min: Q
    air_height_min: Q


@lru_cache(maxsize=4)
def _envelopes(active):
    # Keep the rational enclosure size bounded at each stage. Independent
    # lower/upper rounding directions are explicit, including the square roots.
    ctx = DyadicContext(96)
    lo = lambda a: ctx.interval(a).lower
    hi = lambda a: ctx.interval(a).upper
    sqrt = lambda a: ctx.interval(a).sqrt()
    R, beam = Q(681, 10000), Q(47, 100)
    spec = stock_domain(active)
    if max(spec.axes[f"r{j}"].outer_hi for j in active) > R or spec.axes["tx"].outer_hi > beam:
        raise ArithmeticError("the stock chart does not fit the optical majorant")
    q = sqrt(2*beam**2/(1+2*beam**2)).upper
    entry = sqrt(2*(5+6*beam)**2).upper
    n2, contrast = INDEX**2, INDEX**2 - 1
    result = []
    for j in (1, 2, 3):
        r = R if j in active else Q(0)
        h = sqrt(n2 - q**2).lower
        incoming = lo(h-r*q)
        outgoing = sqrt(incoming**2-(1+r**2)*contrast).lower
        if min(incoming, outgoing) <= 0:
            raise ArithmeticError("refraction branch unproved")
        kick = hi(contrast/(incoming+outgoing))
        next_q = hi(q+r*kick)
        if h <= kick or next_q >= 1:
            raise ArithmeticError("forward exit unproved")
        # Snell's unit-vector identity yields a tighter positive axial margin.
        axial = max(lo(h-kick), sqrt(1-next_q**2).lower)
        glass = hi((3+r*entry)/incoming)
        exit_radius = hi(entry+glass*q)
        gap_low, gap_high = (50, 200) if j == 3 else (2, 15)
        air = hi((gap_high+r*exit_radius)/axial)
        result.append(StageBounds(r, q, next_q, entry, exit_radius, sqrt(1+r**2).upper, h, incoming, hi(INDEX+r*q),
                                  outgoing, axial, kick, glass, air, lo(3-r*entry),
                                  lo(gap_low-r*exit_radius)))
        entry, q = hi(exit_radius+air*next_q), next_q
    if min(min(s.glass_height_min, s.air_height_min) for s in result) <= 0:
        raise ArithmeticError("this radius envelope cannot certify every traversal")
    return tuple(result)


def stage_bounds(active=(1, 2, 3)):
    """Bounds hold for every permitted phase, even independent phases at each sample."""
    return _envelopes(_stages(active))


@dataclass(frozen=True)
class Variation:
    screen: Q
    glass_height: tuple
    air_height: tuple
    # Difference of distances to the physical face center; exit uses the
    # three-dimensional metric of the tilted plane.
    entrance_radius: tuple
    exit_radius: tuple


@dataclass(frozen=True)
class Interiorization:
    fraction: Q
    measurement_slack: Q
    aperture_slack: Q
    reference_radius_upper: Q
    reference_screen_displacement_upper: Q


def reference_geometry(chart):
    """All-phase strictly clear geometry at unchanged stock optics."""
    return {"bx":-6*exact(chart["tx"]), "by":-6*exact(chart["ty"]), "g":Q(2), "d":Q(50)}


def interiorize(slack, active=(1,2,3), aperture_radius=APERTURE_RADIUS):
    """A positive measurement margin alone gives a nearby aperture-interior scanner.

    Mix the original geometry with reference_geometry at the returned fraction.
    All face vectors (including the slanted-face axial coordinate) and every
    screen hit are affine along that line since directions remain unchanged.
    """
    slack, radius = exact(slack), exact(aperture_radius)
    if slack <= 0:
        raise ValueError("positive measurement slack is required")
    stages = stage_bounds(active)
    entry, face = Q(0), Q(0)
    for s in stages:
        glass = (3+s.slope*entry)/s.incoming_normal
        e = entry+s.q_in*glass
        face = max(face,entry,s.tilt_factor*e)
        entry = e+(2+s.slope*e)*s.q_out/s.air_axial
    if face >= radius:
        raise ValueError("the supplied aperture lacks a proven reference margin")
    # |b-b_ref| per axis <=5+6*0.47 <8; 13 and 150 are full gap/d ranges.
    displacement = forward_modulus(0, {"bx":8,"by":8,"g":13,"d":150}, active).screen
    theta = min(Q(1),slack/(2*displacement))
    return Interiorization(theta,slack-theta*displacement,theta*(radius-face),face,displacement)


def stock_cover(domain, abs_time, measurement_slack, *, profile_geometry=False):
    """A certified net size for positive measurement slack and closed sampled apertures."""
    transfer = interiorize(measurement_slack,domain.active)
    return cover_counts(domain,abs_time,transfer.measurement_slack,profile_geometry=profile_geometry,
                        aperture_slack=transfer.aperture_slack)


@lru_cache(maxsize=16)
def screen_speed_bound(active, cap):
    """Uniform coordinate speed in mm/s, across all phases and stock geometry.

    At fixed optics |u_j(t+h)-u_j(t)| <= R_j*2*pi*cap*|h|. Insert this
    directly into the same forward difference recursion, represented by its
    2*delta_p angle slot. This chord estimate also applies across chart seams.
    """
    cap = exact(cap)
    if not 0 <= cap <= FAST_CAP:
        raise ValueError("expected a speed cap between zero and two hertz")
    return forward_modulus(0,{f"p{j}":Q(22,7)*cap for j in active},active,linear=True).screen


def forward_modulus(abs_time, radii, active=(1, 2, 3), *, linear=False):
    """Bound componentwise screen error for two charts on one stock branch.

    radii bounds absolute parameter differences. Missing axes have difference
    zero. The fixed glass index is never an unknown. abs_time is a nonnegative
    bound for |t| measured from the common stated phase origin. linear=True
    omits the chord-diameter cap and gives a nonnegative linear majorant.
    """
    active = _stages(active)
    time = exact(abs_time)
    if time < 0 or set(radii) - _NATIVE:
        raise ValueError("invalid time extent or parameter name")
    delta = {name: exact(v) for name, v in radii.items()}
    if any(v < 0 for v in delta.values()) or any(delta.get(f"n{j}", 0) for j in (1, 2, 3)):
        raise ValueError("expected nonnegative differences and a fixed glass index")
    d = lambda key: delta.get(key, Q(0))
    dq = d("tx")+d("ty")  # normalized launch map has Euclidean Lipschitz constant 1
    dx = d("bx")+d("by")+6*dq
    glasses, airs, entrances, exits = [], [], [], []
    contrast = INDEX**2-1
    for j, s in enumerate(stage_bounds(active), 1):
        dr = d(f"r{j}") if j in active else Q(0)
        # Native phase = 2 atan(p) + 40 t atan(v); chord length is <= angle.
        angle = 2*d(f"p{j}")+40*time*d(f"v{j}")
        du = dr+s.slope*(angle if linear else min(2, angle))
        dh = s.q_in*dq/s.glass_axial
        dp = dh+s.slope*dq+s.q_in*du
        ddisc = 2*s.incoming_upper*dp+2*contrast*s.slope*dr
        dout = ddisc/(2*s.outgoing_normal)
        dk = s.kick*(dp+dout)/(s.incoming_normal+s.outgoing_normal)
        dq_new = dq+s.slope*dk+s.kick*du
        dz = s.q_out*dq_new/s.air_axial
        glass_height = s.slope*dx+s.entry_radius*du
        dl = (glass_height+s.glass_flight_abs*dp)/s.incoming_normal
        de = dx+s.glass_flight_abs*dq+s.q_in*dl
        entrances.append(dx)
        # Exit face coordinate is (e,u·e). Changing e at fixed u costs at
        # most sqrt(1+|u|²)*de; changing u at fixed e costs |e|*du.
        exits.append(s.tilt_factor*de+s.exit_radius*du)
        air_height = d("d" if j==3 else "g")+s.slope*de+s.exit_radius*du
        da = (air_height+s.air_flight_abs*dz)/s.air_axial
        dx = de+s.air_flight_abs*dq_new+s.q_out*da
        dq = dq_new
        glasses.append(glass_height)
        airs.append(air_height)
    return Variation(dx, tuple(glasses), tuple(airs), tuple(entrances), tuple(exits))


def cover_counts(domain, abs_time, slack, *, profile_geometry=False, aperture_slack=None):
    """Sufficient grid for a witness with positive coordinate slack.

    At each unprofiled center the maximum discrepancy is <= slack/2.
    A positive aperture_slack requests radius error <= aperture_slack/2
    at all six faces as well. If profile_geometry=True a solver must fit the four geometry coordinates
    at the selected optical center. The returned bound compares at equal
    geometry. Increase stock_domain(bits=...) if angular endpoint precision
    prevents the requested resolution.
    """
    slack = exact(slack)
    if slack <= 0:
        raise ValueError("the cover bound requires positive measurement slack")
    live = [key for key, axis in domain.axes.items()
            if axis.outer_hi > axis.outer_lo and (not profile_geometry or key not in GEOMETRY)]
    time = exact(abs_time)
    if time < 0:
        raise ValueError("expected nonnegative time extent")
    if aperture_slack is not None:
        aperture_slack = exact(aperture_slack)
        if aperture_slack <= 0:
            raise ValueError("aperture clearance must be positive for this net")
    counts = {}
    for k in live:
        column = forward_modulus(time, {k: 1}, domain.active, linear=True)
        weight = column.screen/slack
        if aperture_slack is not None:
            weight = max(weight, max(*column.entrance_radius, *column.exit_radius)/aperture_slack)
        counts[k] = domain.axes[k].cells(1/(2*len(live)*weight)) if weight else 1
    radius = {k: domain.axes[k].covering_radius(counts[k]) for k in live}
    proof = forward_modulus(time, radius, domain.active)
    if (proof.screen > slack/2 or aperture_slack is not None
            and max(*proof.entrance_radius, *proof.exit_radius) > aperture_slack/2):
        raise ArithmeticError("computed grid failed its exact joint coverage check")
    return counts, prod(counts.values()), proof.screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=int, nargs="+", default=[1,2,3])
    parser.add_argument("--time", type=Q, default=Q(120), help="maximum absolute timestamp, seconds")
    parser.add_argument("--slack", type=Q, default=Q(1,100), help="positive measurement margin, mm")
    parser.add_argument("--aperture-slack", type=Q, help="optional face-center radius margin, mm")
    parser.add_argument("--bits", type=int, default=128, help="precision for true endpoint brackets")
    parser.add_argument("--profile-geometry", action="store_true", help="assume a complete fixed-optics geometry solve")
    args = parser.parse_args()
    domain = stock_domain(args.active, bits=args.bits)
    stages = stage_bounds(domain.active)
    counts, total, error = cover_counts(domain, args.time, args.slack,
                                        profile_geometry=args.profile_geometry,
                                        aperture_slack=args.aperture_slack)
    # Use rational, downward-rounded floors per stage, and an upward-rounded
    # residual bound, so these shorter displayed numbers keep their proof signs.
    def floor4(z):
        return str(Q((10000*z)//1,10000))
    print(json.dumps({
        "active_slots":domain.active, "speed_cap_hz":str(domain.speed_cap),
        "minima_by_stage":{name:[floor4(getattr(s,name)) for s in stages] for name in
                           ("glass_axial","incoming_normal","outgoing_normal","air_axial",
                            "glass_height_min","air_height_min")},
        "time_extent_s":str(args.time), "assumed_measurement_slack_mm":str(args.slack),
        "cells_per_axis":counts, "cells_per_signed_rectangle":total,
        "joint_screen_error_upper_mm":str(Q(ceil(10**12*error),10**12)),
    }, indent=2))


if __name__ == "__main__":
    main()
