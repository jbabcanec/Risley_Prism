"""Exact single-cadence clock covers and a positive-margin stock witness search.

Hertz and turns are rational here. The full-turn stock model permits an
arbitrary phase epoch. Every published witness uses the existing point verifier.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, product
from math import ceil, floor, gcd, lcm, prod
from pathlib import Path
import sys

STOCK_DIR = Path(__file__).resolve().parents[1] / "yes_guarantee_2026_11_18"
sys.path.insert(0, str(STOCK_DIR))
import range_bound as bounds

exact = bounds.exact


def alias_period(times):
    """Smallest positive Hz shift preserving one rotor at all rows, after rephasing.

    None means the schedule contains at most one distinct time; then every
    speed can give the same orientations by an appropriate initial phase.
    """
    unique = sorted(set(map(exact, times)))
    if len(unique) < 2:
        return None
    offsets = [t-unique[0] for t in unique[1:]]
    denominator = lcm(*(t.denominator for t in offsets))
    common = gcd(*(int(t*denominator) for t in offsets))
    return Q(denominator, common)


@dataclass(frozen=True)
class Cadence:
    origin: Q
    period: Q
    indices: tuple
    offsets: tuple
    max_index: int
    max_offset: Q
    time_radius: Q


def decompose(times, period=None):
    """Write t=origin+m*period+e exactly, centering the m and e ranges."""
    times = tuple(map(exact, times))
    unique = sorted(set(times))
    if period is None:
        period = (unique[-1]-unique[0])/(len(unique)-1) if len(unique)>1 else Q(1)
    period = exact(period)
    if period <= 0:
        raise ValueError("the cadence period must be positive")
    anchor = min(times, default=Q(0))
    indices = [round((t-anchor)/period) for t in times]
    offsets = [t-anchor-m*period for t,m in zip(times,indices)]
    mid_index = (min(indices)+max(indices))//2 if indices else 0
    mid_offset = (min(offsets)+max(offsets))/2 if offsets else Q(0)
    origin = anchor + mid_index*period + mid_offset
    indices = tuple(m-mid_index for m in indices)
    offsets = tuple(e-mid_offset for e in offsets)
    return Cadence(origin,period,indices,offsets,max(map(abs,indices),default=0),
                   max(map(abs,offsets),default=Q(0)),max((abs(t-origin) for t in times),default=Q(0)))


def cell_frequency(period, turns, hertz):
    """Exact representative of a closed lifted cell, or None if physically empty.

    The cell is u0 <= H*f - k <= u1 and f0 <= f <= f1 for some integer k.
    The calculation has no loop over k, including when the cell contains
    arbitrarily many wraps.
    """
    H = exact(period)
    u0,u1 = map(exact,turns)
    f0,f1 = map(exact,hertz)
    if H <= 0 or not 0 <= u0 <= u1 <= 1 or f0 > f1:
        raise ValueError("invalid period, phase cell or rate cell")
    k0,k1 = ceil(H*f0-u1),floor(H*f1-u0)
    if k0 > k1:
        return None
    k = max(k0,min(k1,round((H*(f0+f1)-u0-u1)/2)))
    lo,hi = max(f0,(k+u0)/H),min(f1,(k+u1)/H)
    return (lo+hi)/2


def project_lift(clock, coarse_turns, residual_hz, cap):
    """Closest in-cap physical rate with the proposed coarse phase, and error in turns.

    None means that the given exact coarse phase has no in-cap lift.
    The error is relative to the proposed independent coordinates, before
    native-chart rounding. The screen still requires an optical replay.
    """
    u,f,F = exact(coarse_turns)%1,exact(residual_hz),exact(cap)
    if F < 0:
        raise ValueError("negative motor cap")
    lo,hi = ceil(-clock.period*F-u),floor(clock.period*F-u)
    if lo > hi:
        return None
    k = max(lo,min(hi,round(clock.period*f-u)))
    physical = (u+k)/clock.period
    residual = ((physical-f)*e for e in clock.offsets)
    radius = max((abs(v-round(v)) for v in residual),default=Q(0))
    return physical,radius


def _interval(lo,hi,index,n):
    width = (hi-lo)/n
    return lo+index*width,lo+(index+1)*width


@dataclass(frozen=True)
class SpeedCover:
    clock: Cadence
    cap: Q
    turns: Q
    direct_count: int
    coarse_count: int
    residual_count: int

    @property
    def uses_lift(self):
        return self.coarse_count*self.residual_count < self.direct_count

    @property
    def cell_count(self):
        return min(self.direct_count,self.coarse_count*self.residual_count)

    def frequency_at(self, i, j=0):
        if self.uses_lift:
            if not 0 <= i < self.coarse_count or not 0 <= j < self.residual_count:
                raise IndexError("invalid lifted speed cell")
            return cell_frequency(self.clock.period,_interval(Q(0),Q(1),i,self.coarse_count),
                                  _interval(-self.cap,self.cap,j,self.residual_count))
        if not 0 <= i < self.direct_count or j != 0:
            raise IndexError("invalid direct speed cell")
        lo,hi = _interval(-self.cap,self.cap,i,self.direct_count)
        return (lo+hi)/2

    def centers(self):
        if self.uses_lift:
            for i in range(self.coarse_count):
                for j in range(self.residual_count):
                    center = self.frequency_at(i,j)
                    if center is not None:
                        yield center
        else:
            for i in range(self.direct_count):
                yield self.frequency_at(i)

    def representative(self, f):
        """Representative in the cell containing rational f, without walking the net."""
        f = exact(f)
        if abs(f) > self.cap:
            raise ValueError("rate outside the cover")
        t = (f+self.cap)/(2*self.cap) if self.cap else Q(0)
        if self.uses_lift:
            i = floor((self.clock.period*f % 1)*self.coarse_count)
            j = min(self.residual_count-1,floor(t*self.residual_count))
            return self.frequency_at(i,j)
        return self.frequency_at(min(self.direct_count-1,floor(t*self.direct_count)))


def speed_cover(clock, cap, turns):
    """Finite exact rate net covering every row to the specified number of turns."""
    F,eta = exact(cap),exact(turns)
    if F < 0 or eta <= 0:
        raise ValueError("expected a nonnegative cap and positive phase tolerance")
    direct = max(1,ceil(F*clock.time_radius/eta))
    # A representative in a cut rectangle can be at either edge of its cell.
    share = 2 if clock.max_index and F*clock.max_offset else 1
    coarse = max(1,ceil(share*clock.max_index/eta))
    residual = max(1,ceil(share*2*F*clock.max_offset/eta))
    return SpeedCover(clock,F,eta,direct,coarse,residual)


def native_center(hertz, time_radius, turn_error):
    """Rational native v inside its motor cap, with bounded phase rounding error."""
    f,T,eta = map(exact,(hertz,time_radius,turn_error))
    if abs(f) > bounds.FAST_CAP or T < 0 or eta <= 0:
        raise ValueError("invalid stock rate, time or turn error")
    if f == 0 or not T:
        return Q(0)
    bits = 64
    while True:
        lo,hi = bounds._tan_turns(abs(f)/40,bits)
        lo = max(Q(0),lo)
        if (hi-lo)*T*20 <= 3*eta:
            return lo if f > 0 else -lo
        bits *= 2


def _phase_at_zero(initial, winding, budget):
    """Rephase one rational signed Cayley orientation by an exact number of turns."""
    p,sign = initial
    winding %= 1
    if not winding:
        return p,sign
    cosine,sine = sign*(1-p*p)/(1+p*p),sign*2*p/(1+p*p)
    bits = 64
    while True:
        sine_shift,cosine_shift = bounds.DyadicContext(bits).sincos_turns(winding)
        x = cosine_shift*cosine-sine_shift*sine
        y = cosine_shift*sine+sine_shift*cosine
        new_sign = 1 if x.midpoint>=0 else -1
        denominator = 1+new_sign*x
        if denominator.lower>0:
            half = new_sign*y/denominator
            point = max(Q(-1),min(Q(1),half.midpoint))
            # Even if cos=0 lies in the enclosure, clamping to the chosen
            # signed half-circle costs at most the certified chart error.
            if max(point-half.lower,half.upper-point) <= 3*budget:
                return point,new_sign
        bits *= 2


def native_chart_at_zero(point, slots, rates, epoch, time_radius, cap, turn_error=Q(1,2**80)):
    """Realize exact rates and rotate a stock proposal from its fit epoch to zero.

    Slots/rate keys are zero-based. time_radius bounds the absolute input
    times relative to scanner zero. The phase error at any such row, relative
    to the native representation of the fitted orientation at epoch, is at
    most turn_error. Optics and geometry still require a full physical replay.
    """
    import full_phase_proposals as bench
    epoch,time_radius,cap,turn_error = map(exact,(epoch,time_radius,cap,turn_error))
    slots = tuple(slots)
    if set(rates) != set(slots) or time_radius < 0 or turn_error <= 0:
        raise ValueError("supply one exact speed per active slot and a positive turn budget")
    stage_cap = bounds.SLOW_CAP if len(slots)==2 else bounds.FAST_CAP
    if not 0 <= cap <= stage_cap:
        raise ValueError("speed cap outside the selected stock profile")
    at_epoch = point.copy()
    at_epoch[:3] = 0
    chart = bench._chart(at_epoch,slots,0,cap)
    for j in slots:
        f = exact(rates[j])
        if abs(f)>cap:
            raise ValueError("rate outside the selected stock cap")
        r,p,v = (f"{key}{j+1}" for key in "rpv")
        sign = 1 if chart[r]>0 else -1
        chart[p],sign = _phase_at_zero((chart[p],sign),-epoch*f,turn_error/2)
        chart[r] = sign*abs(chart[r])
        chart[v] = native_center(f,time_radius,turn_error/2)
    return chart


def stock_projection(clock, lifted, cap, rounding_turns):
    """Snap independently fitted (coarse turns, residual Hz) for each active slot.

    Return native speeds and a global bound for the change of the screen and
    face radii from the virtual lifted scanner at unchanged phase/geometry.
    Supplying a lift outside the speed cap may increase that displacement.
    Return None if a coarse phase has no physical lift within the chosen cap.
    """
    cap,rounding_turns = map(exact,(cap,rounding_turns))
    active = bounds._stages(lifted)
    stage_cap = bounds.SLOW_CAP if len(active)==2 else bounds.FAST_CAP
    if not 0 <= cap <= stage_cap or rounding_turns <= 0:
        raise ValueError("invalid stock speed cap or rounding tolerance")
    native,radii = {},{}
    for j in active:
        projection = project_lift(clock,*lifted[j],cap)
        if projection is None:
            return None
        f,error = projection
        native[f"v{j}"] = native_center(f,clock.time_radius,rounding_turns)
        # The rowwise chord bound only needs radius*2*pi*(turn difference).
        radii[f"p{j}"] = Q(22,7)*(error+rounding_turns)
    return native,bounds.forward_modulus(0,radii,active)


def _face(variation):
    return max(*variation.entrance_radius,*variation.exit_radius)


@dataclass(frozen=True)
class OpticalCover:
    domain: bounds.StockDomain
    shape_counts: dict
    speed: SpeedCover
    turn_budget: Q
    transfer: bounds.Interiorization

    @property
    def maximum_centers(self):
        return prod(self.shape_counts.values()) * self.speed.cell_count**len(self.domain.active)

    def centers(self):
        # Rebuild the iterator at each nesting level. itertools.product caches
        # all inputs in memory and is unusable on a large mathematical net.
        def rates(chart,slots):
            if not slots:
                yield chart
                return
            j,*tail = slots
            for f in self.speed.centers():
                v = native_center(f,self.speed.clock.time_radius,self.turn_budget/2)
                yield from rates(chart | {f"v{j}":v},tail)
        for chart in self.domain.grid(self.shape_counts):
            yield from rates(chart,self.domain.active)


def stock_plan(clock, active, signs, screen_slack):
    """Positive-margin stock cover for one placement and one signed phase chart."""
    active = tuple(active)
    F = bounds.SLOW_CAP if len(active)==2 else bounds.FAST_CAP
    trans = bounds.interiorize(screen_slack,active)
    h,a = trans.measurement_slack,trans.aperture_slack
    # |angle difference| <= 2*pi*eta across every rotor at each exposure.
    # forward_modulus uses 2*delta_p as an upper bound on that angle.
    cell = bounds.forward_modulus(0,{f"p{j}":Q(22,7) for j in active},active,linear=True)
    phase_budget = min(h/(4*cell.screen),a/(4*_face(cell)))
    speed = speed_cover(clock,F,phase_budget/2)
    shape = ["tx","ty",*(f"{label}{j}" for j in active for label in ("p","r"))]
    radii = {}
    for name in shape:
        movement = bounds.forward_modulus(0,{name:Q(1)},active,linear=True)
        weight = max(movement.screen/h,_face(movement)/a)
        radii[name] = 1/(4*len(shape)*weight)
    bits = 96
    while True:
        domain = bounds.stock_domain(active,signs,F,bits)
        if all(2*domain.axes[k].edge_error <= radius for k,radius in radii.items()):
            break
        bits *= 2
    counts = {k:domain.axes[k].cells(radius) for k,radius in radii.items()}
    actual = {k:domain.axes[k].covering_radius(n) for k,n in counts.items()}
    for j in active:
        actual[f"p{j}"] += Q(22,7)*phase_budget
    cover_error = bounds.forward_modulus(0,actual,active)
    if cover_error.screen > h/2 or _face(cover_error)>a/2:
        raise ArithmeticError("the stock net failed its joint screen and aperture budget")
    return OpticalCover(domain,counts,speed,phase_budget,trans)


def _plans(clock, count, slack):
    for active in combinations((1,2,3),count):
        for signs in product((1,-1),repeat=count):
            yield stock_plan(clock,active,signs,slack)


def cover_report(times,profile,screen_slack,period=None):
    """Exact upper counts before discarding empty cells or applying optical pruning."""
    import stock
    times = tuple(map(exact,times))
    clock = decompose(times,period)
    k,_ = stock.PROFILES[profile]
    plans = list(_plans(clock,k,screen_slack))
    by_slots = []
    for plan in plans[::2**k]:
        s = plan.speed
        by_slots.append({"active_slots":list(plan.domain.active),"speed_net":"lifted" if s.uses_lift else "direct",
                         "direct_cells_per_rotor":str(s.direct_count),
                         "lifted_rectangles_per_rotor":str(s.coarse_count*s.residual_count),
                         "shape_and_speed_cells_per_sign":str(plan.maximum_centers)})
    aliases = alias_period(times)
    return {"profile":profile,"margin_mm":str(screen_slack),"clock_period_s":str(clock.period),
            "phase_origin_s":str(clock.origin),"max_abs_cadence_index":clock.max_index,
            "max_abs_time_residual_s":str(clock.max_offset),
            "exact_rotor_alias_period_hz":str(aliases) if aliases is not None else None,
            "signed_placements":len(plans),"placements":by_slots,
            "grid_points_before_pruning":str(sum(p.maximum_centers for p in plans))}


def _branches(plan, times, pairs, eps, profile):
    """Optical block exclusion in lifted coordinates; each yield accounts for one node."""
    import stock
    from stock_search import fit_at, margin_geometry, geometry
    speed = plan.speed
    clock = speed.clock
    counts = dict(plan.shape_counts)
    angular_size = {}
    for j in plan.domain.active:
        # tuple keys identify geometry-independent clock axes
        if speed.uses_lift:
            counts[j,"u"] = speed.coarse_count
            angular_size[j,"u"] = Q(clock.max_index)
            counts[j,"f"] = speed.residual_count
            angular_size[j,"f"] = 2*speed.cap*clock.max_offset
        else:
            counts[j,"f"] = speed.direct_count
            angular_size[j,"f"] = 2*speed.cap*clock.time_radius
    weights = {k:bounds.forward_modulus(0,{k:1},plan.domain.active,linear=True).screen
               for k in plan.shape_counts}
    for key,width in angular_size.items():
        j,_ = key
        weights[key] = bounds.forward_modulus(0,{f"p{j}":Q(22,7)*width},plan.domain.active,linear=True).screen
    stack = [{k:(0,n-1) for k,n in counts.items()}]
    while stack:
        block = stack.pop()
        indices = {k:sum(block[k])//2 for k in plan.shape_counts}
        center = plan.domain.chart_at(indices,plan.shape_counts)
        radii = {}
        contributions = {}
        for k in plan.shape_counts:
            lo,hi = block[k]
            axis = plan.domain.axes[k]
            radius = max(center[k]-axis.midpoint(lo,counts[k]),axis.midpoint(hi,counts[k])-center[k])
            radii[k] = radius
            contributions[k] = weights[k]*radius
        exists = True
        for j in plan.domain.active:
            fk = j,"f"
            i0,i1 = block[fk]
            f0 = _interval(-speed.cap,speed.cap,i0,counts[fk])[0]
            f1 = _interval(-speed.cap,speed.cap,i1,counts[fk])[1]
            radius = clock.time_radius*(f1-f0)
            whole_cell = i0 == i1
            if speed.uses_lift:
                uk = j,"u"
                a,b = block[uk]
                u0,u1 = Q(a,counts[uk]),Q(b+1,counts[uk])
                f = cell_frequency(clock.period,(u0,u1),(f0,f1))
                if f is None:
                    exists = False
                    break
                radius = min(radius,clock.max_index*(u1-u0)+clock.max_offset*(f1-f0))
                whole_cell &= a == b
                contributions[uk] = weights[uk]*Q(b-a+1,counts[uk])
            else:
                f = (f0+f1)/2
            contributions[fk] = weights[fk]*Q(i1-i0+1,counts[fk])
            center[f"v{j}"] = native_center(f,clock.time_radius,plan.turn_budget/2)
            # Compare each represented leaf to this node at equal geometry.
            # A nontrivial interval includes rounding both Hertz centers to native v.
            if not whole_cell:
                radii[f"p{j}"] += Q(22,7)*min(Q(1,2),radius+plan.turn_budget)
        result = None
        if exists:
            error = bounds.forward_modulus(0,radii,plan.domain.active).screen
            if geometry.outer_geometry_possible(times,pairs,eps+error,center):
                result = fit_at(times,pairs,eps,profile,center)
                splits = [k for k,(lo,hi) in block.items() if lo<hi]
                if not result and splits:
                    split = max(splits,key=contributions.__getitem__)
                    lo,hi = block[split]
                    mid = (lo+hi)//2
                    stack.extend((block | {split:(mid+1,hi)},block | {split:(lo,mid)}))
                elif not result:
                    fitted = margin_geometry(times,pairs,eps,center,plan.transfer.measurement_slack/2,
                                             plan.transfer.aperture_slack/2)
                    if fitted:
                        bits = 64
                        while not result:
                            result = stock.stock_result(times,pairs,eps,fitted,profile,bits=bits,exact_contact=False)
                            bits *= 2
        yield result
        if result:
            return


def cover_witness(times,pairs,eps,profile,screen_slack,*,period=None,max_nodes=None):
    """Finite on a positive-margin promise; return (receipt or None, visited centers)."""
    import stock
    times,pairs,eps = stock.public.normalize(times,pairs,eps)
    screen_slack = exact(screen_slack)
    if not 0 < screen_slack <= eps:
        raise ValueError("expected a positive promised margin no larger than epsilon")
    if max_nodes is not None and (type(max_nodes) is not int or max_nodes < 0):
        raise ValueError("invalid node budget")
    count,_ = stock.PROFILES[profile]
    clock = decompose(times,period)
    local = tuple(t-clock.origin for t in times)
    visits = 0
    from collections import deque
    branches = deque(_branches(plan,local,pairs,eps,profile) for plan in _plans(clock,count,screen_slack))
    while branches and (max_nodes is None or visits < max_nodes):
        branch = branches.popleft()
        try:
            result = next(branch)
        except StopIteration:
            continue
        visits += 1
        if result:
            return stock.at_origin(times,pairs,eps,profile,clock.origin,result),visits
        branches.append(branch)
    return None,visits
