"""A full-prior time-series separation inequality for the original 200-spot clock.

The rotation rate and phase vary continuously. Only the support function
of one freely modulated rotor is gridded, with a proved interpolation bound.
All arrays in the checker are integers. NumPy optionally speeds up their sums.
"""

from fractions import Fraction as Q
from functools import lru_cache
from timed_trace import DyadicContext, rotation
from oscillation import full_prior_projection_upper, sqrt_upper

PI_UP = Q(22,7)
SCALE = 1 << 22
TICK_SCALE = 1 << 20
CLOCK = tuple(Q(k,20) for k in range(200))


@lru_cache(maxsize=4)
def trig_table(size):
    # Successive positive half angles from pi/2. Every exact unit-vector
    # entry is enclosed before outward quantization to the scoring grid.
    ctx = DyadicContext(90)
    c,s = ctx.interval(0),ctx.interval(1)
    for _ in range(size.bit_length()-3):
        c = ((1+c)/2).sqrt()
        s = s/(2*c)
    z = ctx.interval(1),ctx.interval(0)
    table = []
    for _ in range(size):
        table.append(tuple(((v.lo*SCALE)//ctx.scale, -((-v.hi*SCALE)//ctx.scale)) for v in z))
        z = rotation(z,(c,s))
    return table


@lru_cache(maxsize=24)
def support_grid(rows, size, phases):
    table = trig_table(size)
    values = {}
    for _,x,y in rows:
        if (x,y) not in values:
            values[x,y] = [x*c[int(x>=0)]+y*s[int(y>=0)] for c,s in table]
    # Include both endpoints of every speed cell meeting [-7/40,7/40] turns/sample.
    last = (7*size+39)//40
    steps = range(-last,last+1)
    offsets = range(0,size,size//phases)
    encoded_ticks = []
    angular_errors = []
    for t,x,y in rows:
        integer = round(t)
        distance = abs(t-integer)
        if 2*last*distance <= 1:
            encoded_ticks.append((integer % size,1,x,y))
            angular_errors.append(2*PI_UP*last*distance/size)
        else:
            tick = round(t*TICK_SCALE) % (size*TICK_SCALE)
            encoded_ticks.append((tick,TICK_SCALE,x,y))
            angular_errors.append(PI_UP/size+PI_UP*last/(size*TICK_SCALE))
    tick_error = sum(r*sqrt_upper(Q(x*x+y*y)) for r,(_,x,y) in zip(angular_errors,rows))
    try:
        import numpy as np
    except ImportError:
        cone = fundamental = inner_cone = inner_signed = 0
        for g in steps:
            shifted = [(((2*g*t+d)//(2*d)) % size,values[x,y]) for t,d,x,y in encoded_ticks]
            for p in offsets:
                terms = [v[(k+p) % size] for k,v in shifted]
                h,d = sum(max(0,n) for n in terms),sum(terms)
                cone, fundamental = max(cone,h), max(fundamental,d)
                if 40*abs(g) <= 7*size:
                    inner_cone,inner_signed = max(inner_cone,h),max(inner_signed,d)
        return cone, fundamental, tick_error, inner_cone, inner_signed
    grid = np.arange(-last,last+1,dtype=np.int64)[:,None]
    phase = np.arange(0,size,size//phases,dtype=np.int64)[None,:]
    tables = {u:np.asarray(v,dtype=np.int64) for u,v in values.items()}
    total = np.zeros((len(steps),phases),dtype=np.int64)
    signed = np.zeros_like(total)
    # The caller bounds the sum of absolute components times SCALE before
    # conversion to int64. Reduce exact clock indices before array arithmetic.
    for tick,den,x,y in encoded_ticks:
        indices = grid*tick if den == 1 else (2*grid*tick+den)//(2*den)
        contribution = tables[x,y][(indices+phase) & (size-1)]
        total += np.maximum(contribution,0)
        signed += contribution
    interior = (40*np.abs(grid[:,0]) <= 7*size)
    return int(total.max()), int(signed.max()), tick_error, int(total[interior].max()), int(signed[interior].max())


def bounds(times,pairs,eps,rows,size,phases):
    if (len(times) != 200 or type(size) is not int or type(phases) is not int
            or size not in (512,1024,2048,4096)
            or phases not in (16,32,64) or size % phases or not 1 <= len(rows) <= len(times)):
        return None
    if any(len(row)!=3 or any(type(v) is not int for v in row) for row in rows):
        return None
    indices = [k for k,_,_ in rows]
    if sorted(set(indices)) != indices or indices[0]<0 or indices[-1]>=len(pairs):
        return None
    if sum(x for _,x,_ in rows) or sum(y for _,_,y in rows):
        return None
    mass = sum(abs(x)+abs(y) for _,x,y in rows)
    if not 0 < mass*SCALE < 2**60:
        return None
    measured = Q(0)
    radii, chords = [], []
    for k,x,y in rows:
        a,b = pairs[k]
        linear = x*a+y*b-eps*(abs(x)+abs(y))
        if linear < 5*(abs(x)+abs(y)):
            return None
        measured += linear
        radii.append((abs(a)+eps)**2+(abs(b)+eps)**2)
        chords.append(max(abs(a),abs(b))-eps-5)
    norms = [sqrt_upper(Q(x*x+y*y)) for _,x,y in rows]
    # Remove one common phase before frequency interpolation. A shift of the
    # entire sampling schedule has no cost for this unrestricted phase bound.
    ticks = [20*(times[i]-times[indices[0]]) for i in indices]
    center = round(sum(n*t for n,t in zip(norms,ticks))/sum(norms))
    elapsed = [Q(t-center) for t in ticks]
    samples = tuple((t,x,y) for t,(_,x,y) in zip(elapsed,rows))
    grid,signed,tick_rounding,inner_cone,inner_signed = support_grid(samples,size,phases)
    phase_cos_lower = 1-(PI_UP/phases)**2/2
    remainder = PI_UP**2*sum(n*t*t for n,t in zip(norms,elapsed))/(2*size**2)
    modulation = (Q(grid,SCALE)+tick_rounding)/phase_cos_lower+remainder
    fundamental = (Q(signed,SCALE)+tick_rounding)/phase_cos_lower+remainder
    upper = full_prior_projection_upper(max(radii),min(chords),modulation,fundamental)
    # A sampled maximum also lower-bounds the true supremum once all upward
    # table and time-quantization errors are subtracted. This identifies
    # covectors for which even exact spectral supports could not separate.
    table_width = max(hi-lo for pair in trig_table(size) for lo,hi in pair)
    overcount = Q(table_width*mass,SCALE)+tick_rounding
    support_floor = full_prior_projection_upper(max(radii),min(chords),
                                                max(0,Q(inner_cone,SCALE)-overcount),
                                                max(0,Q(inner_signed,SCALE)-overcount))
    return measured,upper,{"rotor_support_upper":str(modulation), "fundamental_upper":str(fundamental),
                           "required_support_lower":str(measured), "scanner_support_upper":str(upper)},support_floor


def checked(times,pairs,eps,rows,size,phases):
    result = bounds(times,pairs,eps,rows,size,phases)
    if result is None or result[0] <= result[1]:
        return None
    return {"kind":"modulated_rotor_support_v1", "rows":[list(r) for r in rows],
            "frequency_grid":size, "phase_grid":phases, **result[2]}


def balanced_rows(pairs,eps,axes):
    buckets = {(j,s):[] for j in (0,1) for s in (-1,1)}
    for k,(a,b) in enumerate(pairs):
        choices = [(dx*a+dy*b,dx,dy) for dx,dy in axes]
        j = max(range(2),key=lambda i:abs(choices[i][0]))
        val,x,y = choices[j]
        sign = 1 if val >= 0 else -1
        if abs(val) > (5+eps)*(abs(x)+abs(y)):
            buckets[j,sign].append((abs(val), k, sign*x, sign*y))
    for bucket in buckets.values():
        bucket.sort(reverse=True)
    for fraction in (Q(1),Q(1,2)):
        rows = []
        for j in (0,1):
            take = int(fraction*min(len(buckets[j,-1]),len(buckets[j,1])))
            for sign in (-1,1):
                rows.extend((k,x,y) for _,k,x,y in buckets[j,sign][:take])
        if rows:
            yield sorted(rows)


def probes(pairs,eps):
    for axes in (((1,0),(0,1)),((1,1),(-1,1))):
        yield from balanced_rows(pairs,eps,axes)
    # Preserve off-axis direction information. Center the integer covectors
    # exactly to cancel source and launch before testing their optical support.
    chosen = []
    for k,(x,y) in enumerate(pairs):
        m = max(abs(x),abs(y))
        if m > 5+eps:
            chosen.append((k,round(16*x/m),round(16*y/m)))
    n = len(chosen)
    sx,sy = sum(x for _,x,_ in chosen),sum(y for _,_,y in chosen)
    if n:
        yield [(k,n*x-sx,n*y-sy) for k,x,y in chosen]


def find(times,pairs,eps):
    if len(times)!=200 or max(max(abs(a),abs(b)) for a,b in pairs) < 60:
        return None
    for rows in probes(pairs,eps):
        for size,phases in ((1024,32),(4096,64)):
            result = bounds(times,pairs,eps,rows,size,phases)
            if result is None:
                break
            if result[0] > result[1]:
                return {"kind":"modulated_rotor_support_v1", "rows":[list(r) for r in rows],
                        "frequency_grid":size, "phase_grid":phases, **result[2]}
            if result[0] <= result[3]:
                break
    return None
