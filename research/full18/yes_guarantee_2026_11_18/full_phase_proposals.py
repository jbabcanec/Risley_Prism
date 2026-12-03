"""Observation-only proposals over the stock stack's full orientation range.

The first-order moment at a signed rate is a vector sum over its rotor group.
Enumerate the slot assignments and construct phases by phasor triangles. A
zero-rate group shares the constant term with launch. Refine on the actual
coupled Snell screen and original clock. This is an accelerator; a proposal
requires hardware, aperture and observation replay.
"""
from contextlib import nullcontext
from fractions import Fraction as Q
from itertools import chain, combinations, product
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from . import range_bound as bounds
else:
    import range_bound as bounds

FULL18 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL18/"feasibility_2026_11_18"))
sys.path.insert(0, str(FULL18/"realistic_yes_2026_11_18"))
from blind_fit import forward_batch, threadpool_limits
from fast_yes import _spread


N = float(bounds.INDEX)
SLOPE = np.tan(np.deg2rad(float(bounds.WEDGE_DEGREES)))
BEAM = np.tan(np.deg2rad(25))


def _modes(time, z, capacity, cap, epsilon):
    """Fit signed complex moments including their shared launch/DC term."""
    span = time[-1] - time[0]
    spread = np.sqrt(np.mean(abs(z-z.mean())**2))
    zero = (z.mean(), np.empty(0), np.empty(0,dtype=complex))
    if span == 0 or spread <= epsilon:
        yield zero
    if span == 0 or spread < 1e-14:
        return
    # Correlations use a dispersed subset of actual timestamps. Very long
    # clocks can undersample this bounded grid, hence the separate global route.
    grid = np.linspace(-cap,cap,int(np.clip(1+np.ceil(16*cap*span),101,8193)))
    atoms = np.exp((2j*np.pi*time[:,None])*grid)
    atoms -= atoms.mean(axis=0)
    norms = np.maximum(np.linalg.norm(atoms,axis=0),1e-20)
    residual = z-z.mean()
    rates = []
    fits = []
    for order in range(1,min(capacity,len(time)-1)+1):
        score = abs(residual.conj() @ atoms)/norms
        score[abs(grid)*span < .015] = 0
        for f in rates:
            score[abs(grid-f)*span < .4] = 0
        if not np.any(score > 0):
            break
        def regress(f):
            basis = np.exp((2j*np.pi*time[:,None])*np.r_[0.,f])
            weight = np.linalg.lstsq(basis,z,rcond=1e-12)[0]
            return z-basis@weight, weight
        def objective(f):
            r,_ = regress(f)
            return np.r_[r.real,r.imag]
        rates = least_squares(objective,[*rates,grid[np.argmax(score)]],
                              bounds=(-cap,cap),max_nfev=40).x
        residual, weights = regress(rates)
        rms = np.sqrt(np.mean(abs(residual)**2))
        fits.append((rms,(weights[0],rates,weights[1:])))
    # Weak combination tones from nonlinear refraction should not require
    # extra moving rotors. Try the lowest adequate order first.
    adequate = next((i for i,(r,_) in enumerate(fits) if r <= max(.08*spread,1.5*epsilon)),
                    len(fits)-1)
    for i in sorted(range(len(fits)),key=lambda i:(abs(i-adequate),i)):
        yield fits[i][1]


def _triangle(moment, a, b):
    """The two mirror decompositions of a planar vector into given lengths."""
    rad, phi = abs(moment), np.angle(moment)
    if rad < 1e-12:
        return [(0.,np.pi),(np.pi/2,-np.pi/2)]
    opening = np.arccos(np.clip((rad*rad+a*a-b*b)/(2*rad*a),-1.,1.))
    return [(phi+s*opening,np.angle(moment-a*np.exp(1j*(phi+s*opening))))
            for s in (1,-1)]


def _angles(moment, lengths):
    if len(lengths) == 1:
        return [(np.angle(moment),)]
    if len(lengths) == 2:
        return _triangle(moment,*lengths)
    # A triple resultant admits a continuous choice. Sample a reachable
    # intermediate length and both mirror solutions of each sub-triangle.
    a,b,c = lengths
    lo, hi = max(abs(a-b),abs(abs(moment)-c)),min(a+b,abs(moment)+c)
    mid = (np.clip(abs(moment),abs(a-b),a+b) if hi < lo else (lo+hi)/2)
    return [(*ab,last) for first,last in _triangle(moment,max(mid,1e-12),c)
            for ab in _triangle(mid*np.exp(1j*first),a,b)]


def _seeds(modes, capacity):
    dc, rates, amps = modes
    groups = len(rates)
    for slots in combinations(range(3),capacity):
        for assign in product(range(-1,groups), repeat=capacity):
            if set(range(groups))-set(assign):
                continue
            labels = {a:[j for j,label in zip(slots,assign) if label == a] for a in set(assign)}
            # The known kick magnitude gives the downstream lever arm for
            # singleton groups. Collisions impose only a resultant length.
            single = [(2-s[0],abs(amps[a])/((N-1)*SLOPE))
                      for a,s in labels.items() if a>=0 and len(s)==1]
            if len(single)>=2:
                after, levers = np.array(single).T
                width = np.dot(after-after.mean(),levers-levers.mean())/sum((after-after.mean())**2)
                gap = np.clip(width-3/N,2.,15.)
            else:
                gap = 5.
            distances = ([np.clip(np.mean([lev-j*(gap+3/N) for j,lev in single]),50.,200.)]
                         if single else [125.,65.,190.])
            for d in distances:
                lengths = (N-1)*SLOPE*(d+np.array([2,1,0])*(gap+3/N))
                choices = {}
                for a,members in labels.items():
                    if a>=0:
                        choices[a] = _angles(amps[a],lengths[members])
                    else:
                        # Stationary kicks and a static launch contribute
                        # to the same observed constant. Launch absorbs the
                        # remainder of each phase seed during refinement.
                        choices[a] = [tuple(np.angle(dc)+p+2*np.pi*k/len(members)
                                            for k in range(len(members))) for p in (0.,np.pi/2,np.pi)]
                for phases in product(*(choices[a] for a in labels)):
                    x = np.zeros(18)
                    x[9:12], x[12:14] = N,(d,gap)
                    constant = dc
                    tied = []
                    for (a, members), phi in zip(labels.items(),phases):
                        j = np.array(members)
                        x[j+3],x[j+6] = SLOPE,phi
                        if a<0:
                            constant -= sum(lengths[j]*np.exp(1j*np.array(phi)))
                        else:
                            x[j] = rates[a]
                            tied.append(members)
                    x[14:16] = np.clip([constant.real/(6+9/N+2*gap+d),
                                        constant.imag/(6+9/N+2*gap+d)],-BEAM,BEAM)
                    yield x, slots, tied


def _fit(x, slots, tied, time, data, cap, *, iterations, tolerances=None,
         independent=False, fixed=()):
    """Rates on the observed stratum first; its off-stratum directions can be released."""
    rate_groups = [[i] for i in slots] if independent else tied
    columns = [*rate_groups,*[[j+6] for j in slots],*[[j] for j in range(12,18)]]
    stock_tolerances = tolerances is not None
    if stock_tolerances:
        columns.extend([[j+3] for j in slots])
    columns = [c for c in columns if c[0] not in fixed]
    indices = [col[0] for col in columns]
    low = np.array([-cap]*3+[np.tan(np.deg2rad(float(bounds.WEDGE_DEGREES-bounds.WEDGE_TOLERANCE)))]*3+
                   [-8*np.pi]*3+[N]*3+[50.,2.,-BEAM,-BEAM,-5.,-5.])
    hi = np.array([cap]*3+[np.tan(np.deg2rad(float(bounds.WEDGE_DEGREES+bounds.WEDGE_TOLERANCE)))]*3+
                  [8*np.pi]*3+[N]*3+[200.,15.,BEAM,BEAM,5.,5.])
    step = np.zeros((len(columns),18))
    base = x.copy()
    for k,col in enumerate(columns):
        step[k,col] = 1.
        base[col] = 0
    # The unscaled gradient can fall below a fixed numerical threshold while
    # still several narrow band widths outside the feasible set.
    scale = max(1e-12,float(np.median(tolerances))) if stock_tolerances else 1.
    def unpack(par):
        return base+par@step
    def residual(par):
        error = forward_batch(unpack(par)[None,:],times=time)[:,0]-data.ravel()
        if stock_tolerances:
            widths = tolerances.ravel()
            wall = np.sign(error.real)*widths
            error = np.where(abs(error.real) > widths,error-wall,0.)
        return error/scale
    def jac(par):
        hits = forward_batch(unpack(par)+step*1e-22j,times=time)
        derivative = hits.imag/1e-22
        if stock_tolerances:
            derivative[abs(hits[:,0].real-data.ravel()) <= tolerances.ravel()] = 0.
        return derivative/scale
    fit = least_squares(residual,np.clip(x[indices],low[indices],hi[indices]),
                        jac=jac,bounds=(low[indices],hi[indices]),x_scale="jac",max_nfev=iterations,
                        ftol=1e-12,xtol=1e-12,gtol=1e-12)
    return unpack(fit.x)


def _chart(x, slots, epoch, cap):
    phase = np.remainder(x[6:9]-2*np.pi*epoch*x[:3]+np.pi,2*np.pi)-np.pi
    sign = np.where(np.cos(phase)>=0,1,-1)
    local = np.angle(sign*np.exp(1j*phase))
    domain = bounds.stock_domain(tuple(j+1 for j in slots), tuple(int(sign[j]) for j in slots),cap)
    result = domain.chart_at()
    def put(key,value):
        a = domain.axes[key]
        result[key] = max(a.inner_lo,min(a.inner_hi,Q.from_float(float(value))))
    for j in slots:
        put(f"v{j+1}",np.tan(np.pi*x[j]/20))
        put(f"p{j+1}",np.tan(local[j]/2))
        put(f"r{j+1}",sign[j]*x[j+3])
    for key,value in zip(("d","g","tx","ty","bx","by"),x[12:]):
        put(key,value)
    return result


def _meridional(modes,capacity,cap,clock,data,widths,pins):
    """Fit a physical coordinate-plane identity at the given phase origin.

    Orthogonal momentum remains zero at every interface for any wedge signs
    and signed rates. Setting the source's orthogonal coordinate equal to the
    exact pinned observation enforces contact identically at time zero.
    """
    times = np.array([float(t) for t in clock])
    sample = _spread(len(times),80)
    for axis,center in pins:
        raw = []
        seen = set()
        for seed,slots,tied in _seeds(modes,capacity):
            groups = tuple(tuple(c) for c in tied)
            signature = (slots,groups,tuple(seed[:3]),seed[12],seed[13])
            if signature in seen:
                continue
            seen.add(signature)
            for signs in product((-1,1),repeat=capacity):
                x = seed.copy()
                for j,sgn in zip(slots,signs):
                    x[j+6] = (0. if sgn==1 else np.pi) if axis==1 else sgn*np.pi/2
                x[14+axis],x[16+axis] = 0.,float(center)
                raw.append((x,slots,tied))
        starts = np.array([x for x,_,_ in raw])
        if not len(starts):
            continue
        r = forward_batch(starts,times=times[sample])-data[sample].ravel()[:,None]
        order = np.argsort(np.max(abs(r),axis=0),kind="stable")
        for i in order[:4]:
            x,slots,tied = raw[i]
            fixed = [14+axis,16+axis,*(j+6 for j in slots)]
            x = _fit(x,slots,tied,times,data,float(cap),iterations=40,fixed=fixed,
                     tolerances=.95*widths)
            chart = _chart(x,slots,0.,cap)
            for j in slots:
                if axis==1:
                    chart[f"p{j+1}"] = Q(0)
                else:
                    chart[f"p{j+1}"] = Q(1 if np.sin(x[j+6])>0 else -1)
                    chart[f"r{j+1}"] = abs(chart[f"r{j+1}"])
            chart["b"+"xy"[axis]] = center
            yield chart


def _origin_pins(bands,eps,capacity,cap):
    origin = bands.get(0)
    if origin is None:
        return []
    speed = max(bounds.screen_speed_bound(active,cap)
                for active in combinations((1,2,3),capacity))
    # If y(0) lies in [lo+L|t|,hi-L|t|], then the row at t is met by
    # every stock trajectory through that anchor. Conflicting eroded bands
    # simply do not furnish a sufficient meridional proposal.
    neighbors = sorted((t for t in bands if t and speed*abs(t)<=eps),key=abs)
    pins = []
    for axis,(lo,hi) in enumerate(origin):
        for t in neighbors:
            margin = speed*abs(t)
            a,b = bands[t][axis]
            left,right = max(lo,a+margin),min(hi,b-margin)
            if left<=right:
                lo,hi = left,right
        typical = sorted(b[axis][1]-b[axis][0] for b in bands.values())[len(bands)//2]
        if lo==hi or hi-lo<=typical/8:
            lo,hi = max(lo,-5),min(hi,5)
            if lo<=hi:
                pins.append((axis,(lo+hi)/2))
    return pins


def _search(times,pairs,eps,profile,diagnostics):
    capacity,capq = {"pair":(2,bounds.SLOW_CAP),"triple":(3,bounds.FAST_CAP)}[profile]
    eps,cap = bounds.exact(eps),float(capq)
    if eps<0:
        raise ValueError("negative measurement tolerance")
    # Finite arithmetic in the accelerator should not interrupt the exact
    # fallback on unusually encoded inputs. Apply the entire stock screen
    # envelope before constructing floating residuals.
    ends = [bounds.stage_bounds(a)[-1] for a in combinations((1,2,3),capacity)]
    radius = max(s.exit_radius+s.air_flight_abs*s.q_out for s in ends)
    epsilon = float(min(eps,2*radius))
    bands = {}
    for t,ob in zip(times,pairs,strict=True):
        time = bounds.exact(t)
        row = tuple(bounds.exact(y) for y in ob)
        current = tuple((max(-radius,y-eps),min(radius,y+eps)) for y in row)
        if time in bands:
            current = tuple((max(a,c),min(b,d))
                            for (a,b),(c,d) in zip(bands[time],current,strict=True))
        if any(a>b for a,b in current):
            return
        bands[time] = current
    if not bands:
        yield bounds.stock_domain(tuple(range(1,capacity+1))).chart_at()
        return
    clock = sorted(bands)
    epoch = clock[len(clock)//2]
    if max(map(abs,clock)) > 2**51:
        # A float cannot reliably carry sub-turn phase at a huge absolute
        # epoch. The exact clock and cover routes remain available.
        if diagnostics is not None:
            diagnostics["unrepresentable_phase_epoch"] = True
        return
    elapsed = np.array([float(t-epoch) for t in clock])
    data = np.array([[float((a+b)/2) for a,b in bands[t]] for t in clock])
    widths = np.array([[float((b-a)/2) for a,b in bands[t]] for t in clock])
    if not np.all(np.isfinite(data)) or not np.all(np.isfinite(elapsed)):
        return
    train = _spread(len(clock),80)
    spectral = _spread(len(clock),320)
    z = data[spectral,0]+1j*data[spectral,1]
    pins = _origin_pins(bands,eps,capacity,capq)
    positive_widths = widths[widths>0]
    high_precision = (len(positive_widths)>0 and
                      min(positive_widths)<=1000*np.spacing(max(1.,np.max(abs(data)))))
    if high_precision:
        if __package__:
            from .narrow_refine import refined_charts
        else:
            from narrow_refine import refined_charts
    if __package__:
        from .multicoset import modes as coset_modes
    else:
        from multicoset import modes as coset_modes
    for modes in chain(coset_modes(clock,data,epoch,capacity,capq,diagnostics),
                       _modes(elapsed[spectral],z,capacity,cap,epsilon)):
        if pins:
            yield from _meridional(modes,capacity,capq,clock,data,widths,pins)
        initial = list(_seeds(modes,capacity))
        if not initial:
            continue
        starts = np.array([seed for seed,_,_ in initial])
        hits = forward_batch(starts,times=elapsed[train])
        score = np.max(abs(hits-data[train].ravel()[:,None]),axis=0)
        finalists = []
        for i in np.argsort(score,kind="stable")[:10]:
            seed,slots,tied = initial[i]
            x = _fit(seed,slots,tied,elapsed[train],data[train],cap,iterations=18)
            error = abs(forward_batch(x[None,:],times=elapsed)[:,0].reshape(-1,2)-data)
            excess = np.max(error-widths)
            if excess<=0:
                yield _chart(x,slots,float(epoch),capq)
            finalists.append((excess,i,x))
        for rank,(excess,i,x) in enumerate(sorted(finalists,key=lambda f:f[:2])[:4]):
            _,slots,tied = initial[i]
            # When narrow bands make weak collision directions observable,
            # preserve the tied rates for a longer local solve. A restart
            # re-scales the trust region along the nearly flat directions.
            if rank==0 and excess>np.median(widths) and len(tied)<len(slots):
                for _ in range(2):
                    x = _fit(x,slots,tied,elapsed,data,cap,iterations=210,tolerances=.8*widths)
                    yield _chart(x,slots,float(epoch),capq)
                if high_precision:
                    yield from refined_charts(_chart(x,slots,float(epoch),capq),clock,bands,slots,tied,capq)
            for independent in (False,True):
                if independent and len(tied)==len(slots):
                    continue
                x = _fit(x,slots,tied,elapsed,data,cap,iterations=70,
                         tolerances=.95*widths,independent=independent)
                candidate = _chart(x,slots,float(epoch),capq)
                yield candidate
                if high_precision and rank<2:
                    group = [[i] for i in slots] if independent else tied
                    yield from refined_charts(candidate,clock,bands,slots,group,capq)


def proposed_optics(times,pairs,eps,profile,*,diagnostics=None):
    """Yield full rational, stock-admissible charts for independent all-row replay.

    times and pairs use rational public input semantics. profile is 'pair' or
    'triple'. Candidates contain seed geometry for direct replay or all-row
    aperture-constrained fitting by geometry_witness.propose_geometry. A
    supplied diagnostics dict records sparse-clock recognition and alias caps.
    """
    stream = _search(times,pairs,eps,profile,diagnostics)
    try:
        while True:
            # Restore the caller's BLAS settings whenever the generator yields.
            with (threadpool_limits(limits=1,user_api="blas") if threadpool_limits else nullcontext()):
                try:
                    result = next(stream)
                except StopIteration:
                    return
            yield result
    finally:
        stream.close()
