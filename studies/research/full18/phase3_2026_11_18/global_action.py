"""Full-prior signed spectral probes with endpoint-conditioned Snell gain bounds."""

from fractions import Fraction as Q
from functools import lru_cache
from math import comb, isqrt


U = Q(13, 40)       # maximum signed wedge slope magnitude
K = Q(93, 200)      # maximum transverse Snell kick
ROOTD = Q(263, 250) # upper sqrt(1+U²)
SOURCE = Q(283, 40)
SCALE = 1 << 45
AXES = ((1,0), (Q(4,5),Q(3,5)), (Q(3,5),Q(4,5)), (0,1),
        (-Q(3,5),Q(4,5)), (-Q(4,5),Q(3,5)))
ANGLES = AXES + tuple((-x,-y) for x,y in AXES)


def root(value, upper=True):
    v = Q(value)*SCALE*SCALE
    n = isqrt(v.numerator//v.denominator)
    return Q(n + int(upper and n*n != v), SCALE)


def up(v):
    return -((-v*SCALE)//1)/Q(SCALE)


def down(v):
    return ((v*SCALE)//1)/Q(SCALE)


@lru_cache(maxsize=12000)
def ray_slab(radius, glo, ghi, dlo, dhi):
    """Return exact upper/lower normalizations, weight fractions and axial floors."""
    tlo, thi = 15+2*glo+dlo, 15+2*ghi+dhi
    overhead = Q(21,2)  # sqrt(86)-6 + 9*(1.8-1) < 10.5
    excess = up(overhead + root(dlo*dlo+radius*radius)-dlo)
    upper = min(thi+excess, overhead+15+2*ghi+root(dhi*dhi+radius*radius))
    lower = max(Q(5,9)*tlo, tlo-excess/Q(13,10))
    width = excess/Q(13,10)
    znom = ((9,9),(12+glo,12+ghi),(15+2*glo,15+2*ghi))
    positions = [up(SOURCE+U*excess+
                    root(excess*(2*(z+U*SOURCE)+excess*ROOTD**2))) for _,z in znom]
    last_air = max(0,down((dlo-U*radius)/ROOTD))
    normal_floors = (Q(39,100) if radius<=9 else Q(1,5),
                     Q(39,100) if radius<=32 else Q(1,76),
                     Q(1,4) if radius<=9 else Q(1,17500))
    z = normal_floors[2]
    if last_air:
        z = max(z,down(1-excess/last_air))
    axial = dlo-U*positions[-1]
    if axial > 0:
        z = max(z,down(axial/root(axial*axial+(radius+positions[-1])**2)))
    zlo = [z]
    for universal in (normal_floors[1],normal_floors[0]):
        m = root(max(0,1-z*z)) + min(K,U*(Q(9,5)-z))
        z = max(universal,root(max(0,1-m*m),False))
        zlo.insert(0,z)
    stages = []
    for j in range(3):
        z0,z1 = znom[j]
        offpos = min(ghi if j<2 else dhi, U*positions[j])
        offneg = min(3, U*positions[j])
        prefix_lo = max(6,z0-offneg-width)
        prefix_hi = z1+offpos+excess
        if j < 2:
            prefix_hi = min(prefix_hi, (30,120)[j])
        tail_lo = max(last_air,dlo+(2-j)*(3+glo)-offpos-width)
        tail_hi = dhi+(2-j)*(3+ghi)+offneg+excess
        amin = max(0,tail_lo/upper,1-prefix_hi/lower)
        amax = min(1,tail_hi/lower,1-prefix_lo/upper)
        stages.append((down(amin),up(amax),zlo[j]))
    return lower,upper,tuple(stages)


def action_slab(radius, glo, ghi, dlo, dhi):
    lower,upper,angles = ray_slab(radius,glo,ghi,dlo,dhi)
    stages = []
    for amin,amax,z in angles:
        # Each pair (hi,lo) bounds the gain-weighted tests by hi*H-lo*(H-D).
        # Maximization over a *single fixed* glass index occurs at the upper
        # endpoint for each formula. The wedge sign is absorbed in rotor phase.
        stages.append(((up(upper*K*amax), down(upper*K*amin*Q(8,15))),
                       (up(upper*U*amax*(Q(9,5)-z)),
                        down(upper*U*amin*Q(4,5)/ROOTD))))
    return up(upper/lower-1),tuple(stages)


@lru_cache(maxsize=64)
def slabs(radius):
    return tuple((g,d,action_slab(radius,g,h,d,min(d+5,200)))
                 for g,h in ((2,6),(6,11),(11,15)) for d in range(50,200,5))


def projection_check(radius2, negative, required, H, D):
    """Return a replayable worst geometry slab if every slab separates."""
    # Cache the slab envelopes by rounding only the radius upward to a half-unit.
    r = root(radius2)
    radius = Q(-((-2*r)//1),2)
    H,D = Q(H),min(H,D)
    worst = None
    for g,d,(weight_penalty,stages) in slabs(radius):
        upper = weight_penalty*negative+sum(
            min(hi*H-lo*(H-D) for hi,lo in alternatives) for alternatives in stages)
        if upper >= required:
            return None
        if worst is None or upper > worst[0]:
            worst = upper,g,d
    upper,g,d = worst
    return {"radius_upper":str(radius),"required_screen_projection":str(required),
            "full_prior_projection_upper":str(upper),"weakest_gap_slab_lower":g,
            "weakest_distance_slab_lower":d}


@lru_cache(maxsize=32)
def envelope(kind, span, order):
    if kind == "difference":
        if span != 0 or order not in (2,3,4,5,6):
            raise ValueError("unsupported symmetric difference probe")
        weights = tuple(Q((-1)**abs(j-order)*comb(2*order,j),comb(2*order,order))
                        for j in range(2*order+1))
        mass = sum(map(abs,weights))
        D = mass*Q(53,100)**(2*order)  # sin(7 pi/40) < .53
        return weights,(mass+D)/2,D
    if kind != "quarter" or span not in (4,8,12,16,24,32,48) or order not in (1,2,3,4):
        raise ValueError("unsupported tapered rotation probe")
    counts = [1]
    for _ in range(order):
        result = [0]*(len(counts)+span-1)
        for i,c in enumerate(counts):
            for j in range(span):
                result[i+j] += c
        counts = result
    weights = tuple(Q(c,span**order) for c in counts)
    D = min(Q(1),Q(9,2*span))**order
    second = min(Q(1),Q(9,4*span))**order
    H = (D+root((1+second)/2))/2
    return weights,H,D


def rotor_basis(axis, sense):
    a,b = axis
    return ((a,b),(-sense*b,sense*a),(-a,-b),(sense*b,-sense*a))


def radius_bucket(r2):
    return Q(-((-2*root(r2))//1),2)


@lru_cache(maxsize=1)
def index_cells():
    return tuple((Q(i,100),Q(i+2,100),root(Q(i+2,100)**2-1))
                 for i in range(130,180,2))


@lru_cache(maxsize=3000)
def fejer_slab(quiet,center,g,h,d,m):
    b0,u0,qs = ray_slab(quiet,g,h,d,d+5)
    b1,u1,cs = ray_slab(center,g,h,d,d+5)
    absolute_mean = root(Q(m+1,2*m))
    sine_cap = Q(31,100)
    cap = Q(0)
    for (qa,qb,qz),(ca,cb,cz) in zip(qs,cs):
        largest = Q(0)
        for nlo,nhi,sqrtnu in index_cells():
            # Scale out the one fixed sin(|wedge|) shared by every reading.
            qlo,clo = qa*(nlo-1),ca*(nlo-1)
            qhi = qb*min(sqrtnu,ROOTD*(nhi-qz))
            chi = cb*min(sqrtnu,ROOTD*(nhi-cz))
            mid,width = (qlo+qhi)/2,(qhi-qlo)/2
            # The symmetric Fejer neighbours have cosine moment in [-1/m,1].
            # At absolute zero the signed sine of the initial phase is small.
            bound = sine_cap*max(chi+mid/m,mid-clo) + width*absolute_mean
            largest = max(largest,bound)
        cap += sine_cap*largest
    return b0,u0,b1,u1,up(cap)


def anchored_check(times,pairs,eps,indices,sign):
    """A single absolute-zero observation against symmetric measured neighbours."""
    m = len(indices)//2
    if (len(indices)!=2*m+1 or m<2 or sign not in (-1,1)
            or any(type(i) is not int or i<0 or i>=len(times) for i in indices)):
        return None
    htime = times[indices[m+1]]
    if htime<=0 or any(times[j]!=(k-m)*htime for k,j in enumerate(indices)):
        return None
    radii = [sum((abs(v)+eps)**2 for v in pairs[j]) for j in indices]
    quiet = radius_bucket(max(r for k,r in enumerate(radii) if k!=m))
    central = radius_bucket(radii[m])
    corners = []
    for b in (-5,5):
        pos = neg = Q(0)
        for k,j in enumerate(indices):
            if k==m:
                spike = sign*pairs[j][1]-eps-b
            else:
                weight = Q(m+1-abs(k-m),m*(m+1))
                term = weight*(b-sign*pairs[j][1]-eps)
                pos += max(0,term)
                neg += min(0,term)
        corners.append((pos,neg,spike))
    worst = None
    for d in range(195,49,-5):
        for g,h in ((2,6),(6,11),(11,15)):
            b0,u0,b1,u1,cap = fejer_slab(quiet,central,g,h,d,m)
            required = min(pos/u0+neg/b0+spike/(u1 if spike>=0 else b1)
                           for pos,neg,spike in corners)
            gap = required-cap
            if gap<=0:
                return None
            if worst is None or gap<worst[0]:
                worst = gap,required,cap,g,d
    gap,required,cap,g,d = worst
    return {"kind":"phase_origin_fejer_v1","rows":list(indices),"vertical_sign":sign,
            "quiet_radius_upper":str(quiet),"center_radius_upper":str(central),
            "minimum_gap":str(gap),"required_at_weakest_slab":str(required),
            "available_at_weakest_slab":str(cap),"weakest_gap_slab_lower":g,
            "weakest_distance_slab_lower":d}


def checked(times,pairs,eps,indices,kind,span,order,axis,sense):
    if (type(span) is not int or type(order) is not int or type(sense) is not int
            or sense not in (-1,1) or len(axis) != 2 or len(indices) < 2
            or any(type(i) is not int or i<0 or i>=len(times) for i in indices)):
        return None
    axis = tuple(map(Q,axis))
    if sum(v*v for v in axis) != 1:
        return None
    weights,H,D = envelope(kind,span,order)
    if len(indices) != len(weights):
        return None
    step = times[indices[1]]-times[indices[0]]
    if not 0<step<=Q(1,20) or any(times[j] != times[indices[0]]+k*step for k,j in enumerate(indices)):
        return None
    dirs = rotor_basis(axis,sense)
    neg = [Q(0)]*4
    sy = sx = required = radius2 = Q(0)
    for k,(weight,j) in enumerate(zip(weights,indices)):
        ux,uy = dirs[k%4] if kind == "quarter" else axis
        wx,wy = weight*ux,weight*uy
        sx,sy = sx+wx,sy+wy
        x,y = pairs[j]
        lower = wx*x+wy*y-eps*(abs(wx)+abs(wy))
        required += lower
        radius2 = max(radius2,(abs(x)+eps)**2+(abs(y)+eps)**2)
        for c,(bx,by) in enumerate(((-5,-5),(-5,5),(5,-5),(5,5))):
            neg[c] += max(0,wx*bx+wy*by-lower)
    if sx or sy or required <= 0:
        return None
    result = projection_check(radius2,max(neg),required,H,D)
    if result is None:
        return None
    return {"kind":"signed_action_probe_v1","rows":list(indices),"family":kind,"span":span,
            "order":order,"axis":[str(x) for x in axis],"sense":sense,**result}


def replay(times,pairs,eps,proof):
    try:
        if proof["kind"] == "phase_origin_fejer_v1":
            if type(proof["vertical_sign"]) is not int:
                return False
            return anchored_check(times,pairs,eps,proof["rows"],proof["vertical_sign"]) == proof
        return checked(times,pairs,eps,proof["rows"],proof["family"],proof["span"],
                       proof["order"],proof["axis"],proof["sense"]) == proof
    except (ArithmeticError,IndexError,KeyError,TypeError,ValueError):
        return False


def find_run(times,pairs,eps,ix):
    scale = max(max(map(abs,pairs[j])) for j in ix)
    if scale < 20:
        return None
    if times[ix[0]] <= 0 <= times[ix[-1]]:
        origin = next((k for k,j in enumerate(ix) if times[j]==0),0)
        m = min(origin,len(ix)-1-origin)
        if m>=2 and abs(pairs[ix[origin]][1])>20:
            q = anchored_check(times,pairs,eps,ix[origin-m:origin+m+1],
                               1 if pairs[ix[origin]][1]>0 else -1)
            if q:
                return q
    if times[ix[1]]-times[ix[0]] > Q(1,20):
        return None
    # Ranking alone uses binary64. Dividing by the record scale keeps very
    # long exact input encodings in range. Certificates use the original rows.
    data = [complex(float(pairs[j][0]/scale), float(pairs[j][1]/scale)) for j in ix]
    candidates = []
    families = [("quarter",8,3),("quarter",12,3),("quarter",16,3),("quarter",24,2),
                ("quarter",48,3),("difference",0,2),("difference",0,3),("difference",0,4)]
    for kind,span,order in families:
        weights,H,D = envelope(kind,span,order)
        n = len(weights)
        if n > len(ix):
            continue
        w = tuple(map(float,weights))
        for sense in ((1,-1) if kind=="quarter" else (1,)):
            filt = [a*((-1j*sense)**(k%4) if kind=="quarter" else 1)
                    for k,a in enumerate(w)]
            scores = []
            for i in range(len(ix)-n+1):
                net = sum(a*b for a,b in zip(data[i:i+n],filt))
                scores.append((abs(net),i,net))
            for score,i,net in sorted(scores,key=lambda x:x[0],reverse=True)[:2]:
                axis = max(ANGLES,key=lambda d:float(d[0])*net.real+float(d[1])*net.imag)
                candidates.append((score/float(H),i,n,kind,span,order,axis,sense))
    for _,i,n,kind,span,order,axis,sense in sorted(candidates,key=lambda x:x[0],reverse=True):
        p = checked(times,pairs,eps,ix[i:i+n],kind,span,order,axis,sense)
        if p is not None:
            return p
    return None


def find(times,pairs,eps):
    """Search maximal consecutive equally spaced runs inside the timed workpiece."""
    if len(times)!=len(pairs) or len(times)<5:
        return None
    # At a repeated timestamp either observation can support a negative proof.
    # Keep the first for ranking; replay always uses the original row indices.
    index = {}
    for j,t in enumerate(times):
        index.setdefault(t,j)
    ix = [index[t] for t in sorted(index)]
    if len(ix)<5:
        return None
    start = 0
    step = times[ix[1]]-times[ix[0]]
    runs = []
    for k in range(2,len(ix)):
        current = times[ix[k]]-times[ix[k-1]]
        if current != step:
            if k-start>=5:
                runs.append(ix[start:k])
            start,step = k-1,current
    if len(ix)-start>=5:
        runs.append(ix[start:])
    for run in sorted(runs,key=len,reverse=True):
        receipt = find_run(times,pairs,eps,run)
        if receipt:
            return receipt
    return None
