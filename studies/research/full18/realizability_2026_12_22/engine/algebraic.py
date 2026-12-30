"""Exact December decisions on rational assigned clocks, including contact.

A direct orbit certificate handles a useful boundary family. General decisions
compile a polynomial graph and interleave two complete certificate searches.
The latter is a computability fallback with no useful runtime bound. The
replay path uses no optimizer, timeout or external satisfiability oracle.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, isfinite, lcm
from time import monotonic
from types import SimpleNamespace

from research.full18.total_decision_2026_11_18 import optical_graph as og
from research.full18.total_decision_2026_11_18.algebraic_witness import yes_search_steps, verify_yes
from research.full18.total_decision_2026_11_18.nonexistence import no_search_steps, verify_no
from .bounds import Rays, arithmetic, in_prior
from .problem import Problem, encode


def _check(p):
    if (not isinstance(p,Problem) or p.prior!="december" or not p.ordered
            or p.mode not in ("timed","grid")):
        raise ValueError("expected an ordered December grid or assigned timestamps")


def _answer(p,status,proof):
    return dict(status=status,problem_sha256=p.stamp,certificate=proof)


R_MAX = Q(3249,10000)


@lru_cache(maxsize=1)
def disk_radius_lower():
    """A single strictly physical parameter segment reaching the stated radius."""
    ctx=arithmetic(96)
    x=(0,0,0,R_MAX,R_MAX,R_MAX,0,0,0)+(Q(31,20),)*3+(200,15,0,0,0,0)
    if not in_prior(x,"december",ctx):
        raise ArithmeticError("invalid orbit endpoint")
    lower=None
    for a in (0,R_MAX):
        box=[(v,v) for v in x]
        box[3:6]=[(a,R_MAX)]*3
        rays=Rays(box,"december",ctx)
        u,v=rays.trace(rays.orientations(0,0),strict=True)
        if v.l!=0 or v.h!=0:
            raise ArithmeticError("unexpected off-axis orbit")
        lower=Q(u.l,ctx.S)
    if lower<=Q("164.5656"):
        raise ArithmeticError("insufficient aligned radius")
    return lower


def _allowed(c,dt):
    # Principal rotation can be realized in dt seconds iff its absolute
    # angle is at most 2 pi * 3.5 * dt. Test the cosine on [0,pi].
    a=Q(7,2)*dt
    if a>=Q(1,2) or c==1:
        return True
    special={Q(1,6):Q(1,2),Q(1,4):Q(0),Q(1,3):Q(-1,2)}
    if a in special:
        return c>=special[a]
    ctx=arithmetic(96)
    return c*ctx.S>=ctx.rotation(a)[0].h


def _stationary(p):
    # Closest point of the closed intersection of all reading rectangles.
    point=[]
    for j in (0,1):
        lo=max(v[j] for v in p.points)-p.epsilon
        hi=min(v[j] for v in p.points)+p.epsilon
        if lo>hi:
            return None
        point.append(max(lo,min(hi,Q(0))))
    return tuple(point)


def orbit(p):
    """Find exact equal-rate circular motion. Failure here is inconclusive.

    The scanner is specified implicitly by a least root on a closed interval,
    plus an initial vector and one unit complex rotation. Every screen band is
    verified exactly. Work per observation depends on the rational bit sizes.
    """
    _check(p)
    ts=p.slots
    if not ts or not p.legal_times(ts):
        return None
    fixed=_stationary(p) if p.epsilon else None
    x,y=fixed or p.points[0]
    radius2=x*x+y*y
    if radius2>disk_radius_lower()**2:
        return None
    t0=ts[0]
    a,b=x,y
    c,s=Q(1),Q(0)
    dt=None
    for t,(u,v) in zip(ts,p.points):
        if t!=t0:
            dt=t-t0
            if not fixed and radius2 and u*u+v*v==radius2:
                c,s=(x*u+y*v)/radius2,(x*v-y*u)/radius2
                if not _allowed(c,abs(dt)):
                    return None
            break
    last=t0
    for t,(u,v) in zip(ts,p.points):
        if t!=last and c!=1:
            # Only attempt sparse powers at small indices. General clocks
            # are left to the exact polynomial decision.
            k=(t-last)/dt
            if k.denominator!=1 or abs(k)>16:
                return None
            # Prevent pathological intermediate growth on a failed guess.
            if max(a.denominator.bit_length(),b.denominator.bit_length()) > (
                    4096+max(u.denominator.bit_length(),v.denominator.bit_length())):
                return None
            sin=s if k>0 else -s
            for _ in range(abs(int(k))):
                a,b=c*a-sin*b,sin*a+c*b
        if abs(a-u)>p.epsilon or abs(b-v)>p.epsilon:
            return None
        last=t
    proof=dict(kind="aligned_orbit_v1",point=[str(x),str(y)],
               origin_s=str(t0),step_s=str(dt or 1),rotation=[str(c),str(s)],
               tangent_upper=str(R_MAX),index="31/20",distance_mm="200",gap_mm="15")
    return _answer(p,"YES",proof)


def _cap(name,q,lower,upper,index):
    # Re(1+i t)^q has roots tan((2j-1) pi / (2q)). Only the specified
    # root falls within this clipping window. Build.angular_bound uses
    # the sign on its left side, with equality permitted.
    return SimpleNamespace(name=name,lower=Q(lower),upper=Q(upper),
                           polynomial=tuple((-1)**(i//2)*comb(q,i) if i%2==0 else 0
                                            for i in range(q+1)),
                           positive_root_index=index)


class _Build(og.Build):
    def cayley(self,name,t):
        # Rotor multiplies its initial vector by its clock power. We insert
        # the actual initial slope, including its length, for that vector.
        if isinstance(t,tuple):
            return t
        return super().cayley(name,t)


def build_graph(p):
    """Exact chart. Four geometry variables and six flights per tick are linear
    once the direction variables are fixed. Position is kept as an expression.
    """
    _check(p)
    slots=p.slots
    if not p.legal_times(slots):
        raise ValueError("invalid clock")
    den=lcm(20,*(t.denominator for t in slots))
    ticks=tuple(int(t*den) for t in slots)
    max_tick=max(map(abs,ticks),default=0)
    b=_Build()
    names=tuple(f"{s}{j}" for s in ("v","ux","uy","n") for j in (1,2,3))+(
        "tx","ty","bx","by","g","d")
    x={k:b.var(k) for k in names}
    b.angular_bound(_cap("speed_step",20,".61",".62",4),x)
    b.angular_bound(_cap("beam",45,".03",".04",1),x)
    for k,lo,hi in (("d",20,200),("g",Q(1,2),15),("bx",-5,5),("by",-5,5)):
        b.interval(x[k],lo,hi,k)
    rotors=[]
    for j in (1,2,3):
        b.interval(x[f"n{j}"],1,Q(31,20),f"n{j}")
        u=x[f"ux{j}"],x[f"uy{j}"]
        r2=b.assign(f"r{j}_square",og.dot(u,u))
        b.atom("ge",1-9*r2,f"r{j}_window")
        b.atom("ge",1-10*r2+5*r2*r2,f"r{j}_wedge")
        rotors.append(og.Rotor(b,j,x[f"v{j}"],u,den,max_tick))

    z0=b.var("incident_z")
    q0=tuple(b.assign("incident_"+a,x["t"+a]*z0) for a in "xy")
    b.atom("eq",og.dot(q0,q0)+z0*z0-1,"incident_unit")
    b.atom("gt",z0,"incident_forward")
    p0=tuple(x["b"+a]+6*x["t"+a] for a in "xy")
    h1=b.var("first_glass_h")
    b.atom("eq",h1*h1+og.dot(q0,q0)-x["n1"]*x["n1"],"first_glass_norm")
    b.atom("gt",h1,"first_glass_positive")
    seen={}
    outputs=[]
    for i,(tick,point) in enumerate(zip(ticks,p.points)):
        if tick not in seen:
            q,pos=q0,p0
            for j,rotor in enumerate(rotors,1):
                tag=f"k{i}_j{j}"
                u=rotor.orientation(tick,tag)
                n=x[f"n{j}"]
                h=h1
                if j!=1:
                    h=b.var(tag+"_h")
                    b.atom("eq",h*h+og.dot(q,q)-n*n,tag+"_glass_norm")
                    b.atom("gt",h,tag+"_glass_positive")
                z=b.var(tag+"_z")
                out=b.complex_variable(tag+"_out")
                b.atom("eq",og.dot(out,out)+z*z-1,tag+"_unit")
                for a in (0,1):
                    b.atom("eq",out[a]-q[a]+u[a]*(z-h),tag+f"_snell_{a}")
                b.atom("gt",h-og.dot(u,q),tag+"_inward")
                b.atom("gt",z-og.dot(u,out),tag+"_outward")
                b.atom("gt",z,tag+"_forward")
                alpha,beta=b.var(tag+"_glass"),b.var(tag+"_air")
                b.atom("gt",alpha,tag+"_glass_travel")
                b.atom("gt",beta,tag+"_air_travel")
                hit=tuple(pos[a]+alpha*q[a] for a in (0,1))
                b.atom("eq",alpha*h-3-og.dot(u,hit),tag+"_exit")
                # Add adjacent plane equations to avoid a second tilted dot.
                b.atom("eq",beta*z+alpha*h-3-x["g" if j<3 else "d"],tag+"_next")
                pos=tuple(hit[a]+beta*out[a] for a in (0,1))
                q=out
            seen[tick]=(f"k{i}_x",f"k{i}_y")
            for name,value in zip(seen[tick],pos):
                b.assign(name,value)
        outputs.append(seen[tick])
        for name,y in zip(seen[tick],point):
            b.interval(b.names[name],y-p.epsilon,y+p.epsilon,f"reading_{i}_{name}")
    return og.OpticalGraph(tuple(b.names),tuple(b.atoms),tuple(b.labels),names,den,tuple(outputs))


def decide(p,seconds=None):
    """Try a direct exact solution, then seek polynomial certificates fairly.

    A finite budget cooperates at proof-step boundaries. None means no cap.
    """
    _check(p)
    if seconds is not None and (not isfinite(seconds) or seconds<0):
        raise ValueError("invalid time budget")
    stop=float("inf") if seconds is None else monotonic()+seconds
    if not p.legal_times(p.slots):
        return _answer(p,"NO",{"kind":"invalid_grid_v1"})
    if not p.points:
        return _answer(p,"YES",{"kind":"empty_v1"})
    if result:=orbit(p):
        return result
    if monotonic()<stop:
        graph=build_graph(p)
        positive,negative=yes_search_steps(graph),no_search_steps(graph)
        while monotonic()<stop:
            if proof:=next(positive):
                return _answer(p,"YES",proof)
            if proof:=next(negative):
                return _answer(p,"NO",proof)
    return _answer(p,"UNKNOWN",None)


def verify(p,cert):
    """Replay a decision against freshly rebuilt constraints and original data."""
    try:
        _check(p)
        if cert["problem_sha256"]!=p.stamp:
            return False
        proof=cert["certificate"]
        if proof["kind"] in ("empty_v1","invalid_grid_v1"):
            return ((not p.points or not p.legal_times(p.slots))
                    and encode(cert)==encode(decide(p,0)))
        if proof["kind"]=="aligned_orbit_v1":
            return encode(orbit(p))==encode(cert)
        graph=build_graph(p)
        if cert["status"]=="YES":
            return verify_yes(graph,proof)
        if cert["status"]=="NO":
            return verify_no(graph,proof)
        return False
    except (KeyError,ValueError,TypeError,AttributeError,IndexError,ArithmeticError):
        return False
