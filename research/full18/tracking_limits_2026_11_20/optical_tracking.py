"""Verified continuous tracking on one calibrated full-vector Snell bench.

All interval operations use the repository's outward dyadics. Motor angles
are in radians, screen lengths in mm. Both mechanisms use the same mount
limits, source, glass, clear radii, thicknesses, gaps and screen distance.
"""
from fractions import Fraction as Q
from itertools import combinations, product
import json
from pathlib import Path
import sys

FULL18 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL18 / "practical_2026_11_18"))
from timed_trace import DyadicContext, small_rotor

CTX = DyadicContext(80)
INDEX = Q(151509, 100000)
SLOPE = Q(679, 10000)
GAP, DISTANCE, CLEAR = 8, 120, Q(251, 25)
ZERO, ONE = CTX.interval(0), CTX.interval(1)
# Rational mounting orientations and residual preconditioner, independently
# checked below. No numerical root finder is needed for certificate replay.
MOUNTS = (Q(0), Q(20253, 10000), Q(-17538, 10000))
B = ((Q(-1204,10000),Q(-2036,10000)),(Q(1566,10000),Q(-2035,10000)))


class Jet:
    """Value, two partials and three symmetric second partials on a closed box."""

    def __init__(self, v, d=(ZERO,ZERO), h=(ZERO,ZERO,ZERO)):
        self.v,self.d,self.h = v,d,h

    def __add__(self, other):
        if not isinstance(other,Jet):
            return Jet(self.v+other,self.d,self.h)
        return Jet(self.v+other.v, tuple(a+b for a,b in zip(self.d,other.d)),
                   tuple(a+b for a,b in zip(self.h,other.h)))

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v,tuple(-a for a in self.d),tuple(-a for a in self.h))

    def __sub__(self, other):
        return self+-other

    def __rsub__(self, other):
        return -self+other

    def __mul__(self, other):
        if not isinstance(other,Jet):
            return Jet(self.v*other,tuple(a*other for a in self.d),tuple(a*other for a in self.h))
        d = tuple(a*other.v+self.v*b for a,b in zip(self.d,other.d))
        h = tuple(self.h[k]*other.v+self.v*other.h[k]+self.d[i]*other.d[j]+self.d[j]*other.d[i]
                  for k,(i,j) in enumerate(((0,0),(0,1),(1,1))))
        return Jet(self.v*other.v,d,h)

    __rmul__ = __mul__

    def unary(self, val, first, second):
        return Jet(val, tuple(first*a for a in self.d), tuple(
            first*self.h[k]+second*self.d[i]*self.d[j]
            for k,(i,j) in enumerate(((0,0),(0,1),(1,1)))))

    def reciprocal(self):
        r = self.v.reciprocal()
        return self.unary(r,-r*r,2*r*r*r)

    def __truediv__(self, other):
        return self*other.reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal()*other

    def sqrt(self):
        v = self.v.sqrt()
        return self.unary(v,1/(2*v),-1/(4*self.v*v))


def interval_value(num):
    return num.v if isinstance(num,Jet) else num


def magnitude(interval):
    return max(abs(interval.lower),abs(interval.upper))


def rotate(mount, mid, radius):
    """Enclose the unit rotation at all angles in mid+[-radius,radius]."""
    c0,s0 = CTX.interval((1-mount**2)/(1+mount**2)),CTX.interval(2*mount/(1+mount**2))
    c,s = small_rotor(CTX,CTX.interval(mid))
    delta = CTX.interval(-radius,radius)
    # Both coordinate functions of a unit circle are 1-Lipschitz in radians.
    return c*c0-s*s0+delta,s*c0+c*s0+delta


def control_angle(mount, mid, radius, variable):
    c,s = rotate(mount,mid,radius)
    if variable is None:
        return c,s
    i = variable
    def make(value,first):
        d,h = [ZERO,ZERO],[ZERO,ZERO,ZERO]
        d[i],h[2*i] = first,-value
        return Jet(value,tuple(d),tuple(h))
    return make(c,-s),make(s,c)


def trace(orient,active,slopes=None,*,second_axis_square=1):
    """The centered-source specialization of timed_trace.trace_rays.

    If the y components all contain a common sine, pass its square and
    supply the remaining coefficients. Dot products then cancel that sine
    symbolically. The physical common factor must have magnitude at most one.
    """
    use_jets = any(isinstance(pair[0],Jet) for pair in orient)
    z = Jet(ZERO) if use_jets else ZERO
    x=y=qx=qy=z
    optical_n2 = INDEX**2
    max_face2 = Q(0)
    for j,(c,s) in enumerate(orient):
        r = (SLOPE if slopes is None else slopes[j]) if j in active else Q(0)
        ux,uy = c*r,s*r
        glass_axial2 = optical_n2-qx*qx-qy*qy*second_axis_square
        h = glass_axial2.sqrt()
        incoming = h-qx*ux-qy*uy*second_axis_square
        discr = incoming*incoming-(1+r*r)*(optical_n2-1)
        kick = (optical_n2-1)/(incoming+discr.sqrt())
        axial = h-kick
        thickness = 3+x*ux+y*uy*second_axis_square
        glass = thickness/incoming
        def face_radius2(*components):
            return sum(magnitude(interval_value(a))**2 for a in components)
        max_face2 = max(max_face2,face_radius2(x,y))
        x,y = x+glass*qx,y+glass*qy
        tilt = x*ux+y*uy*second_axis_square
        max_face2 = max(max_face2,face_radius2(x,y,tilt))
        air_height = (DISTANCE if j==2 else GAP)-tilt
        if min(interval_value(a).lo for a in (glass_axial2,incoming,discr,axial,thickness,air_height)) <= 0:
            raise ArithmeticError("a physical guard was not certified")
        air = air_height/axial
        qx,qy = qx+kick*ux,qy+kick*uy
        x,y = x+air*qx,y+air*qy
    if max_face2 >= CLEAR**2:
        raise ArithmeticError("a face aperture was not certified")
    return (x,y),max_face2


def pair_cover(parts=32):
    """All phases and placements, with first-rotor projection and an optical Lipschitz bound."""
    result = {}
    cardinals = ((1,0),(0,1),(-1,0),(0,-1))
    for active in combinations(range(3),2):
        lo2,ap2,projection,lipschitz = None,Q(0),None,Q(0)
        for (cx,cy),k in product(cardinals,range(parts)):
            width = Q(4,5*parts)
            mid = -Q(4,5)+(2*k+1)*width
            c,s = control_angle(Q(0),mid,width,0)
            poses = [(Jet(ONE),Jet(ZERO))]*3
            poses[active[1]] = c*cx-s*cy,s*cx+c*cy
            xy,upper = trace(poses,active)
            x,y = xy
            projection = x.v.lower if projection is None else min(projection,x.v.lower)
            # F(theta,psi)=Rot(theta)*U(psi-theta).
            first = (-y.v-x.d[0],x.v-y.d[0])
            L = norm2_upper([magnitude(v) for v in first])+norm2_upper([magnitude(z.d[0]) for z in xy])
            lipschitz = max(lipschitz,L)
            # Smallest distance from the interval rectangle to the origin.
            lower = sum(max(Q(0),z.v.lower,-z.v.upper)**2 for z in xy)
            lo2 = lower if lo2 is None else min(lo2,lower)
            ap2 = max(ap2,upper)
        radii = []
        for sign in (-1,1):
            poses = [(ONE,ZERO)]*3
            poses[active[1]] = sign*ONE,ZERO
            xy,_ = trace(poses,active)
            radii.append(xy[0])
        result[active] = dict(radius2=lo2,face2=ap2,opposite=magnitude(radii[0]),
                              aligned=radii[1].lower,
                              projection=projection,lipschitz=lipschitz)
    return result


def norm2_upper(row):
    return CTX.interval(sum(a*a for a in row)).sqrt().upper


def triple_section(box=Q(1,5), parts=12):
    """Uniform inverse section over a centered Euclidean disk. Return exact bounds."""
    if not 0 < box <= 1 or parts < 1:
        raise ValueError("expected an angular halfwidth in (0,1] and positive subdivisions")
    active=(0,1,2)
    center,_ = trace([rotate(m,Q(0),Q(0)) for m in MOUNTS],active)
    bias = max(magnitude(center[0]*a+center[1]*b) for a,b in B)
    bnorm = max(norm2_upper(row) for row in B)
    contraction,curvature,max_face2 = Q(0),Q(0),Q(0)
    half = box/parts
    for i,j in product(range(parts),repeat=2):
        poses = [(Jet(ONE),Jet(ZERO))]
        for axis,idx in enumerate((i,j)):
            mid = -box+(2*idx+1)*half
            poses.append(control_angle(MOUNTS[1+axis],mid,half,axis))
        xy,ap2 = trace(poses,active)
        max_face2 = max(ap2,max_face2)
        for k,(a,b) in enumerate(B):
            defect = [(int(k==c)-xy[0].d[c]*a-xy[1].d[c]*b) for c in range(2)]
            contraction = max(contraction,sum(map(magnitude,defect)))
            hh = [xy[0].h[c]*a+xy[1].h[c]*b for c in range(3)]
            curvature = max(curvature,magnitude(hh[0])+2*magnitude(hh[1])+magnitude(hh[2]))
    if contraction >= 1:
        raise ArithmeticError("the inverse chart is not a certified contraction")
    L = bnorm/(1-contraction)
    C = curvature*L**2/(1-contraction)
    field = ((1-contraction)*box-bias)/bnorm
    return dict(radius=field, first=L, second=C, contraction=contraction, face2=max_face2,
                bias=bias, Bnorm=bnorm, curvature=curvature)


def pair_annular_section(parts=64):
    """Exact inverse derivative over the adjacent-pair annulus .36 <= radius <= .50."""
    first, last = Q(9,1000),Q(81,1000)
    active = (1,2)
    def output(mid,half):
        c,s = control_angle(Q(0),mid,half,0)
        return trace([(Jet(ONE),Jet(ZERO)),(Jet(ONE),Jet(ZERO)),(-c,s)],active)[0]
    def radial(x,y):
        return (x*x+y*y).sqrt()
    if radial(*(z.v for z in output(first,0))).upper>=Q(36,100):
        raise ArithmeticError("inner target radius not covered")
    if radial(*(z.v for z in output(last,0))).lower<=Q(1,2):
        raise ArithmeticError("outer target radius not covered")
    L = Q(0)
    half = (last-first)/(2*parts)
    for i in range(parts):
        x,y = output(first+(2*i+1)*half,half)
        r = radial(x.v,y.v)
        dr = (x.v*x.d[0]+y.v*y.d[0])/r
        if dr.lo<=0:
            raise ArithmeticError("radial monotonicity not certified")
        dbeta = (x.v*y.d[0]-y.v*x.d[0])/(r*r)
        for stage in (0,1):
            radial_derivative = -(dbeta+stage)/dr
            L=max(L,norm2_upper((magnitude(radial_derivative),1/r.lower)))
    return L


def outward(q, direction, digits=6):
    n = q*10**digits
    v = n.__ceil__() if direction=="up" else n.__floor__()
    return str(Q(v,10**digits))


def report():
    pairs = pair_cover()
    triple = triple_section()
    return {"screen_distance_mm":DISTANCE, "gap_mm":GAP, "face_radius_mm":str(CLEAR),
            "wedge_slope":str(SLOPE), "glass_index":str(INDEX),
            "pair":{str(tuple(i+1 for i in key)): {
                "first_rotor_projection_lower_mm":outward(rec["projection"],"down"),
                "opposed_radius_upper_mm":outward(rec["opposite"],"up"),
                "aligned_radius_lower_mm":outward(rec["aligned"],"down"),
                "forward_lipschitz_mm_per_rad":outward(rec["lipschitz"],"up"),
                "face_radius_squared_upper_mm2":outward(rec["face2"],"up")}
                for key,rec in pairs.items()},
            "pair_inverse_rad_per_mm":outward(pair_annular_section(),"up"),
            "triple":{k:outward(v,"down" if k=="radius" else "up") for k,v in triple.items()}}


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
