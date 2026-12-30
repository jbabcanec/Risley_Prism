"""Complete static pair fields and an exact moving triple inverse over full annuli."""
from fractions import Fraction as Q
from itertools import combinations, product
import json
from optical_tracking import (CTX,DISTANCE,GAP,INDEX,Jet,MOUNTS,ONE,SLOPE,ZERO,magnitude,norm2_upper,outward,
                              rotate,small_rotor,trace)


def pair_field(active, slopes=None, parts=48):
    """Radius squared is strictly increasing in the cosine of the relative pose."""
    def calc(c):
        # Actual y-components below multiply sin(delta). All dot products
        # therefore use the weight w, including all direction cosines.
        w = 1-c*c
        poses = [(Jet(ONE),Jet(ZERO))]*3
        poses[active[1]] = c,Jet(ONE)
        (x,y),ap = trace(poses,active,slopes,second_axis_square=w)
        return x*x+w*y*y,ap
    lower,face2 = None,Q(0)
    for i in range(parts):
        c = Jet(CTX.interval(Q(2*i,parts)-1,Q(2*i+2,parts)-1),(ONE,ZERO))
        r2,ap = calc(c)
        lower = r2.d[0].lower if lower is None else min(lower,r2.d[0].lower)
        face2 = max(ap,face2)
    if lower<=0:
        raise ArithmeticError("failed to certify radial monotonicity")
    # At aligned/opposed poses sin(delta)=0. Evaluating the scalar physical
    # trace avoids interval dependency at zero for a balanced pair.
    extrema = []
    for sign in (-1,1):
        poses=[(ONE,ZERO)]*3
        poses[active[1]] = sign*ONE,ZERO
        (x,y),_ = trace(poses,active,slopes)
        low = max(Q(0),x.lower,-x.upper)
        extrema.append((low,magnitude(x)))
    return dict(inner=extrema[0],outer=extrema[1],slope=lower,face2=face2)


def gram_radius2(cosines):
    """Squared triple radius in the three pairwise direction cosines."""
    a,b,c=cosines
    gram=((1,a,b),(a,1,c),(b,c,1))
    x=[Jet(ZERO) for _ in range(3)]
    q=list(x)
    def against(vector,j):
        return sum((v*g for v,g in zip(vector,gram[j])),Jet(ZERO))
    def square(vector):
        return sum((v*against(vector,j) for j,v in enumerate(vector)),Jet(ZERO))
    for j in range(3):
        h=(INDEX**2-square(q)).sqrt()
        incoming=h-SLOPE*against(q,j)
        discriminant=incoming*incoming-(1+SLOPE**2)*(INDEX**2-1)
        kick=(INDEX**2-1)/(incoming+discriminant.sqrt())
        axial=h-kick
        glass=(3+SLOPE*against(x,j))/incoming
        x=[u+glass*v for u,v in zip(x,q)]
        gap=GAP if j<2 else DISTANCE
        air=(gap-SLOPE*against(x,j))/axial
        q[j]=q[j]+SLOPE*kick
        x=[u+air*v for u,v in zip(x,q)]
    return square(x)


def full_triple_field(parts=1):
    """Prove the true maximum at co-alignment using the enlarged Gram cube."""
    cells=[CTX.interval(Q(2*i,parts)-1,Q(2*i+2,parts)-1) for i in range(parts)]
    minima=[None]*3
    for values in product(cells,repeat=3):
        for k in range(3):
            cosines=[Jet(v,(ONE if k==j else ZERO,ZERO)) for j,v in enumerate(values)]
            derivative=gram_radius2(cosines).d[0].lower
            minima[k]=derivative if minima[k] is None else min(minima[k],derivative)
    if min(minima)<=0:
        raise ArithmeticError("squared radius monotonicity not established on the Gram cube")
    (x,y),_=trace([(ONE,ZERO)]*3,(0,1,2))
    return (x.lower,x.upper),minima


def phase_arc(slot,sign,mid,half):
    """Unit vector and its s derivatives for mount_angle + sign*s."""
    c,s = small_rotor(CTX,CTX.interval(sign*mid/2))
    c,s = c*c-s*s,2*c*s
    b,d = rotate(MOUNTS[slot],0,0)
    delta = CTX.interval(-half,half)
    x,y = b*c-d*s+delta,d*c+b*s+delta
    return Jet(x,(-sign*y,ZERO),(-x,ZERO,ZERO)),Jet(y,(sign*x,ZERO),(-y,ZERO,ZERO))


def shape(mid,half):
    """Park wedge one and move the remaining two in opposite directions."""
    poses = [(Jet(ONE),Jet(ZERO)),phase_arc(1,-1,mid,half),phase_arc(2,1,mid,half)]
    return trace(poses,(0,1,2))


def ring_certificate(start=Q(3,100), stop=Q(6,5), parts=256):
    """All radii, azimuths, and first/second derivatives on the annular branch."""
    if not 0<start<stop<2 or parts<1:
        raise ValueError("expected 0 < start < stop < 2 radians and a positive mesh")
    by_stage=[[Q(0),Q(0)] for _ in range(3)]
    beta_r,beta_rr,r_s_bound,face2=Q(0),Q(0),None,Q(0)
    half = (stop-start)/(2*parts)
    for i in range(parts):
        (x,y),ap = shape(start+(2*i+1)*half,half)
        face2=max(face2,ap)
        # Require x>0 to define a real unwrapped bearing of h on the entire interval.
        if x.v.lo<=0:
            raise ArithmeticError("shape bearing may cross the selected angle cut")
        rsq = x*x+y*y
        r = rsq.sqrt()
        if r.d[0].lo<=0:
            raise ArithmeticError("shape radius monotonicity was not certified")
        r_s_bound = r.d[0].lower if r_s_bound is None else min(r_s_bound,r.d[0].lower)
        beta_s = (x.v*y.d[0]-y.v*x.d[0])/rsq.v
        beta_ss = (x.v*y.h[0]-y.v*x.h[0])/rsq.v-beta_s*rsq.d[0]/rsq.v
        for j,advance in enumerate((0,-1,1)):
            g = (advance-beta_s)/r.d[0]
            gg = (-beta_ss-g*r.h[0])/(r.d[0]*r.d[0])
            if j==0:
                beta_r,beta_rr=max(beta_r,magnitude(g)),max(beta_rr,magnitude(gg))
            inv_r = 1/r.v.lower
            L=norm2_upper([magnitude(g),inv_r])
            C=inv_r**2+max(magnitude(gg),magnitude(g)*inv_r)
            by_stage[j][0],by_stage[j][1]=max(by_stage[j][0],L),max(by_stage[j][1],C)
    def at(s):
        (x,y),_ = shape(s,Q(0))
        return (x.v*x.v+y.v*y.v).sqrt()
    return dict(inner=at(start).upper,outer=at(stop).lower,first=max(a for a,_ in by_stage),
                second=max(b for _,b in by_stage),bearing_first=beta_r,bearing_second=beta_rr,
                radial_slope=r_s_bound,face2=face2)


def _torus_cells(axis,subdivisions):
    half=Q(4,5*subdivisions)
    for c0,s0 in ((1,0),(0,1),(-1,0),(0,-1)):
        for i in range(subdivisions):
            mid=-Q(4,5)+(2*i+1)*half
            c,s=rotate(Q(0),mid,half)
            c,s=c*c0-s*s0,s*c0+c*s0
            dc,ds,hc,hs=[ZERO,ZERO],[ZERO,ZERO],[ZERO,ZERO,ZERO],[ZERO,ZERO,ZERO]
            dc[axis],ds[axis],hc[2*axis],hs[2*axis]=-s,c,-c,-s
            yield (Jet(c,dc,hc),Jet(s,ds,hs))


def global_forward(subdivisions=4):
    """Lipschitz constant, max phase norm to Euclidean spot, over every triple configuration."""
    K,aperture=Q(0),Q(0)
    for u,v in product(_torus_cells(0,subdivisions),_torus_cells(1,subdivisions)):
        (x,y),ap=trace(((Jet(ONE),Jet(ZERO)),u,v),(0,1,2))
        aperture=max(aperture,ap)
        cols=((-y.v-x.d[0]-x.d[1],x.v-y.d[0]-y.d[1]),(x.d[0],y.d[0]),(x.d[1],y.d[1]))
        K=max(K,sum(norm2_upper([magnitude(a),magnitude(b)]) for a,b in cols))
    return K,aperture


def fixed_first_disk(radius=Q(5,2),subdivisions=24):
    """A global inverse sheet with wedge one parked, by a proper covering.

    Check every input on the two-torus. Each output cell is separated from
    the requested disk or has nonsingular Jacobian with rigorous bounds.
    The central section supplies the required initial zero in the image.
    """
    if radius<=0 or subdivisions<1:
        raise ValueError("expected a positive disk radius and subdivision count")
    units1,units2=list(_torus_cells(0,subdivisions)),list(_torus_cells(1,subdivisions))
    speed,curvature,face2=Q(0),Q(0),Q(0)
    determinant = None
    regular = 0
    for u in units1:
        for v in units2:
            poses=((ONE,ZERO),(u[0].v,u[1].v),(v[0].v,v[1].v))
            xy,ap=trace(poses,(0,1,2))
            face2=max(face2,ap)
            if sum(max(Q(0),z.lower,-z.upper)**2 for z in xy)>radius**2:
                continue
            (x,y),_=trace(((Jet(ONE),Jet(ZERO)),u,v),(0,1,2))
            a,b=x.d
            c,d=y.d
            det=a*d-b*c
            minimum=max(det.lower,-det.upper)
            if minimum<=0:
                raise ArithmeticError("determinant includes zero; refine the angular cover")
            determinant=minimum if determinant is None else min(determinant,minimum)
            inverse=((d/det,-b/det),(-c/det,a/det))
            L=max(norm2_upper([magnitude(z) for z in row]) for row in inverse)
            speed=max(speed,L)
            for k,l in inverse:
                h=[magnitude(k*x.h[i]+l*y.h[i]) for i in range(3)]
                curvature=max(curvature,(h[0]+2*h[1]+h[2])*L**2)
            regular+=1
    if not regular:
        raise ArithmeticError("disk preimage not verified")
    return dict(radius=radius,first=speed,second=curvature,det_abs_lower=determinant,
                face2=face2,boxes=(4*subdivisions)**2,regular_boxes=regular)


def report():
    pairs={}
    for active in combinations(range(3),2):
        field=pair_field(active)
        pairs[str(tuple(i+1 for i in active))]={k:[outward(v[0],"down"),outward(v[1],"up")]
                                                 for k,v in field.items() if k in ("inner","outer")}
        pairs[str(tuple(i+1 for i in active))]["min_d_radius2_d_cosine"]=outward(field["slope"],"down")
    ring=ring_certificate()
    center = fixed_first_disk()
    K,ap=global_forward()
    maximum,slopes=full_triple_field()
    return dict(pairs=pairs,ring={k:outward(v,"down" if k in ("outer","radial_slope") else "up")
                                  for k,v in ring.items()},
                triple_native_outer_mm=[outward(maximum[0],"down"),outward(maximum[1],"up")],
                triple_gram_partial_lower=[outward(v,"down") for v in slopes],
                central_disk={k:outward(v,"down" if k=="det_abs_lower" else "up")
                              for k,v in center.items()},
                global_forward_lipschitz=outward(K,"up"),global_face_radius_squared=outward(ap,"up"))


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
