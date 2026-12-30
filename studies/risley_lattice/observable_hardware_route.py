"""Global hardware coordinates based on flat optical Taylor observables.

Five scalar observables (two constants and three linears on one axis)
eliminate all wedge sines and both source positions. Seven physical free
coordinates remain. This is an exact coordinate change, NOT extraction of
Taylor coefficients from a finite scan or a full compatibility solver.
"""
from fractions import Fraction as F
from math import sqrt as float_sqrt


FREE_NAMES=('n1','n2','n3','d','g','t_x','t_y')
OBSERVABLE_NAMES=('constant_x','constant_y','linear_x1','linear_x2','linear_x3')
GAIN_LOWER=F(160,13)
TANGENT_OUTER=F(7,15)
FLAT_UPSTREAM_POSITION_UPPER=F(4981,200)  # 24.905 <25
BEAM_RATIO_SLOPE_TIMES_DISTANCE_LOWER=F(3,20)
BEAM_RATIO_CONSTANT_DERIVATIVE_TIMES_DISTANCE_SQUARED_UPPER=F(5)


def _axis_geometry(indices,distance,gap,tangent,constant,*,sqrt=float_sqrt):
    """Exact formulas; sqrt may be a rational/symbolic implementation."""
    t=tangent;H=1+t*t
    k=tuple(sqrt(n*n+(n*n-1)*t*t) for n in indices)
    source=constant-t*(6+2*gap+distance+sum(3/kk for kk in k))
    upstream=[];gains=[]
    for i in range(3):
        air=distance+(2-i)*gap
        Q=constant-t*(air+sum(3/kj for kj in k[i+1:]))
        gain=(k[i]-1)*(air*H+sum(3*(kj*kj+t*t)/(kj*kj*kj) for kj in k[i+1:])
                        -Q*t/k[i])
        upstream.append(Q);gains.append(gain)
    return dict(source=source,effective_indices=k,leading_gains=tuple(gains),
                upstream_flat_positions=tuple(upstream),beam_sine=t/sqrt(H))


def hardware_from_observables(constants,linears_x,free,*,sqrt=float_sqrt):
    """Reconstruct all12 physical coordinates from five observables + seven.

    All quantities denote flat Taylor coefficients, not finite-grid Fourier
    peaks. A zero wedge is allowed. Candidate source/wedge prior feasibility
    must be checked after reconstruction; it is not imposed by clipping.
    """
    if len(constants)!=2 or len(linears_x)!=3 or len(free)!=7:
        raise ValueError('Expected two constants, three linears and seven free coordinates')
    n=tuple(free[:3]);d,g,tx,ty=free[3:]
    if any(v<=1 for v in n) or d<=0 or g<=0:
        raise ValueError('Expected glasses>1 and positive geometry')
    axes=tuple(_axis_geometry(n,d,g,t,C,sqrt=sqrt) for t,C in zip((tx,ty),constants))
    gx=axes[0]['leading_gains']
    if any(v<=0 for v in gx):
        raise ValueError('This observable tuple leaves the positive-gain physical chart')
    A=tuple(l/gain for l,gain in zip(linears_x,gx))
    shape=A+n+(d,g,axes[0]['source'],axes[1]['source'],axes[0]['beam_sine'],axes[1]['beam_sine'])
    return dict(shape=shape,free_coordinates=tuple(free),observable_constants=tuple(constants),
                observable_linears_x=tuple(linears_x),axes=axes,
                predicted_linears_y=tuple(a*gain for a,gain in zip(A,axes[1]['leading_gains'])),
                divided_by_any_observed_wedge_or_source=False,
                flat_taylor_coefficients_required=True,
                finite_record_extraction_certified=False)


def hardware_observables(shape,*,sqrt=float_sqrt):
    """Compute only the two constants and six flat leading coefficients."""
    if len(shape)!=12:raise ValueError('Expected twelve physical shape coordinates')
    A,n=tuple(shape[:3]),tuple(shape[3:6]);d,g=shape[6:8]
    constants=[];linears=[];tangents=[]
    for p,sigma in zip(shape[8:10],shape[10:12]):
        t=sigma/sqrt(1-sigma*sigma)
        k=tuple(sqrt(nn*nn+(nn*nn-1)*t*t) for nn in n)
        C=p+t*(6+2*g+d+sum(3/kk for kk in k))
        geom=_axis_geometry(n,d,g,t,C,sqrt=sqrt)
        constants.append(C);linears.append(tuple(a*b for a,b in zip(A,geom['leading_gains'])))
        tangents.append(t)
    return dict(constants=tuple(constants),linears=tuple(linears),
                free_coordinates=n+(d,g)+tuple(tangents))


def source_and_wedge_prior_flags(reconstruction,*,wedge_sine_outer=F(31,100)):
    """Exact rational outer-prior screening; no replacement by clipped values.

    The sine bound .31 is a strict outer enlargement of the native18deg
    wedge prior. Final native endpoint membership needs the exact endpoints.
    """
    shape=reconstruction['shape'];free=reconstruction['free_coordinates']
    prior=(all(F(13,10)<=n<=F(181,100) for n in shape[3:6])
           and 50<=shape[6]<=200 and 2<=shape[7]<=15
           and all(abs(t)<=TANGENT_OUTER for t in free[5:])
           and all(abs(p)<=5 for p in shape[8:10]))
    return dict(in_source_geometry_beam_outer_prior=prior,
                wedge_sines_in_native_outer_enlargement=all(abs(a)<=wedge_sine_outer for a in shape[:3]),
                every_gain_at_least_global_lower=(all(g>=GAIN_LOWER for axis in reconstruction['axes']
                                                       for g in axis['leading_gains']) if prior else None),
                global_gain_lower=GAIN_LOWER)


def reduced_cubic_coefficients(constants,linears_x,free):
    """Floating coefficient-only forward chart with seven nonlinear unknowns.

    The five defining Taylor coefficients are identities; the remaining35
    coefficient equations retain all physical constraints. This function
    neither fits coefficients nor evaluates an optical observation record.
    """
    import numpy as np
    from .physical_jet import physical_cubic_jet
    result=hardware_from_observables(constants,linears_x,free)
    coefficients=physical_cubic_jet(np.asarray(result['shape'],float)).reshape(-1)
    selected=(0,1,2,3,20)
    remaining=tuple(i for i in range(40) if i not in selected)
    return dict(reconstruction=result,all_coefficients=coefficients,
                remaining_indices=remaining,remaining_coefficients=coefficients[list(remaining)],
                nonlinear_free_dimension=7,original_physical_dimension=12,
                optical_record_evaluations=0,compatibility_certified=False)


def enclose_hardware_from_observable_boxes(constants,linears_x,free,*,bits=160):
    """Enclose the physical feasible fiber of five coefficient intervals.

    Each input is a (lower,upper) pair of exact rationals/binary numbers.
    Intersections use the original source/geometry/glass/beam prior's stated
    rational OUTER enlargement. They preserve every physically feasible
    member but need not prove that any member exists. No local center enters.
    A false feasible_possible result is a valid exclusion; true is not an
    existence certificate. The coefficient intervals must already enclose
    the flat Taylor quantities; this routine does not create them from data.
    """
    from .validated_arithmetic import DyadicContext
    if len(constants)!=2 or len(linears_x)!=3 or len(free)!=7:
        raise ValueError('Expected interval pairs for two constants, three linears and seven free coordinates')
    ctx=DyadicContext(bits)
    def interval(pair):
        if len(pair)!=2:raise ValueError('Expected lower,upper interval pairs')
        return ctx.interval(*pair)
    class EmptyFiber(Exception):pass
    def intersect(x,lower,upper):
        lo=max(x.lower,F(lower));hi=min(x.upper,F(upper))
        if lo>hi:raise EmptyFiber()
        return ctx.interval(lo,hi)
    def square(x):
        return ctx.interval(0 if x.lower<=0<=x.upper else min(x.lower*x.lower,x.upper*x.upper),
                            max(x.lower*x.lower,x.upper*x.upper))
    def pair(x):return (x.lower,x.upper)
    try:
        C=tuple(map(interval,constants));L=tuple(map(interval,linears_x))
        v=tuple(map(interval,free))
        n=tuple(intersect(nn,F(13,10),F(181,100)) for nn in v[:3])
        d,g=intersect(v[3],50,200),intersect(v[4],2,15)
        tangents=tuple(intersect(t,-TANGENT_OUTER,TANGENT_OUTER) for t in v[5:])
        axes=[]
        for cc,t in zip(C,tangents):
            tt=square(t);H=1+tt
            k=tuple((square(nn)+(square(nn)-1)*tt).sqrt() for nn in n)
            p=intersect(cc-t*(6+2*g+d+sum(3/kk for kk in k)),-5,5)
            gains=[];positions=[]
            for i in range(3):
                air=d+(2-i)*g
                q_output=cc-t*(air+sum(3/kj for kj in k[i+1:]))
                q_source=p+t*(6+i*g+sum(3/kj for kj in k[:i+1]))
                q=intersect(q_output,max(q_source.lower,-FLAT_UPSTREAM_POSITION_UPPER),
                                      min(q_source.upper,FLAT_UPSTREAM_POSITION_UPPER))
                gain=(k[i]-1)*(air*H+sum(3*(square(kj)+tt)/(kj*kj*kj) for kj in k[i+1:])-q*t/k[i])
                # The global lower bound holds on the constrained physical
                # fiber even when uncorrelated interval evaluation loses it.
                gain=intersect(gain,GAIN_LOWER,gain.upper)
                gains.append(gain);positions.append(q)
            axes.append(dict(source=p,beam_sine=t/H.sqrt(),gains=tuple(gains),positions=tuple(positions)))
        A=tuple(intersect(l/gg,-F(31,100),F(31,100)) for l,gg in zip(L,axes[0]['gains']))
        shape=A+n+(d,g,axes[0]['source'],axes[1]['source'],axes[0]['beam_sine'],axes[1]['beam_sine'])
        return dict(feasible_possible=True,existence_certified=False,
                    shape_intervals=tuple(map(pair,shape)),
                    leading_gain_intervals=tuple(tuple(map(pair,a['gains'])) for a in axes),
                    predicted_y_linear_intervals=tuple(pair(a*b) for a,b in zip(A,axes[1]['gains'])),
                    data_wedge_abs_upper=tuple(min(F(31,100),max(abs(l.lower),abs(l.upper))/GAIN_LOWER) for l in L),
                    coefficient_extraction_certified=False,optical_record_evaluations=0)
    except EmptyFiber:
        return dict(feasible_possible=False,existence_certified=False,
                    exclusion='No member survives a necessary physical outer-prior constraint',
                    coefficient_extraction_certified=False,optical_record_evaluations=0)


def last_pure_coefficients(A,index_ratio,distance,tangent,constant):
    """Exact last-only linear/quadratic/cubic coefficients at arbitrary beam.

    index_ratio=k=sqrt(n3^2+(n3^2-1)*t^2); constant is the observed zero-
    wedge output. Every upstream physical variable has been absorbed into
    this constant. The formulas are rational in A,k,d,t,C.
    """
    k,d,t,C=index_ratio,distance,tangent,constant
    c=k-1;H=1+t*t;Q=C-d*t
    linear=A*c*(d*H-Q*t/k)
    quadratic=A*A*c*(d*t*H*(3*k-1)/2-Q*(H+t*t/(k*k)))
    cubic=A*A*A*c/2*(d*H*(k*k-k+1+t*t*k*(5*k-3))
        -Q*t*(H*(3*k-1)+(2*H+1)/k+2*t*t/(k*k*k)))
    return linear,quadratic,cubic


def normal_last_index_invariant(constant,linear,quadratic,cubic):
    """Normal-beam source-assisted invariant; no noisy/global-beam claim.

    Its value is n+1/(n-1), strictly decreasing throughout native n<2.
    Here the observable source constant and quadratic must be nonzero.
    """
    if linear==0 or quadratic==0:raise ValueError('This normal-source chart is degenerate')
    return -2*constant*cubic/(linear*quadratic)


def last_quadratic_ratio(index,distance,tangent,constant,*,sqrt=float_sqrt):
    """q33/l3^2, with the nonzero last wedge eliminated exactly."""
    n,d,t,C=index,distance,tangent,constant
    H=1+t*t;k=sqrt(n*n+(n*n-1)*t*t);w=C/d-t
    return (t*H*(3*k-1)/2-w*(H+t*t/(k*k)))/((k-1)*(H-w*t/k)**2*d)


def last_cubic_ratio(index,distance,tangent,constant,*,sqrt=float_sqrt):
    """c003/l3^3, with the nonzero last wedge eliminated exactly."""
    n,d,t,C=index,distance,tangent,constant
    H=1+t*t;k=sqrt(n*n+(n*n-1)*t*t);w=C/d-t
    return (H*(k*k-k+1+t*t*k*(5*k-3))
            -w*t*(H*(3*k-1)+(2*H+1)/k+2*t*t/(k*k*k)))/(
                2*(k-1)**2*(H-w*t/k)**3*d*d)


def isolate_last_beam_tangent(index,distance,constant,ratio,*,
                              width=F(1,10**20),bits=160,max_steps=256):
    """Validated scalar beam enclosure at fixed glass/distance/observables.

    Inputs are exact rational values, not floating optical samples. The
    quadratic/linear-squared ratio presupposes a nonzero last wedge. The
    monotone search covers the full beam range and the necessary |C-dt|<=25
    strip. Every admissible root is enclosed. Existence is separately marked
    because an endpoint can coincide with the target inside arithmetic width.
    """
    from .validated_arithmetic import DyadicContext
    n,d,C,r=map(F,(index,distance,constant,ratio));tol=F(width)
    if not F(13,10)<=n<=F(181,100) or not 50<=d<=200 or tol<=0:
        raise ValueError('Expected native glass/distance outer ranges and positive width')
    if not isinstance(max_steps,int) or max_steps<1:raise ValueError('Invalid bisection step cap')
    ctx=DyadicContext(bits)
    def evaluate(t):
        nn,dd,cc,tt=map(ctx.interval,(n,d,C,t))
        H=1+tt*tt;k=(nn*nn+(nn*nn-1)*tt*tt).sqrt();w=cc/dd-tt
        B=tt*H*(3*k-1)/2-w*(H+tt*tt/(k*k));D=H-w*tt/k
        return B/((k-1)*D*D*dd)
    lo=max(-TANGENT_OUTER,(C-25)/d);hi=min(TANGENT_OUTER,(C+25)/d)
    if lo>hi:return dict(root_possible=False,reason='Empty physical beam/position strip')
    vlo,vhi=evaluate(lo),evaluate(hi)
    if r<vlo.lower or r>vhi.upper:
        return dict(root_possible=False,reason='Observed ratio outside the monotone physical range')
    exists=vlo.upper<=r<=vhi.lower
    slope=BEAM_RATIO_SLOPE_TIMES_DISTANCE_LOWER/d
    iterations=0
    while hi-lo>tol and iterations<max_steps:
        mid=(lo+hi)/2;v=evaluate(mid);iterations+=1
        if v.upper<r:lo=mid
        elif v.lower>r:hi=mid
        else:
            radius=max(r-v.lower,v.upper-r)/slope
            old_width=hi-lo;lo=max(lo,mid-radius);hi=min(hi,mid+radius)
            if hi-lo>=old_width:break
    return dict(root_possible=True,root_interval=(lo,hi),existence_certified=exists,
                unique_if_exists=True,width_target_met=hi-lo<=tol,
                bisection_steps=iterations,ratio_to_tangent_lipschitz=1/slope,
                constant_to_tangent_lipschitz=F(100,3)/d,
                local_beam_center_used=False,arithmetic='outward integer dyadic',
                flat_taylor_coefficients_required=True,optical_record_evaluations=0)


def five_coordinate_hardware_enclosure(constants,linears_x,last_linear_y,
                                      last_quadratics,free,*,bits=160,
                                      beam_width=F(1,10**20)):
    """Reduce physical coefficient feasibility to [n1,n2,n3,d,g].

    The eight input coefficients are the two constants, three x linears,
    last y linear, and last pure quadratics on both axes. Two globally
    monotone scalar equations eliminate both unknown beam tangents. This
    routine encloses candidates for supplied five free physical coordinates;
    it does not choose those coordinates or certify all nonlinear equations.
    """
    if len(free)!=5 or len(constants)!=2 or len(linears_x)!=3 or len(last_quadratics)!=2:
        raise ValueError('Expected five free hardware coordinates and the declared eight observables')
    linear_last=(F(linears_x[2]),F(last_linear_y))
    if any(v==0 for v in linear_last):raise ValueError('Last-wedge beam chart requires nonzero last linears')
    roots=tuple(isolate_last_beam_tangent(free[2],free[3],C,F(q)/(l*l),
                width=beam_width,bits=bits) for C,q,l in zip(constants,last_quadratics,linear_last))
    if any(not r['root_possible'] for r in roots):
        return dict(feasible_possible=False,beam_roots=roots,compatibility_certified=False)
    enclosure=enclose_hardware_from_observable_boxes([(F(v),F(v)) for v in constants],
        [(F(v),F(v)) for v in linears_x],
        [(F(v),F(v)) for v in free]+[r['root_interval'] for r in roots],bits=bits)
    if enclosure['feasible_possible']:
        yl=F(last_linear_y);lo,hi=enclosure['predicted_y_linear_intervals'][2]
        if not lo<=yl<=hi:
            enclosure=dict(feasible_possible=False,exclusion='The two last-wedge readouts disagree')
    return dict(feasible_possible=enclosure['feasible_possible'],beam_roots=roots,
                enclosure=enclosure,nonlinear_free_dimension=5,
                all_twelve_physical_coordinates_retained=True,
                calibrated_beam_or_hardware_center_used=False,
                compatibility_certified=False,flat_taylor_coefficients_required=True,
                optical_record_evaluations=0)
