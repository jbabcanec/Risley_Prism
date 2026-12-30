"""Rigorous fourth-order optical remainder envelopes in wedge scale.

This evaluates interval Taylor COEFFICIENTS over all rotor states u_i in[-1,1].
It never generates/fits an observation record.  If A=epsilon*alpha, the fifth
coefficient of the exact ray map expanded about every tau in[0,epsilon]
bounds the fourth-order remainder by M5*epsilon**5.  Interval shape AD also
bounds its twelve parameter derivatives.  Arithmetic follows ivx A-fp;
no trigonometric library calls or statistical assumptions are needed.
"""
from __future__ import annotations

import numpy as np

from .ivx import IvDual, MarginError, ihi, mmul


class _Series:
    """Taylor coefficients a_k=f^(k)/k!, each an interval dual number."""
    def __init__(self, coefficients):
        self.c = tuple(coefficients)
        self.degree = len(self.c)-1
        self.K = self.c[0].K

    @classmethod
    def constant(cls, value, degree, K):
        value = value if isinstance(value, IvDual) else IvDual.const(value, K)
        return cls([value]+[IvDual.const(0., K) for _ in range(degree)])

    def lift(self, value):
        return value if isinstance(value, _Series) else self.constant(value, self.degree, self.K)

    def __add__(self, value):
        value=self.lift(value)
        return _Series([a+b for a,b in zip(self.c,value.c)])

    __radd__=__add__

    def __neg__(self):
        return _Series([-a for a in self.c])

    def __sub__(self, value):
        return self+-self.lift(value)

    def __rsub__(self, value):
        return self.lift(value)+-self

    def __mul__(self, value):
        value=self.lift(value)
        return _Series([sum((self.c[i]*value.c[k-i] for i in range(k+1)),
                            IvDual.const(0., self.K)) for k in range(self.degree+1)])

    __rmul__=__mul__

    def reciprocal(self):
        coefficients=[1/self.c[0]]
        for k in range(1,self.degree+1):
            total=sum((self.c[i]*coefficients[k-i] for i in range(1,k+1)),
                      IvDual.const(0.,self.K))
            coefficients.append(-total/self.c[0])
        return _Series(coefficients)

    def __truediv__(self,value):
        return self*self.lift(value).reciprocal()

    def __rtruediv__(self,value):
        return self.lift(value)*self.reciprocal()

    def sqrt(self, name='sqrt'):
        coefficients=[self.c[0].sqrt(name)]
        for k in range(1,self.degree+1):
            total=sum((coefficients[i]*coefficients[k-i] for i in range(1,k)),
                      IvDual.const(0.,self.K))
            coefficients.append((self.c[k]-total)/(2*coefficients[0]))
        return _Series(coefficients)


def _positive(series, name, margins):
    lower=float(np.min(series.c[0].lower()))
    margins[name]=min(margins.get(name, np.inf),lower)
    if lower <= 0:
        raise MarginError(name,lower)
    return series


def _axis_series(params, tau, rotors, axis, margins):
    degree,K=tau.degree,tau.K
    shape=[_Series.constant(p,degree,K) for p in params]
    amplitudes,glass=shape[:3],shape[3:6]
    distance,gap=shape[6:8]
    air=shape[10+axis]
    vertical=_positive(1-air*air,'incoming_vertical_squared',margins).sqrt()
    position=shape[8+axis]+6*air/vertical
    for i,(index,length) in enumerate(zip(glass,(gap,gap,distance))):
        sine=tau*amplitudes[i]*rotors[i]
        cosine=_positive(1-sine*sine,'face_cosine_squared',margins).sqrt()
        glass_vertical=_positive(index*index-air*air,'glass_vertical_squared',margins).sqrt()
        glass_tangent=air/glass_vertical
        tangential=air*cosine+glass_vertical*sine
        exit_normal=_positive(1-tangential*tangential,'exit_TIR_margin',margins).sqrt()
        internal_normal=glass_vertical*cosine-air*sine
        _positive(internal_normal,'internal_normal',margins)
        # Rationalize the exact Snell increment. If T=internal_normal and
        # R=exit_normal then T²-R²=n²-1, so out=air+s*(T-R) below retains
        # physical cancellation in interval Taylor coefficients.
        increment=(index*index-1)*sine/(internal_normal+exit_normal)
        outgoing=air+increment
        # The transmitted vector's actual vertical component selects the
        # forward branch. Positive sqrt(1-outgoing²) alone would not do so.
        exit_vertical=tangential*sine+exit_normal*cosine
        _positive(exit_vertical,'exit_forward_vertical',margins)
        outgoing_vertical=_positive(1-outgoing*outgoing,'outgoing_vertical_squared',margins).sqrt()
        outgoing_tangent=outgoing/outgoing_vertical
        face_tangent=sine/cosine
        den=_positive(1-face_tangent*glass_tangent,'entry_to_exit_denominator',margins)
        position=((position+3*glass_tangent)*(1-face_tangent*outgoing_tangent)/den
                  +length*outgoing_tangent)
        air=outgoing
    return position


def optical_taylor_tail_box(center, radii, epsilon, *, shape_derivatives=True,
                            rotor_derivatives=True, rotor_centers=None, rotor_radii=None):
    """Enclose F's fourth-order wedge-scale remainder and shape derivatives.

    Shape order: alpha1..3,n1..3,d,g,px,py,sigma_x,sigma_y.  The actual wedge
    sines are epsilon*alpha. All phases/times are included by the default
    independent rotor enclosure[-1,1]^3.  No source/beam coordinate is silently
    calibrated; supplied radii define the explicitly bounded family.

    This supplies one ingredient for the constructive proof. It does not
    certify the rotor initializer, inverse basin, or complete defect map.
    """
    center,radii=np.asarray(center,float),np.asarray(radii,float)
    if center.shape!=(12,) or radii.shape!=(12,) or not np.isfinite(np.r_[center,radii]).all() or np.any(radii<0):
        raise ValueError('Expected finite twelve-coordinate center and nonnegative radii')
    if (not np.isscalar(epsilon) or not np.isfinite(epsilon)
            or not 2*np.finfo(float).tiny<=epsilon<=1):
        raise ValueError('Expected wedge scale epsilon in[2*smallest_normal_float,1]')
    # Endpoints use outward arithmetic in every later operation; these tests
    # are input-domain refusals, not the proof of the physical margins.
    if np.any(center[3:6]-radii[3:6]<=1) or np.any(center[6:8]-radii[6:8]<=0):
        raise ValueError('Expected positive native glasses and propagation lengths')
    K=15 if rotor_derivatives else (12 if shape_derivatives else 0)
    params=[IvDual.param(c,r,i,K) if shape_derivatives else IvDual.const(c,K,r)
            for i,(c,r) in enumerate(zip(center,radii))]
    if rotor_centers is None and rotor_radii is None:
        rotor_centers,rotor_radii=np.zeros(3),np.ones(3)
    rotor_centers,rotor_radii=np.asarray(rotor_centers,float),np.asarray(rotor_radii,float)
    if rotor_centers.shape!=(3,) or rotor_radii.shape!=(3,) or not np.isfinite(np.r_[rotor_centers,rotor_radii]).all() or np.any(rotor_radii<0):
        raise ValueError('Expected three finite rotor centers and nonnegative radii')
    if np.any(np.abs(rotor_centers)+rotor_radii>1):
        raise ValueError('Rotor-state enclosures must lie within[-1,1]')
    rotors=[IvDual.param(c,r,12+i,K) if rotor_derivatives else IvDual.const(c,K,r)
            for i,(c,r) in enumerate(zip(rotor_centers,rotor_radii))]
    # Division by2 is exact for these finite positive normal epsilon values.
    tau=_Series([IvDual.const(epsilon/2,K,epsilon/2),IvDual.const(1.,K)]
                +[IvDual.const(0.,K) for _ in range(4)])
    margins={}
    outputs=[_axis_series(params,tau,rotors,axis,margins) for axis in range(2)]
    fifth=np.array([float(ihi(np.abs(out.c[5].vm),out.c[5].vr)[0]) for out in outputs])
    derivative=(np.array([ihi(np.abs(out.c[5].gm[:12,0]),out.c[5].gr[:12,0]) for out in outputs])
                if shape_derivatives else np.zeros((2,0)))
    shape_bound=(np.array([ihi(np.abs(out.c[0].gm[:12,0]),out.c[0].gr[:12,0]) for out in outputs])
                 if shape_derivatives else np.zeros((2,0)))
    rotor_bound=(np.array([ihi(np.abs(out.c[0].gm[12:15,0]),out.c[0].gr[12:15,0]) for out in outputs])
                 if rotor_derivatives else np.zeros((2,0)))
    fifth_rotor=(np.array([ihi(np.abs(out.c[5].gm[12:15,0]),out.c[5].gr[12:15,0]) for out in outputs])
                 if rotor_derivatives else np.zeros((2,0)))
    # Compute epsilon^5 through rigorous scalar interval multiplication.
    ep=IvDual.const(float(epsilon),0)
    power=ep*ep*ep*ep*ep
    tail_mid,tail_rad=mmul(fifth,np.zeros_like(fifth),power.vm,power.vr)
    tail=ihi(tail_mid,tail_rad)
    dmid,drad=mmul(derivative,np.zeros_like(derivative),power.vm,power.vr)
    derivative_tail=ihi(dmid,drad)
    rmid,rrad=mmul(fifth_rotor,np.zeros_like(fifth_rotor),power.vm,power.vr)
    rotor_tail=ihi(rmid,rrad)
    return dict(status='ENCLOSED_TAYLOR_TAIL',epsilon=float(epsilon),
                fifth_coefficient_abs_bound=fifth,
                fourth_order_remainder_abs_bound=tail,
                fifth_shape_derivative_abs_bound=derivative,
                shape_derivative_abs_bound=shape_bound,
                remainder_shape_derivative_abs_bound=derivative_tail,
                rotor_state_derivative_abs_bound=rotor_bound,
                fifth_rotor_derivative_abs_bound=fifth_rotor,
                remainder_rotor_derivative_abs_bound=rotor_tail,
                physical_margins=margins,center=center,radii=radii,
                rotor_centers=rotor_centers,rotor_radii=rotor_radii,
                arithmetic_assumptions='ivx A-fp; no trigonometric calls',
                full_recovery_certified=False,
                scope='Uniform analytic Taylor-coefficient enclosure; no observation record evaluated')


def timestamp_error_bound(tail_enclosure, speed_magnitude_bounds, timestamp_error):
    """Transfer bounded timestamp error to position error on the same family.

    For each axis, |dF/dt| <=2*pi sum_i |N_i| |dF/du_i|. The elementary
    bound2*pi<8 avoids an additional transcendental arithmetic assumption.
    All intermediate times are covered because rotor bounds span[-1,1]^3.
    """
    speeds=np.asarray(speed_magnitude_bounds,float)
    if speeds.shape!=(3,) or not np.isfinite(speeds).all() or np.any(speeds<0):
        raise ValueError('Expected three nonnegative finite speed magnitude upper bounds')
    if not np.isscalar(timestamp_error) or not np.isfinite(timestamp_error) or timestamp_error<0:
        raise ValueError('Expected finite nonnegative timestamp uncertainty')
    if (np.any(np.asarray(tail_enclosure['rotor_centers'])!=0)
            or np.any(np.asarray(tail_enclosure['rotor_radii'])!=1)):
        raise ValueError('Timestamp transfer requires the full[-1,1]^3 rotor-state envelope')
    derivative=np.asarray(tail_enclosure['rotor_state_derivative_abs_bound'],float)
    if derivative.shape!=(2,3):
        raise ValueError('The envelope must include all three rotor-state derivatives')
    result=[]
    for axis in range(2):
        speed_bound=IvDual.const(0.,0)
        for j in range(3):
            speed_bound += IvDual.const(float(derivative[axis,j]),0)*float(speeds[j])*8.
        error_bound=speed_bound*float(timestamp_error)
        result.append(dict(velocity_abs_bound=float(speed_bound.upper()[0]),
                           timestamp_position_error_bound=float(error_bound.upper()[0])))
    return result
