"""Polynomial-centred preseed and higher Taylor bounds at useful wedge scales.

No optical observation record is evaluated here.  Higher-order envelopes
reuse the independently audited analytic Snell series.  The preseed is an
affine function of observed/projected coefficients and a DECLARED reference
polynomial; the reference is not the unknown true hardware.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from math import isqrt, comb

import numpy as np

from .ivx import IvDual, ihi
from .constructive_tail_bounds import _Series, _axis_series
from .constructive_noise_release import correlated_shape_bound


def higher_order_tail_box(center, radii, epsilon, *, degree=8,
                          shape_derivatives=True, rotor_derivatives=True):
    """Enclose F-T_degree and its shape/rotor derivatives on a full box.

    For fixed shape beta and rotor states u, the (degree+1)st Taylor
    coefficient about every tau in[0,epsilon] is f^(degree+1)/(degree+1)!.
    Its bound times epsilon^(degree+1) is the integral Taylor remainder
    bound.  Shape and rotor AD commute with this finite Taylor expansion.
    These are coefficient/interval evaluations, not optical records.
    """
    center, radii = np.asarray(center,float), np.asarray(radii,float)
    if (center.shape != (12,) or radii.shape != (12,)
            or not np.isfinite(np.r_[center,radii]).all() or np.any(radii<0)):
        raise ValueError('Expected twelve finite coordinates and nonnegative radii')
    if not isinstance(degree,int) or degree < 0 or degree > 16:
        raise ValueError('Expected Taylor degree between zero and sixteen')
    ep=F(epsilon)
    if not 0 < ep <= 1 or F(float(ep)) != ep or float(ep)<2*np.finfo(float).tiny:
        raise ValueError('Expected an exactly representable positive wedge scale')
    if np.any(center[3:6]-radii[3:6]<=1) or np.any(center[6:8]-radii[6:8]<=0):
        raise ValueError('Expected positive glass contrasts and propagation lengths')
    K=15 if rotor_derivatives else (12 if shape_derivatives else 0)
    params=[IvDual.param(c,r,i,K) if shape_derivatives else IvDual.const(c,K,r)
            for i,(c,r) in enumerate(zip(center,radii))]
    rotors=[IvDual.param(0.,1.,12+i,K) if rotor_derivatives else IvDual.const(0.,K,1.)
            for i in range(3)]
    tau=_Series([IvDual.const(float(ep)/2,K,float(ep)/2),IvDual.const(1.,K)]
                +[IvDual.const(0.,K) for _ in range(degree)])
    margins={}
    outputs=[_axis_series(params,tau,rotors,axis,margins) for axis in range(2)]
    power=ep**(degree+1)
    abs_value=lambda x: F(float(ihi(np.abs(x.vm),x.vr)[0]))
    coeff=tuple(abs_value(out.c[degree+1]) for out in outputs)
    shape=tuple(tuple(F(float(v))*power for v in
                ihi(np.abs(out.c[degree+1].gm[:12,0]),out.c[degree+1].gr[:12,0]))
                for out in outputs) if shape_derivatives else ((),())
    rotor=tuple(tuple(F(float(v))*power for v in
                ihi(np.abs(out.c[degree+1].gm[12:15,0]),out.c[degree+1].gr[12:15,0]))
                for out in outputs) if rotor_derivatives else ((),())
    return dict(degree=degree,epsilon=ep,center=tuple(map(F,center)),radii=tuple(map(F,radii)),
                coefficient_abs_bound=coeff,remainder_abs_bound=tuple(c*power for c in coeff),
                remainder_shape_derivative_abs_bound=shape,
                remainder_rotor_derivative_abs_bound=rotor,
                physical_margins=margins,arithmetic_assumptions='ivx A-fp',
                optical_record_evaluations=0,
                scope='Uniform Taylor coefficient and derivative enclosure for independent rotor states')


class _RationalJet:
    """Finite exact rational polynomial algebra, truncated by total degree."""
    def __init__(self, coefficients, degree):
        self.c={p:F(v) for p,v in coefficients.items() if v and sum(p)<=degree}
        self.degree=degree

    @classmethod
    def constant(cls,value,degree):
        return cls({(0,0,0):F(value)},degree)

    def cast(self,value):
        if isinstance(value,_RationalJet):
            if value.degree!=self.degree: raise ValueError('Unequal truncation degrees')
            return value
        return self.constant(value,self.degree)

    def __add__(self,value):
        value=self.cast(value); result=self.c.copy()
        for p,v in value.c.items(): result[p]=result.get(p,F(0))+v
        return _RationalJet(result,self.degree)
    __radd__=__add__
    def __neg__(self): return _RationalJet({p:-v for p,v in self.c.items()},self.degree)
    def __sub__(self,value): return self+-self.cast(value)
    def __rsub__(self,value): return self.cast(value)+-self
    def __mul__(self,value):
        value=self.cast(value); result={}
        for p,a in self.c.items():
            for q,b in value.c.items():
                if sum(p)+sum(q)>self.degree: continue
                k=tuple(x+y for x,y in zip(p,q))
                result[k]=result.get(k,F(0))+a*b
        return _RationalJet(result,self.degree)
    __rmul__=__mul__
    def reciprocal(self):
        base=self.c.get((0,0,0),F(0))
        if not base: raise ValueError('Vanishing formal denominator')
        delta=(self-base)*(1/base)
        result=self.constant(1,self.degree); term=result
        for _ in range(1,self.degree+1):
            term=-term*delta
            if not term.c: break
            result+=term
        return result*(1/base)
    def __truediv__(self,value):
        return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value): return self.reciprocal()*value
    def sqrt(self):
        base=self.c.get((0,0,0),F(0))
        if base<=0: raise ValueError('Nonpositive formal square-root base')
        num,den=isqrt(base.numerator),isqrt(base.denominator)
        if num*num!=base.numerator or den*den!=base.denominator:
            raise ValueError('Reference polynomial requires a rational square-root base')
        delta=(self-base)*(1/base)
        result=self.constant(1,self.degree); term=result; binomial=F(1)
        for k in range(1,self.degree+1):
            term=term*delta
            if not term.c: break
            binomial*=F(3-2*k,2*k)
            result+=binomial*term
        return F(num,den)*result


def normal_reference_polynomial(center, *, degree=8):
    """Exact normalized-wedge Taylor coefficients at a normal reference.

    Inputs are rational or exact binary numbers.  The two axes have the
    same odd polynomial when their source/beam reference coordinates vanish.
    Degree greater than four is kept: its finite-record projection can alias
    into lower coefficients and MUST NOT be replaced by Taylor truncation.
    """
    center=tuple(map(F,center))
    if len(center)!=12 or any(center[8:]):
        raise ValueError('Reference must have zero source and normal beam on both axes')
    if not isinstance(degree,int) or not 0<=degree<=12:
        raise ValueError('Expected degree zero through twelve')
    shape=[_RationalJet.constant(x,degree) for x in center]
    alpha,glass=shape[:3],shape[3:6]
    distance,gap=shape[6:8]
    air=shape[10]; position=shape[8]
    for i,(n,ell) in enumerate(zip(glass,(gap,gap,distance))):
        power=tuple(int(j==i) for j in range(3))
        s=alpha[i]*_RationalJet({power:1},degree)
        co=(1-s*s).sqrt()
        B=(n*n-air*air).sqrt()
        tg=air/B
        tangential=air*co+B*s
        outgoing=air+(n*n-1)*s/(B*co-air*s+(1-tangential*tangential).sqrt())
        tout=outgoing/(1-outgoing*outgoing).sqrt()
        m=s/co
        position=(position+3*tg)*(1-m*tout)/(1-m*tg)+ell*tout
        air=outgoing
    return position.c


def reference_polynomial_value(coefficients, epsilon, rotor_states):
    """Evaluate only the finite reference polynomial, using exact rationals."""
    ep=F(epsilon); u=tuple(map(F,rotor_states))
    if len(u)!=3 or any(abs(x)>1 for x in u):
        raise ValueError('Expected three rotor states in[-1,1]')
    return sum((F(c)*ep**sum(p)*u[0]**p[0]*u[1]**p[1]*u[2]**p[2]
                for p,c in coefficients.items()),F(0))


def project_reference_dft_zero_phase(coefficients,epsilon):
    """Exact native degree4 projection of a reference polynomial, no samples.

    This concrete coefficient-domain evaluator covers the DFT witness and
    zero native phases only.  It sums Gaussian-rational Fourier coefficients
    by bins modulo200 before taking inner products.  Thus every finite-grid
    alias of the degree6/8 reference is retained.  The entry theorem itself
    allows arbitrary phases and a speed neighborhood when the corresponding
    native polynomial projector is supplied.
    """
    from .constructive_noise_release import POWERS4,chebyshev_to_selected_monomials
    ep=F(epsilon);bins=(31,12,1)
    def cmul(a,b): return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
    def ipow(k): return ((F(1),F(0)),(F(0),F(1)),(-F(1),F(0)),(F(0),-F(1)))[k%4]
    def add(d,k,z):
        old=d.get(k,(F(0),F(0)));d[k]=(old[0]+z[0],old[1]+z[1])
    outputs=[]
    for axis in range(2):
        spectral={}
        for p,c in coefficients.items():
            for js in product(*(range(k+1) for k in p)):
                modes=tuple(k-2*j for k,j in zip(p,js))
                factor=F(c)*ep**sum(p)
                for k,j in zip(p,js):factor*=F(comb(k,j),2**k)
                z=(factor,F(0))
                if axis:
                    z=cmul(z,ipow(-sum(p)))
                    if sum(js)%2:z=(-z[0],-z[1])
                add(spectral,sum(k*b for k,b in zip(modes,bins))%200,z)
        cheb=[]
        for p in POWERS4:
            basis={}
            for modes in product(*(((-k,k) if k else (0,)) for k in p)):
                z=(F(1,2**sum(k>0 for k in p)),F(0))
                if axis:z=cmul(z,ipow(-sum(modes)))
                add(basis,sum(k*b for k,b in zip(modes,bins))%200,z)
            inner=(F(0),F(0))
            for k,b in basis.items():
                a=spectral.get(k,(F(0),F(0)))
                t=cmul(a,(b[0],-b[1]));inner=(inner[0]+t[0],inner[1]+t[1])
            assert inner[1]==0,'Real polynomial projection acquired an imaginary part'
            cheb.append(inner[0]*2**sum(k>0 for k in p))
        outputs.append(tuple(sum((F(b)*v for b,v in zip(row,cheb)),F(0))
                             for row in chebyshev_to_selected_monomials()))
    return tuple(outputs)


def affine_preseed_from_projected_data(center,left_inverse,epsilon,
                                      observed_coefficients,reference_coefficients):
    """Finite data-derived affine preseed after the SAME native projector.

    Each input has two axes of twenty selected monomial coefficients.
    Reference coefficients MUST be P[T_degree(reference)] using the same
    rotor design as P[y], including finite-grid aliases; they are not the
    degree-three truncation of the reference Taylor polynomial.
    """
    from .physical_jet import CUBIC_POWERS
    ep=F(epsilon); center=tuple(map(F,center))
    if len(center)!=12 or ep<=0: raise ValueError('Invalid center or wedge scale')
    inputs=[]
    for axis in range(2):
        if len(observed_coefficients[axis])!=20 or len(reference_coefficients[axis])!=20:
            raise ValueError('Expected two axes of twenty projected coefficients')
        inputs.extend((F(a)-F(b))/ep**sum(p) for a,b,p in zip(
            observed_coefficients[axis],reference_coefficients[axis],CUBIC_POWERS))
    if len(left_inverse)!=12 or any(len(row)!=40 for row in left_inverse):
        raise ValueError('Expected a twelve-by-forty preconditioner')
    return tuple(c+sum((F(a)*b for a,b in zip(row,inputs)),F(0))
                 for c,row in zip(center,left_inverse))


def certify_polynomial_preseed(coefficient, physical_tail, reference_tail, *,
                               epsilon, fraction=F(1,2), speed_radius=F(0),
                               effective_record_error=F(0),shape_arithmetic_error=F(0)):
    """Prove affine observed-data entry from an explicit hardware prior.

    effective_record_error includes measurement, rotor mismatch, projection
    arithmetic and polynomial-evaluation error, but excludes the separately
    proved reference Taylor remainder.  shape_arithmetic_error is a bound
    on final preseed arithmetic in the outer-box weighted norm.
    """
    h=F(fraction);eta=F(effective_record_error);arithmetic=F(shape_arithmetic_error)
    if not 0<h<1 or min(eta,arithmetic)<0: raise ValueError('Invalid prior or error allowance')
    if tuple(map(F,coefficient['center']))!=tuple(reference_tail['center']):
        raise ValueError('Polynomial and correction references differ')
    if any(reference_tail['radii']): raise ValueError('Reference tail must be evaluated at the declared point')
    if F(reference_tail['epsilon'])!=F(epsilon): raise ValueError('Reference scale differs')
    full=correlated_shape_bound(coefficient,physical_tail,epsilon=epsilon,speed_radius=speed_radius)
    r=tuple(map(F,coefficient['radii']));q=full['weighted_row_bounds']
    gain=full['projection']['per_axis_noise_gains']
    rho=reference_tail['remainder_abs_bound']
    perturb=tuple(sum(g*(eta+t) for g,t in zip(row,rho))/rr+arithmetic for row,rr in zip(gain,r))
    error_from_truth=tuple(qq*h+v for qq,v in zip(q,perturb))
    seed_radii=tuple(rr*(h+error) for rr,error in zip(r,error_from_truth))
    seed_ratio=max(h+e for e in error_from_truth)
    weighted_gain=max(sum(gg)/rr for gg,rr in zip(gain,r))
    return dict(entry_certified=full['contraction_certified'] and seed_ratio<1,
                epsilon=F(epsilon),reference_degree=reference_tail['degree'],
                estimated_speed_radius=F(speed_radius),prior_fraction=h,
                true_family_radii=tuple(h*rr for rr in r),
                reference_tail_abs_upper=rho,weighted_shape_contraction=full['weighted_contraction_upper'],
                effective_record_error=eta,shape_arithmetic_error=arithmetic,
                seed_radius_about_declared_reference=seed_radii,
                seed_fraction_of_outer_radius=seed_ratio,
                seed_weighted_error_from_unknown_truth=max(error_from_truth),
                per_coordinate_seed_error_from_unknown_truth=tuple(rr*e for rr,e in zip(r,error_from_truth)),
                perturbation_weighted_rows=perturb,weighted_record_gain=weighted_gain,
                available_extra_record_error=min((1-h-qq*h-v)/(sum(gg)/rr)
                    for qq,v,gg,rr in zip(q,perturb,gain,r)),
                all_twelve_shape_coordinates_vary=True,
                supplied_hardware_prior=True,truth_used_by_initializer=False,
                rotor_estimation_certified=False,full18_recovery_certified=False,
                optical_record_evaluations=0,
                scope='Polynomial-centered affine entry conditional on declared hardware prior and rotor discrepancy budget')
