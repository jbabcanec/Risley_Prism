"""Deterministic broad-range localization by centered two-lag Hankel pencils.

The certificate concerns a three-exponential signal plus a bounded arbitrary
remainder. Its physical envelope is a separate input. There are no fixed
unknown-speed centers. The numerical frontend is a proposal implementation;
its floating SVD/eigensolve arithmetic is not a validated execution kernel.
"""
from fractions import Fraction as F

from .constructive_rotor_tolerances import (
    _QI, _sincos, _sqrt_upper, pi_bounds, TIME_VARIANCE, _outward_float,
)


ROWS=90
COLS=91
SHORT_SHIFT=1
LONG_SHIFT=20
SAMPLE_COUNT=200
DT=F(1,20)


def blind_pencil_certificate(normalized_pointwise_error=F(11,1000),*,
                             modulo_one_separation=F(1,5)):
    """Prove finite unordered signed-speed localization on a broad class.

    z_k=c0+epsilon*sum_i a_i exp(2*pi*i*N_i*k/20)+epsilon*e_k,
    with |a_i|>=4.6 and |e_k|<=delta. c0 and the complex phases are arbitrary.
    The class is .3<=|N_i|<=3.5 Hz, pairwise separation>=.5 Hz, and pairwise
    circular distance modulo1 Hz at least the supplied value (default.2Hz).
    Exact inverse execution is assumed.

    Output error is absolute Hz after matching each estimated speed to one
    true speed. It does not identify physical prism order or prove a final
    physical inverse basin. No statistical assumption is used.
    """
    delta=F(normalized_pointwise_error)
    modulo_gap=F(modulo_one_separation)
    if not 0<=delta<=F(11,1000):
        raise ValueError('The remainder exceeds this proved signal class')
    if not 0<modulo_gap<=F(1,3):
        raise ValueError('Expected a feasible positive three-node circular separation')
    pi_lo,pi_hi=pi_bounds()
    pi=_QI.make(pi_lo,pi_hi)
    sin_pair,_=_sincos(pi/F(40))
    sin_dc,_=_sincos(pi*F(3,200))
    if not sin_pair.lo>F(1,13) or not sin_dc.lo>F(1,22):
        raise ArithmeticError('Broad separated Vandermonde bounds failed')
    # ||V_m^*V_m-mI||<=2*13, and ||V_m^*1||^2<=3*22^2.
    # W_m=Q_m V_m therefore has Gram between the following endpoints.
    lower_m=F(ROWS)-26-F(3*22**2,ROWS)
    lower_l=F(COLS)-26-F(3*22**2,COLS)
    upper_m=F(ROWS+26)
    if not F(23,5)**2*lower_m*lower_l>222**2:
        raise ArithmeticError('Signal third singular value lower222 failed')
    signal_lower=F(222)
    # Each centered Hankel noise matrix has operator norm<=sqrt(90*91)delta.
    if ROWS*COLS>=91**2:
        raise ArithmeticError('Noise embedding norm91 failed')
    noise=91*delta
    angle=2*noise/signal_lower
    kappa=_sqrt_upper(upper_m/lower_m)/(1-angle)
    if not kappa<F(8,5):
        raise ArithmeticError('Reduced exact pencil eigenvector conditioning failed')
    # The observed top-three SVD compression A0 has sigma_min>=222-noise.
    # For C_s=B_s B0^-1 and Chat_s=A_s A0^-1,
    # ||Chat_s-C_s||<=(1+kappa)*noise/(222-noise).
    # Resolvent/Neumann inclusion multiplies once more by kappa.
    pencil_difference=F(13,5)*noise/(signal_lower-noise)
    root_radius=F(8,5)*pencil_difference
    if not root_radius<1:
        raise ArithmeticError('Pencil root disk reaches zero')
    short_separation=2*sin_pair.lo
    long_sin,_=_sincos(pi*modulo_gap)
    long_separation=2*long_sin.lo
    if not 2*root_radius<min(short_separation,long_separation):
        raise ArithmeticError('The three root disks are not disjoint')
    short_error=10*root_radius/(pi_lo*(1-root_radius))
    long_error=short_error/20
    # Coarse intervals isolate the correct alias of each long-lag root.
    # A wrong root's nearest1-Hz alias is at least modulo_gap from the target.
    if not 2*(short_error+long_error)<modulo_gap:
        raise ArithmeticError('Coarse/fine interval matching is not unique')
    if not F(7,2)+short_error<10:
        raise ArithmeticError('The short-lag principal argument is ambiguous')
    return dict(sample_count=SAMPLE_COUNT,dt=DT,hankel_shape=(ROWS,COLS),
                pencil_shifts=(SHORT_SHIFT,LONG_SHIFT),
                absolute_speed_min=F(3,10),absolute_speed_max=F(7,2),
                pairwise_speed_separation_min=F(1,2),
                pairwise_modulo_one_separation_min=modulo_gap,
                leading_amplitude_absolute_lower=F(23,5),
                normalized_pointwise_error_upper=delta,
                centered_vandermonde_gram_lower=(lower_m,lower_l),
                centered_vandermonde_left_gram_upper=upper_m,
                signal_third_singular_value_lower=signal_lower,
                hankel_perturbation_norm_upper=noise,
                signal_subspace_sine_upper=angle,
                reduced_pencil_eigenvector_condition_upper=F(8,5),
                computed_eigenvector_condition_upper=kappa,
                reduced_pencil_difference_norm_upper=pencil_difference,
                eigenvalue_disk_radius=root_radius,
                short_lag_node_separation_lower=short_separation,
                long_lag_node_separation_lower=long_separation,
                short_lag_frequency_error_hz_upper=short_error,
                final_frequency_error_hz_upper=long_error,
                alias_matching_margin_hz=modulo_gap-2*(short_error+long_error),
                unknown_speed_centers_used=False,unknown_phases_used=False,
                arbitrary_dc_removed_exactly=True,
                physical_order_recovered=False,
                inverse_execution_arithmetic_certified=False,
                optical_record_evaluations=0,
                proof='Centered Hankel factorization, exact Vandermonde bounds, SVD subspace perturbation, resolvent disks and alias matching',
                scope='Broad separated three-line localization; no full physical inverse or refinement basin claim')


def _double_center(h):
    return h-h.mean(axis=0,keepdims=True)-h.mean(axis=1,keepdims=True)+h.mean()


def centered_two_lag_pencil(record,*,certificate=None):
    """Numerical data-only frontend, returning centers and interval metadata.

    No true frequency, phase, amplitude or wedge scale enters this map.
    If certificate is supplied it must describe a proved remainder class
    containing the record. The returned binary64 centers are not validated
    arithmetic enclosures; the exact-map theorem and implementation status
    are explicitly distinguished in the result.
    """
    import numpy as np
    z=np.asarray(record,complex)
    if z.shape!=(SAMPLE_COUNT,) or not np.isfinite(z).all():
        raise ValueError('Expected200 finite complex native samples')
    cert=blind_pencil_certificate() if certificate is None else certificate
    row=np.arange(ROWS)[:,None]
    col=np.arange(COLS)[None,:]
    h0=_double_center(z[row+col])
    u,s,vh=np.linalg.svd(h0,full_matrices=False)
    if s[2]<=0:
        raise ValueError('Observed Hankel rank is below three')
    left=u[:,:3]
    right=vh.conj().T[:,:3]
    rootsets=[]
    for lag in (SHORT_SHIFT,LONG_SHIFT):
        hs=_double_center(z[row+col+lag])
        reduced=(left.conj().T@hs@right)/s[None,:3]
        roots=np.linalg.eigvals(reduced)
        rootsets.append(roots)
    short=np.angle(rootsets[0])/(2*np.pi*.05)
    coarse=np.sort(short)
    fine=np.angle(rootsets[1])/(2*np.pi)
    e1=float(cert['short_lag_frequency_error_hz_upper'])
    e20=float(cert['final_frequency_error_hz_upper'])
    bound=float(cert['absolute_speed_max'])
    candidates=[]
    for j,f in enumerate(fine):
        for k in range(-5,6):
            value=f+k
            if -bound-e20<=value<=bound+e20:
                candidates.append((j,value))
    matched=[]
    root_indices=[]
    for c in coarse:
        hits=[(j,value) for j,value in candidates if abs(value-c)<=e1+e20]
        if len(hits)!=1:
            raise ValueError('Coarse/fine matching is not unique for this proposal')
        j,value=hits[0]
        matched.append(value)
        root_indices.append(j)
    if len(set(root_indices))!=3:
        raise ValueError('Two coarse roots matched the same long-lag root')
    return dict(frequencies_hz=np.asarray(matched),
                mathematical_exact_map_error_hz_bound=e20,
                short_lag_frequencies_hz=coarse,
                short_lag_roots=rootsets[0],long_lag_roots=rootsets[1],
                observed_hankel_singular_values=s,
                observed_hankel_third_fourth_gap=float(s[2]-s[3]),
                fixed_hankel_rank=3,unknown_speed_centers_used=False,
                physical_order_recovered=False,validated_arithmetic=False)


def physical_three_line_envelope(center,radii,epsilon,*,per_axis_noise=0):
    """Uniform physical three-line remainder from cubic coefficients and R3.

    This evaluates only interval coefficient/Taylor bounds, never an optical
    observation. It replaces the old eps*M2 sup bound by explicit quadratic
    and cubic coefficients. Source DC is left arbitrary and removed by the
    centered pencils. The bound is uniform over all speeds and phases.
    """
    import numpy as np
    from .certify_physical_jet import interval_cubic_jet
    from .physical_jet import CUBIC_POWERS
    from .constructive_preseed_release import higher_order_tail_box
    from .ivx import ihi,ilo,madd,mdiv
    cm0=np.asarray(center,float)
    rr=np.asarray(radii,float)
    ep,noise=F(epsilon),F(per_axis_noise)
    if (cm0.shape!=(12,) or rr.shape!=(12,) or np.any(rr<0)
            or not np.isfinite(np.r_[cm0,rr]).all() or np.any(cm0[10:]!=0)
            or not 0<ep<=1 or F(float(ep))!=ep or noise<0):
        raise ValueError('Expected a finite physical box, zero beam centers and binary-exact positive epsilon')
    cm,cr,jm,jr,_=interval_cubic_jet(cm0,rr)
    tail=higher_order_tail_box(cm0,rr,ep,degree=3,
                              shape_derivatives=False,rotor_derivatives=False)
    axis=[]
    for a in range(2):
        value=F(0)
        for j,p in enumerate(CUBIC_POWERS):
            degree=sum(p)
            if degree>=2:
                value+=F(float(ihi(abs(cm[a,j]),cr[a,j])))*ep**(degree-1)
        value+=tail['remainder_abs_bound'][a]/ep
        axis.append(value)
    leakage=F(0)
    lower=[]
    upper=[]
    for i in range(3):
        mean=mdiv(*madd(cm[0,i+1],cr[0,i+1],cm[1,i+1],cr[1,i+1]),2.,0.)
        lo,hi=F(float(ilo(*mean))),F(float(ihi(*mean)))
        lower.append(lo if lo>0 else -hi if hi<0 else F(0))
        upper.append(max(abs(lo),abs(hi)))
        for a in range(2):
            row,col=a*20+i+1,10+a
            derivative=F(float(ihi(abs(jm[row,col]),jr[row,col])))
            leakage+=derivative*F(float(rr[col]))/2
    polynomial=_sqrt_upper(sum((v*v for v in axis),F(0)))
    noise_normalized=_sqrt_upper(F(2))*noise/ep
    total=polynomial+leakage+noise_normalized
    return dict(center=cm0.tolist(),radii=rr.tolist(),epsilon=ep,
                per_axis_input_error=noise,
                leading_amplitude_absolute_lower=tuple(lower),
                leading_amplitude_absolute_upper=tuple(upper),
                nonlinear_axis_pointwise_bounds=tuple(axis),
                nonlinear_complex_pointwise_bound=polynomial,
                conjugate_linear_pointwise_bound=leakage,
                normalized_input_error_bound=noise_normalized,
                normalized_three_line_pointwise_error_bound=total,
                degree_three_tail=tail,
                arbitrary_zero_wedge_dc_excluded=True,
                speed_and_phase_uniform=True,
                optical_record_evaluations=0,
                arithmetic_assumptions='ivx A-fp coefficient/tail envelopes; exact rational aggregation')


def physical_cubic_three_line_envelope(center,radii,epsilon,*,per_axis_noise=0):
    """Absorb cubic positive fundamentals into free complex main amplitudes.

    Their phases are exactly the physical fundamental phases. Only the
    NONFUNDAMENTAL cubic Fourier coefficients, R3, conjugate first-order
    leakage and supplied input error remain in the deterministic remainder.
    """
    import numpy as np
    from itertools import product
    from math import comb
    from .certify_physical_jet import interval_cubic_jet
    from .physical_jet import CUBIC_POWERS
    from .ivx import madd,msub,mmul,mdiv,ihi,ilo
    base=physical_three_line_envelope(center,radii,epsilon,per_axis_noise=per_axis_noise)
    ep=F(epsilon)
    cm,cr,_,_,_=interval_cubic_jet(np.asarray(center,float),np.asarray(radii,float))
    positives=((1,0,0),(0,1,0),(0,0,1))
    lower=[None]*3;upper=[None]*3
    l1=F(0);coefficients=[]
    for m in product(range(-3,4),repeat=3):
        if not any(m) or sum(map(abs,m))>3:
            continue
        real=(0.,0.);imag=(0.,0.)
        for j,p in enumerate(CUBIC_POWERS):
            if sum(p)<2:continue
            fac=F(1);neg=0
            for pp,mm in zip(p,m):
                if abs(mm)>pp or (pp-mm)%2:
                    fac=F(0);break
                q=(pp-mm)//2
                fac*=F(comb(pp,q),2**pp);neg+=q
            if not fac:continue
            fac*=ep**(sum(p)-1)
            fm=float(fac);fr=_outward_float(abs(F(fm)-fac),True)
            real=madd(*real,*mmul(cm[0,j],cr[0,j],fm,fr))
            value=mmul(cm[1,j],cr[1,j],fm,fr)
            phase=(1-sum(p)+2*neg)%4
            if phase==0:real=madd(*real,*value)
            elif phase==2:real=msub(*real,*value)
            elif phase==1:imag=madd(*imag,*value)
            else:imag=msub(*imag,*value)
        if m in positives:
            i=positives.index(m)
            mean=mdiv(*madd(cm[0,i+1],cr[0,i+1],cm[1,i+1],cr[1,i+1]),2.,0.)
            value=madd(*real,*mean)
            lo,hi=F(float(ilo(*value))),F(float(ihi(*value)))
            lower[i]=lo if lo>0 else -hi if hi<0 else F(0)
            upper[i]=max(abs(lo),abs(hi))
            if imag!=(0.,0.):
                raise ArithmeticError('Physical positive-fundamental phase parity failed')
            continue
        re=F(float(ihi(abs(real[0]),real[1])))
        im=F(float(ihi(abs(imag[0]),imag[1])))
        bound=_sqrt_upper(re*re+im*im)
        l1+=bound
        coefficients.append((m,bound))
    r3=_sqrt_upper(sum((x*x for x in base['degree_three_tail']['remainder_abs_bound']),F(0)))/ep
    total=l1+r3+base['conjugate_linear_pointwise_bound']+base['normalized_input_error_bound']
    return dict(center=base['center'],radii=base['radii'],epsilon=ep,
                per_axis_input_error=F(per_axis_noise),
                effective_amplitude_absolute_lower=tuple(lower),
                effective_amplitude_absolute_upper=tuple(upper),
                effective_amplitudes_have_exact_physical_fundamental_phase=True,
                nonfundamental_cubic_fourier_l1_upper=l1,
                nonfundamental_cubic_fourier_bounds=tuple(coefficients),
                normalized_degree_three_tail_upper=r3,
                conjugate_linear_pointwise_bound=base['conjugate_linear_pointwise_bound'],
                normalized_input_error_bound=base['normalized_input_error_bound'],
                normalized_three_line_pointwise_error_bound=total,
                speed_and_phase_uniform=True,arbitrary_dc_excluded=True,
                optical_record_evaluations=0,
                arithmetic_assumptions=base['arithmetic_assumptions'])


def three_line_profile_constants():
    """Uniform frequency-VarPro bounds on the broad separated speed class.

    This fit has four complex linear coefficients (DC and three tones) and
    three real frequency variables. It uses no DFT witness. True speeds
    satisfy the broad pencil class; trial frequency l2 distance is<=.0005Hz.
    Complex main amplitudes lie in[4.6,7] in absolute value, and normalized
    combined record RMS discrepancy is<=.001.
    """
    from .constructive_rotor_release import _ldl_pivots
    pl,ph=pi_bounds();pi=_QI.make(pl,ph)
    for lower,cap in ((F(599,2000),22),(F(499,1000),13),(F(999,1000),7)):
        sn,_=_sincos(pi*lower/20)
        if sn.lo<=F(1,cap):raise ArithmeticError('Generic trial separation bound failed')
    # Sort the three frequencies. The outer pair is separated by>=.999Hz.
    h=((0,F(22,200),F(22,200),F(22,200)),
       (F(22,200),0,F(13,200),F(7,200)),
       (F(22,200),F(13,200),0,F(13,200)),
       (F(22,200),F(7,200),F(13,200),0))
    pivots=_ldl_pivots([[F(28,100)*(i==j)-h[i][j] for j in range(4)] for i in range(4)])
    gram_lower=F(18,25)
    d=lambda u:ph/20*(u+F(u*u,200))
    dd=lambda u:(ph/20)**2*(200*u+2*u*u+F(u,200)+F(2*u**3,200))
    b,c=dd(13),dd(7)
    off_norm=(c+_sqrt_upper(c*c+8*b*b))/2
    # Centered Dirichlet S is real and even. Its first-derivative 3x3
    # frequency block is skew-symmetric, with squared norm=sum three entries^2.
    cross_squared=3*d(22)**2+2*d(13)**2+d(7)**2
    projected=(2*pl)**2*TIME_VARIANCE-off_norm-cross_squared/gram_lower
    if projected<=129:raise ArithmeticError('Generic projected frequency Gram129 failed')
    if F(227,20)**2>=129:raise ArithmeticError('Invalid square-root lower bound')
    gamma=F(106,125) # .848 <sqrt(.72)
    if gamma*gamma>=gram_lower:raise ArithmeticError('Invalid design singular lower')
    time_max=2*ph*F(199,40)
    b1=time_max*_sqrt_upper(F(113,100))
    b2=time_max*time_max*_sqrt_upper(F(113,100))
    if b1>=F(333,10) or b2>=1050:raise ArithmeticError('Generic design derivative bound failed')
    if 2*F(333,10)/gamma>=79:raise ArithmeticError('Projector first derivative bound failed')
    if 8*F(333,10)**2/gram_lower+2*1050/gamma>=14900:
        raise ArithmeticError('Projector second derivative bound failed')
    sigma_truth=F(23,5)*F(227,20)-79*F(1,1000)
    if sigma_truth<=52:raise ArithmeticError('Noisy profile Jacobian lower52 failed')
    first=7*_sqrt_upper((2*ph)**2*TIME_VARIANCE+off_norm)
    second=7*time_max*time_max
    if first>=149 or second>=6860:raise ArithmeticError('Three-line derivative bound failed')
    hessian=6860+2*79*149+14900*(149*F(1,2000)+F(1,1000))
    if hessian>=32000:raise ArithmeticError('Full residual Hessian32000 bound failed')
    return dict(frequency_basin_l2_hz=F(1,2000),normalized_record_rms_error_gate=F(1,1000),
                amplitude_absolute_lower=F(23,5),amplitude_absolute_upper=F(7),
                complex_design_gram_lower=gram_lower,design_gram_comparison_pivots=pivots,
                complex_projected_unit_frequency_gram_lower=F(129),
                computed_frequency_gram_lower=projected,
                amplitude_frequency_cross_norm_upper=_sqrt_upper(cross_squared),
                design_singular_lower=gamma,design_first_derivative_upper=F(333,10),
                design_second_derivative_upper=F(1050),
                projector_first_derivative_upper=F(79),projector_second_derivative_upper=F(14900),
                residual_jacobian_at_truth_singular_lower=F(52),
                residual_hessian_upper=F(32000),computed_residual_hessian_upper=hessian,
                three_line_first_derivative_upper=F(149),three_line_second_derivative_upper=F(6860),
                all_phases_allowed=True,fixed_frequency_centers_used=False,
                scope='Generic three-line plus DC profile, not the quartic physical profile',
                optical_record_evaluations=0)


def three_line_profile_transfer(*,normalized_record_error,iterations,
                                initial_radius=F(1,2000),each_update_error=0):
    """Finite arbitrary-residual frequency GN and midpoint-phasor bounds."""
    delta,r,arith=map(F,(normalized_record_error,initial_radius,each_update_error))
    if (not 0<=delta<=F(1,1000) or not 0<r<=F(1,2000) or arith<0
            or not isinstance(iterations,int) or iterations<0):
        raise ValueError('Inputs leave the three-line local theorem')
    sigma=52-32000*r
    rho=16000*r/sigma
    additive=delta/sigma+arith
    if additive>(1-rho)*r:
        raise ValueError('The supplied record/update errors do not preserve the frequency ball')
    gn=rho**iterations*r+(1-rho**iterations)*additive/(1-rho)
    constants=three_line_profile_constants()
    # Least-squares coefficient perturbation uses E^* E' covariance, not
    # the much larger unprojected sample derivative norm.
    amp=(constants['amplitude_frequency_cross_norm_upper']*7*gn/F(18,25)
         +(delta+3430*gn*gn)/constants['design_singular_lower'])
    if amp>=F(23,5):raise ValueError('The phasor disk reaches zero')
    phase=amp/(F(23,5)-amp)
    joint=_sqrt_upper(phase*phase+400*gn*gn)
    return dict(frequency_error_l2_hz_upper=gn,
                complex_amplitude_error_l2_upper=amp,
                midpoint_phasor_phase_l2_error_upper=phase,
                phase_and_twenty_frequency_l2_error_upper=joint,
                iterations=iterations,initial_frequency_radius_hz=r,
                contraction_upper=rho,jacobian_singular_lower=sigma,
                arbitrary_record_perturbations=True,
                requires_physical_order_and_wedge_sign_chart=True,
                inverse_execution_arithmetic_certified=False,
                does_not_certify_generic_quartic_profile_basin=True)


def refine_three_line_frequencies(record,initial_frequencies,*,iterations=16):
    """Binary64 proposal for the generic three-frequency exact-VarPro map."""
    import numpy as np
    z=np.asarray(record,complex)
    n=np.asarray(initial_frequencies,float).copy()
    if z.shape!=(200,) or n.shape!=(3,) or not np.isfinite(z).all() or not np.isfinite(n).all():
        raise ValueError('Expected200 complex samples and three finite initial frequencies')
    if not isinstance(iterations,int) or iterations<0:raise ValueError('Expected nonnegative iteration count')
    tau=(np.arange(200)-99.5)/20
    y=(z-z.mean())/np.sqrt(200)
    for _ in range(iterations):
        e=np.column_stack([np.ones(200),np.exp(2j*np.pi*tau[:,None]*n)])/np.sqrt(200)
        inverse=np.linalg.pinv(e)
        amplitudes=inverse@y
        residual=y-e@amplitudes
        j=np.empty((200,3),complex)
        for i in range(3):
            w=2j*np.pi*tau*e[:,i+1]
            direct=w*amplitudes[i+1]
            j[:,i]=-direct+e@(inverse@direct)-inverse.conj().T[:,i+1]*np.vdot(w,residual)
        jr=np.vstack([j.real,j.imag]);rr=np.r_[residual.real,residual.imag]
        step=np.linalg.lstsq(jr,-rr,rcond=None)[0]
        n+=step
    e=np.column_stack([np.ones(200),np.exp(2j*np.pi*tau[:,None]*n)])/np.sqrt(200)
    amplitudes=np.linalg.lstsq(e,y,rcond=None)[0]
    return dict(frequencies_hz=n,midpoint_complex_amplitudes=amplitudes[1:],
                iterations=iterations,validated_arithmetic=False,
                fixed_frequency_centers_used=False)
