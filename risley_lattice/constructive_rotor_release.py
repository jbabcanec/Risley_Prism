"""Exact spectral-design controls for the useful-wedge constructive route.

These are polynomial design calculations on the ideal 200-point clock.
They do not evaluate an optical observation or fit an optical record.
"""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache

from .constructive_rotor_tolerances import (
    K, WITNESS_BINS, DT, TIME_VARIANCE, TIME_FOURTH_MOMENT,
    _QI, _sincos, _sqrt_upper, pi_bounds, structural_certificate,
)


def indices(degree):
    return tuple(a for a in product(range(degree+1), repeat=3) if sum(a)<=degree)


def signed_labels(a):
    return tuple(product(*[(-x,x) if x else (0,) for x in a]))


def _bin(m):
    return sum(x*y for x,y in zip(m,WITNESS_BINS)) % K


def _ldl_pivots(matrix):
    """Exact rational LDL; positivity of every pivot proves positivity."""
    n=len(matrix)
    a=[[F(x) for x in row] for row in matrix]
    pivots=[]
    for k in range(n):
        p=a[k][k]
        if p<=0:
            raise ArithmeticError('Exact positive-definiteness test failed')
        pivots.append(p)
        for i in range(k+1,n):
            for j in range(i,n):
                a[j][i]=a[i][j]=a[i][j]-a[i][k]*a[j][k]/p
    return tuple(pivots)


def _integer_gram(degree,axis):
    aa=indices(degree)
    columns=[]
    units=((1,0),(0,-1),(-1,0),(0,1))
    for a in aa:
        col={}
        for m in signed_labels(a):
            re,im=units[sum(m)%4] if axis else (1,0)
            b=_bin(m)
            old=col.get(b,(0,0))
            col[b]=(old[0]+re,old[1]+im)
        columns.append(col)
    gram=[]
    for ci in columns:
        row=[]
        for cj in columns:
            re=im=0
            for b,(x,y) in ci.items():
                u,v=cj.get(b,(0,0))
                re+=x*u+y*v
                im+=x*v-y*u
            if im:
                raise ArithmeticError('A real sampled design must have real Gram')
            row.append(re)
        gram.append(row)
    return aa,gram


def degree6_zero_phase_certificate(gram_lower=F(1,100),gram_upper=F(5,2)):
    """Exact normalized-Chebyshev Gram bounds at original phases zero.

    E[k,a]=2**(support(a)/2)*product_j T_aj(cos(gamma_j))/sqrt(200)
    on X, with sin replacing cos on Y. The test avoids irrational square
    roots by congruence with diag(2**(support(a)/2)). It certifies only the
    stated phases; the negative control below forbids an all-phase claim.
    """
    lo,hi=F(gram_lower),F(gram_upper)
    if not 0<lo<hi:
        raise ValueError('Expected 0 < lower < upper')
    result=[]
    for axis in range(2):
        aa,g=_integer_gram(6,axis)
        d=[2**sum(x>0 for x in a) for a in aa]
        low=[[F(g[i][j])-(lo*d[i] if i==j else 0)
              for j in range(len(aa))] for i in range(len(aa))]
        high=[[(hi*d[i] if i==j else 0)-F(g[i][j])
               for j in range(len(aa))] for i in range(len(aa))]
        lp,hp=_ldl_pivots(low),_ldl_pivots(high)
        result.append(dict(axis=axis,lower_pivots=lp,upper_pivots=hp))
    return dict(degree=6,column_count=84,gram_lower=lo,gram_upper=hi,
                original_phases_degrees=(0,0,0),axes=tuple(result),
                proof='Exact rational congruence and LDL positivity',
                optical_record_evaluations=0)


def _zeta48_power(exponent):
    """Coordinates of zeta_48**exponent modulo Phi_48=x^16-x^8+1."""
    p=[0]*48
    p[exponent%48]=1
    for e in range(47,15,-1):
        c=p[e]
        p[e]=0
        p[e-8]+=c
        p[e-16]-=c
    return tuple(p[:16])


def degree6_phase_rankloss_certificate():
    """Exact rank loss inside the original-phase box [-17,17] degrees.

    With u_j=sin(2*pi*N_j*t+phi_j), the following nonzero polynomial
    vanishes at every native sample for phi=(15,-15,7.5) degrees:

      -T4(u2)-T6(u2)-4*T2(u1)*T1(u2)*T2(u3)
       +T4(u1)+2*T4(u1)*T2(u2).

    The proof sums every signed Fourier label into its exact DFT bin in
    Q(zeta_48), then checks every coefficient is identically zero.
    """
    terms={(0,4,0):-1,(0,6,0):-1,(2,1,2):-4,(4,0,0):1,(4,2,0):2}
    phase_units=(2,-2,1)  # phi=pi*phase_units/24
    output=[[F(0)]*16 for _ in range(K)]
    for a,c in terms.items():
        weight=F(c,2**sum(x>0 for x in a))
        for m in signed_labels(a):
            # T_a(sin(gamma))=cos(a*(gamma-pi/2)).
            exponent=sum(x*y for x,y in zip(m,phase_units))-12*sum(m)
            values=_zeta48_power(exponent)
            b=_bin(m)
            for j,value in enumerate(values):
                output[b][j]+=weight*value
    if any(x for row in output for x in row):
        raise ArithmeticError('Proposed exact polynomial relation did not cancel')
    return dict(degree=6,axis='Y',column_count=84,rank_upper=83,
                original_phases_degrees=(F(15),F(-15),F(15,2)),
                speeds_hz=(F(31,10),F(12,10),F(1,10)),
                chebyshev_null_polynomial=terms,
                vanished_dft_bins=K,cyclotomic_basis_dimension=16,
                proof='Exact integer cyclotomic reduction in Q(zeta_48)',
                optical_record_evaluations=0,
                implication='No positive uniform degree-six free-polynomial singular bound on +/-17 degrees')


def _cadd(a,b):
    return a[0]+b[0],a[1]+b[1]


def _cmul(a,b):
    return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]


def _cscale(a,b):
    return a[0]*b,a[1]*b


def _cabs_upper(a):
    x=max(abs(a[0].lo),abs(a[0].hi))
    y=max(abs(a[1].lo),abs(a[1].hi))
    return _sqrt_upper(x*x+y*y)


def _label_add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def _fourier_moments():
    """Exact interval DFT moments of centered native time through degree2."""
    pi=_QI.make(*pi_bounds())
    zero=_QI.make(0)
    first=[(zero,zero)]
    second=[(_QI.make(TIME_VARIANCE),zero)]
    for d in range(1,K):
        s,c=_sincos(pi*F(d,K))
        cot=c/s
        first.append((_QI.make(-DT/2),cot*(-DT/2)))
        second.append((cot*cot*(DT*DT/2),cot*(-DT*DT/2)))
    return pi,tuple(first),tuple(second)


@lru_cache(maxsize=1)
def _structured_frequency_gram_polynomials():
    """Laurent coefficients of the projected 3x3 scaled-frequency Gram.

    The normalized real polynomial columns are orthonormal at this DFT
    witness. We retain every phase-dependent coefficient before taking
    absolute values; this preserves the cancellation between X and Y.
    """
    structural_certificate()
    pi,t1,t2=_fourier_moments()
    c=pi/F(10)  # frequency coordinate is 20*N
    zero=(_QI.make(0),_QI.make(0))
    units=((1,0),(0,-1),(-1,0),(0,1))
    g=[[{} for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(i,3):
            for sign in (-1,1):
                r=tuple(sign*(int(k==i)-int(k==j)) for k in range(3))
                d=(sign*(WITNESS_BINS[i]-WITNESS_BINS[j]))%K
                value=_cscale(t2[d],c*c/2)
                g[i][j][r]=_cadd(g[i][j].get(r,zero),value)
    for axis in range(2):
        for a in indices(4):
            hh=[]
            for i in range(3):
                h={}
                for m in signed_labels(a):
                    re,im=units[sum(m)%4] if axis else (1,0)
                    cm=(_QI.make(re),_QI.make(im))
                    for sign in (-1,1):
                        n=tuple(sign if k==i else 0 for k in range(3))
                        cn=(_QI.make(F(1,2)),_QI.make(0)) if axis else (
                            _QI.make(0),_QI.make(F(sign,2)))
                        r=_label_add(m,n)
                        v=_cscale(_cmul(_cmul(cm,cn),t1[_bin(r)]),c)
                        h[r]=_cadd(h.get(r,zero),v)
                hh.append(h)
            weight=-F(1,2**sum(x>0 for x in a))
            for i in range(3):
                for j in range(i,3):
                    for m,cm in hh[i].items():
                        for n,cn in hh[j].items():
                            r=_label_add(m,n)
                            v=_cscale(_cmul(cm,cn),weight)
                            g[i][j][r]=_cadd(g[i][j].get(r,zero),v)
    for i in range(3):
        for j in range(i):
            g[i][j]=g[j][i]
    return g,c,t1,t2


def structured_degree4_gram_certificate(lower_bound=F(1,5)):
    """All-phase leading six-rotor Gram bound, with exact interval proof.

    Coordinates are q=(three midpoint phases in radians, twenty times
    three frequencies in Hz). The unit leading trace is
    X=sum cos(gamma_i), Y=sum sin(gamma_i), and separate real polynomial
    nuisance spaces of total degree<=4 are projected out of each axis.
    The norm is sqrt(mean(X^2+Y^2)). Arbitrary original/midpoint phases
    and signed real amplitudes are allowed. For amplitudes a_i, multiply
    the lower bound by min_i |a_i|^2. This is a leading-trace certificate;
    nonlinear coefficients, residuals and basin size remain obligations.
    """
    target=F(lower_bound)
    if not 0<target<1:
        raise ValueError('Expected Gram target between0 and1')
    g,c,t1,t2=_structured_frequency_gram_polynomials()
    zz=(0,0,0)
    constants=[]
    radii=[]
    abs_bounds=[[F(0)]*3 for _ in range(3)]
    for i in range(3):
        const=g[i][i][zz]
        radius=sum((_cabs_upper(v) for k,v in g[i][i].items() if k!=zz),F(0))
        constants.append((const[0].lo,const[0].hi))
        radii.append(radius)
        for j in range(i+1,3):
            cap=sum((_cabs_upper(v) for v in g[i][j].values()),F(0))
            abs_bounds[i][j]=abs_bounds[j][i]=cap
    rows=tuple(constants[i][0]-radii[i]-sum(abs_bounds[i]) for i in range(3))
    frequency_lower=min(rows)
    # The phase Gram is exactly I. The phase vectors are orthogonal to
    # every nuisance column: all quartic Fourier labels have distinct bins
    # and the matching fundamental cosine/sine has zero quadrature product.
    cross=[[F(0)]*3 for _ in range(3)]
    for i in range(3):
        for j in range(i+1,3):
            cap=_cabs_upper(_cscale(t1[(WITNESS_BINS[i]-WITNESS_BINS[j])%K],c))
            cross[i][j]=cross[j][i]=cap
    cross_norm=max(sum(row) for row in cross)
    schur_margin=frequency_lower-target-cross_norm**2/(1-target)
    if schur_margin<=0:
        raise ArithmeticError('The all-phase Schur lower bound did not pass')
    # Leading unprojected six-column norm, used in the speed extension.
    unprojected_frequency_upper=(c*c*TIME_VARIANCE).hi
    for i in range(3):
        row=(c*c*TIME_VARIANCE).hi+sum(
            (_cabs_upper(_cscale(t2[(WITNESS_BINS[i]-WITNESS_BINS[j])%K],c*c))
             for j in range(3) if j!=i),F(0))
        unprojected_frequency_upper=max(unprojected_frequency_upper,row)
    unprojected_gram_upper=max(F(1),unprojected_frequency_upper)+cross_norm
    if unprojected_gram_upper>=F(121,100):
        raise ArithmeticError('The leading Jacobian norm1.1 bound failed')
    return dict(degree=4,nuisance_columns_per_axis=35,rotor_coordinates=6,
                scaled_rotor_coordinates='(midpoint phase radians,20*frequency Hz)',
                phase_scope='All real phases',frequency_gram_constant_intervals=tuple(constants),
                frequency_gram_oscillation_radii=tuple(radii),
                frequency_off_diagonal_abs_bounds=tuple(tuple(r) for r in abs_bounds),
                frequency_gram_gershgorin_lower=frequency_lower,
                phase_frequency_cross_norm_upper=cross_norm,
                schur_margin=schur_margin,gram_lower=target,
                unprojected_gram_upper=unprojected_gram_upper,
                unprojected_jacobian_norm_upper=F(11,10),
                proof='Exact rational interval Laurent coefficients, Gershgorin and Schur complement',
                scope='Unit leading trace after structured real-quartic nuisance projection',
                optical_record_evaluations=0)


def structured_degree4_speed_extension(speed_radius_hz=F(1,1000)):
    """Phase-uniform finite speed extension of the preceding Gram result.

    This invokes the explicitly stated witness certificate G>=I/5;
    call structured_degree4_gram_certificate when recomputing that proof.
    The exponential-series bound exploits the exact orthonormal quartic
    Fourier columns, and improves the old Frobenius constant522.
    """
    r=F(speed_radius_hz)
    if r<0 or 252*r>=1:
        raise ValueError('Speed radius outside this perturbation formula')
    pi_hi=pi_bounds()[1]
    tau_max=F(199,40)
    if 2*pi_hi*4*tau_max>=126:
        raise ArithmeticError('Exponential generator constant126 failed')
    # Sum_l ||diag(tau^l) V diag((2pi*m.deltaN)^l)||/l!
    # <= exp(126r)-1 <=126r/(1-126r). The Fourier-to-Chebyshev
    # combiner has orthonormal columns for every midpoint phase.
    beta=126*r/(1-126*r)
    projector_gap=beta/(1-beta)
    # Frobenius bound for the leading phase and scaled-frequency columns.
    jac_change_squared=(2*pi_hi)**2*3*TIME_VARIANCE+(2*pi_hi)**4*F(3,400)*TIME_FOURTH_MOMENT
    if jac_change_squared>=50**2:
        raise ArithmeticError('Leading Jacobian change constant50 failed')
    if F(447,1000)**2>=F(1,5):
        raise ArithmeticError('Invalid rational square-root lower bound')
    sigma=F(447,1000)-50*r-F(11,10)*projector_gap
    if sigma<=0:
        raise ValueError('No positive projected-Jacobian bound at this radius')
    return dict(speed_radius_hz=r,phase_scope='All real midpoint phases',
                polynomial_singular_min_lower=1-beta,
                polynomial_singular_max_upper=1+beta,
                design_perturbation_upper=beta,projector_gap_upper=projector_gap,
                leading_jacobian_change_upper=50*r,
                projected_unit_singular_lower=sigma,
                leading_amplitude_four_frequency_pseudoinverse_gain_upper=1/(80*sigma),
                leading_amplitude_four_joint_pseudoinverse_gain_upper=1/(4*sigma),
                depends_on_witness_gram_lower=F(1,5),
                scope='Leading six-rotor Jacobian only; nonlinear nuisance and residual perturbations not included',
                optical_record_evaluations=0)


def structured_profile_constants_certificate():
    """Finite local real-quartic VarPro constants, including residual terms.

    Hypotheses concern the normalized (record divided by epsilon) quartic
    base: signed common leading amplitudes in [4.6,7] in absolute value;
    remaining nonconstant combined-axis Fourier coefficient l2 norm <=.011; true
    frequencies within .001Hz of the witness; arbitrary phases; and an
    arbitrary combined-axis RMS record perturbation delta<=1e-5.

    The zero-wedge DC is excluded; every projector fixes DC and all its
    derivatives annihilate it. This proves a local refit theorem. The
    separate declared-window certificate proves one data-entry regime.
    """
    pi_hi=pi_bounds()[1]
    r=F(11,10000)
    x=126*r
    beta=x/(1-x)
    gamma=1-beta
    upper=1+beta
    temporal=2*pi_hi*F(199,40)/20
    angular2=1+temporal**2
    b1=4*_sqrt_upper(angular2)*upper
    b2=16*angular2*upper
    if not b1<F(87,10) or not b2<65:
        raise ArithmeticError('Structured design derivative bounds failed')
    p1=2*F(87,10)/gamma
    p2=8*F(87,10)**2/gamma**2+2*65/gamma
    if not p1<21 or not p2<1020:
        raise ArithmeticError('Structured projector derivative bounds failed')
    leading_sigma=structured_degree4_speed_extension()['projected_unit_singular_lower']
    true_sigma=F(23,5)*leading_sigma-F(87,10)*F(11,1000)-21*F(1,100000)
    if not true_sigma>F(7,8):
        raise ArithmeticError('Perturbed full-quartic Jacobian bound failed')
    first=7*(F(11,10)+50*r)+F(87,10)*F(11,1000)
    second=7*angular2+65*F(11,1000)
    if not first<F(41,5) or not second<25:
        raise ArithmeticError('Polynomial derivative bounds failed')
    # P'' f = Q f'' -2 P' f', from differentiating P f=f twice.
    # P'' y = P'' f(q)+P''(y-f(q)); the last term includes the
    # arbitrary nonzero residual and the distance from the true rotor.
    hessian=25+2*21*F(41,5)+1020*(F(41,5)*F(1,1000)+F(1,100000))
    if not hessian<380:
        raise ArithmeticError('Full residual Hessian bound failed')
    return dict(leading_absolute_amplitude_lower=F(23,5),
                leading_absolute_amplitude_upper=F(7),
                remaining_fourier_coefficient_norm_upper=F(11,1000),
                coefficient_norm_excludes_zero_wedge_dc=True,
                normalized_record_error_gate=F(1,100000),
                true_speed_radius_hz=F(1,1000),trial_speed_radius_hz=r,
                phase_scope='All real midpoint phases',
                scaled_coordinate_ball_radius=F(1,1000),
                design_first_derivative_upper=F(87,10),
                design_second_derivative_upper=F(65),
                projector_first_derivative_upper=F(21),
                projector_second_derivative_upper=F(1020),
                residual_jacobian_at_truth_singular_lower=F(7,8),
                residual_hessian_upper=F(380),
                computed_residual_hessian_upper=hessian,
                polynomial_first_derivative_upper=F(41,5),
                polynomial_second_derivative_upper=F(25),
                uses_nonzero_residual_projector_derivatives=True,
                blind_entry_proved=False,
                scope='Finite local six-rotor GN for a perturbed real-quartic polynomial record',
                optical_record_evaluations=0)


def structured_profile_transfer(*,normalized_record_error,iterations,
                                initial_radius=F(1,1000),each_update_error=0):
    """Finite GN error bound with arbitrary residual and update errors.

    An update error is measured in the Euclidean q=(psi,20N) norm. Exact
    arithmetic corresponds to zero; this function does not discharge a
    floating execution's arithmetic obligation. Fixed physical labels and
    unwrapped phase branches must be maintained. Initial entry is supplied.
    """
    delta,r,ar=map(F,(normalized_record_error,initial_radius,each_update_error))
    if (delta<0 or delta>F(1,100000) or ar<0 or not 0<r<=F(1,1000)
            or not isinstance(iterations,int) or iterations<0):
        raise ValueError('Inputs leave the finite profile theorem')
    sigma=F(7,8)-380*r
    contraction=190*r/sigma
    additive=delta/sigma+ar
    if contraction>=1 or additive>(1-contraction)*r:
        raise ValueError('Perturbation does not preserve the supplied rotor ball')
    geometric=contraction**iterations
    error=geometric*r+(1-geometric)*additive/(1-contraction)
    return dict(iterations=iterations,scaled_rotor_error_l2_upper=error,
                frequency_error_l2_hz_upper=error/20,
                midpoint_phase_error_l2_rad_upper=error,
                weighted_rotor_error_upper=F(56,25)*error,
                contraction_upper=contraction,jacobian_singular_lower=sigma,
                asymptotic_scaled_error_upper=additive/(1-contraction),
                normalized_record_to_frequency_gain=1/(20*(sigma-190*r)),
                supplied_initial_radius=r,arithmetic_update_error=ar,
                arbitrary_record_perturbations=True,blind_entry_proved=False,
                arithmetic_obligations_verified_here=False)


def declared_window_entry_certificate(*,speed_radius_hz=F(1,40000),
                                      normalized_record_error=F(61,10**8),
                                      coefficient_arithmetic_error=0,
                                      phase_arithmetic_error=0):
    """Data-derived DFT phases enter the local six-rotor ball on a stated prior.

    Initialize speeds at the DECLARED witness, not at the unknown truth.
    Read the three centered DFT coefficients of X+iY at the witness bins,
    correct their fixed wedge signs, and unwrap near the declared phase
    centers. The physical quartic positive fundamentals have exact real
    signed amplitudes times exp(i*psi), including nonlinear corrections.

    Hypotheses: the profile amplitude/coefficient bounds, speeds within
    the supplied declared window, original phases within +/-17 degrees,
    and an arbitrary supplied combined normalized record RMS discrepancy.
    The arithmetic terms are obligations, not verified execution bounds.
    """
    r,delta,ce,pe=map(F,(speed_radius_hz,normalized_record_error,
                       coefficient_arithmetic_error,phase_arithmetic_error))
    if min(r,delta,ce,pe)<0 or r>F(1,1000) or delta>F(1,100000):
        raise ValueError('Inputs leave the declared rotor-entry hypotheses')
    pi_lo,pi_hi=pi_bounds()
    pi=_QI.make(pi_lo,pi_hi)
    variance=TIME_VARIANCE
    quadratic=2*pi_hi*pi_hi*variance*r*r
    sinc_lower=1-quadratic
    nuisance_leak=126*r/(1-126*r)*F(11,1000)
    self_amplitude=F(23,5)*sinc_lower-F(11,1000)
    phase_errors=[]
    leading_leaks=[]
    total_leaks=[]
    for i in range(3):
        cross=F(0)
        for j in range(3):
            if i==j:continue
            sep=abs(WITNESS_BINS[i]-WITNESS_BINS[j])
            sn,_=_sincos(pi*F(sep,K))
            if sn.lo<=0:raise ArithmeticError('DFT separation sine bound failed')
            # S(d)=0, |S'(d)|=pi*dt/|sin(pi*d_bin/K)|;
            # |S''| <=(2pi)^2 mean(tau^2) on the whole segment.
            cross+=7*(pi_hi*DT/sn.lo*r+quadratic)
        leak=cross+nuisance_leak+delta+ce
        if leak>=self_amplitude:
            raise ValueError('The signed fundamental disk reaches the origin')
        phase=leak/(self_amplitude-leak)+pe
        leading_leaks.append(cross)
        total_leaks.append(leak)
        phase_errors.append(phase)
    phase_l2=_sqrt_upper(sum((e*e for e in phase_errors),F(0)))
    qerror=_sqrt_upper(1200*r*r+phase_l2*phase_l2)
    if qerror>F(1,1000):
        raise ValueError('The DFT readout does not certify entry at this window')
    # Original +/-17 degree sector plus true midpoint frequency displacement
    # and the readout uncertainty remains well inside the principal branch.
    branch=17*pi_hi/180+2*pi_hi*F(199,40)*r+max(phase_errors)
    if branch>=pi_lo/2:
        raise ValueError('The declared phase unwrapping branch is not certified')
    return dict(speed_radius_hz=r,original_phase_sector_degrees=17,
                declared_frequency_seed=(F(31,10),F(12,10),F(1,10)),
                speed_seed_uses_unknown_truth=False,phase_seed_uses_observed_dft=True,
                fixed_wedge_signs=(1,1,-1),
                sinc_lower=sinc_lower,aligned_self_amplitude_lower=self_amplitude,
                leading_cross_leakage_upper=tuple(leading_leaks),
                other_coefficient_leakage_upper=nuisance_leak,
                total_fundamental_disk_radii=tuple(total_leaks),
                midpoint_phase_component_errors_upper=tuple(phase_errors),
                midpoint_phase_l2_error_upper=phase_l2,
                scaled_rotor_seed_l2_error_upper=qerror,
                entry_ball_radius=F(1,1000),unwrapping_angle_from_center_upper=branch,
                normalized_record_error_upper=delta,
                coefficient_arithmetic_error_upper=ce,phase_arithmetic_error_upper=pe,
                blind_entry_proved_on_declared_prior=True,
                arithmetic_execution_verified=False,
                optical_record_evaluations=0,
                scope='Data-derived phase entry with a declared narrow speed prior and fixed sign/order chart')
