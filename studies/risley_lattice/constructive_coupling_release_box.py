"""Validated finite-box coefficients for the oblique Fourier readout.

No optical observation is evaluated.  Exact rational trigonometry supplies
the DFT identities; the subsequent matrix products use ivx's A-fp contract.
The floating three-column whitening matrix is only a proposal and its
entire Gram residual is independently interval-validated.
"""
from fractions import Fraction as F
from itertools import product
from math import comb

import numpy as np

from .constructive_rotor_tolerances import (
    LABELS, WITNESS_BINS, MID_TIME, DT, pi_bounds, _QI, _sincos, _cmul,
    frequency_gram_certificate, structural_certificate, _outward_float)
from .certify_physical_jet import interval_cubic_jet, _interval_matmul, _positive_product_upper
from .physical_jet import CUBIC_POWERS, CUBIC_DEGREES
from .constructive_tail_bounds import _Series, _axis_series
from .ivx import IvDual, madd, msub, mmul, mdiv, msqrt, ihi, ilo


def _iv(q):
    """Enclose exact rational interval in binary midpoint/radius."""
    midpoint=float((q.lo+q.hi)/2)
    radius=max(F(midpoint)-q.lo,q.hi-F(midpoint))
    return midpoint,_outward_float(radius,True)


def _point_complex(value):
    return _QI.make(F(float(value.real))),_QI.make(F(float(value.imag)))


def _conj(value):
    return value[0],-value[1]


def _csum(values):
    real,imag=_QI.make(0),_QI.make(0)
    for a,b in values:
        real,imag=real+a,imag+b
    return real,imag


def _abs_complex_upper(real,imag):
    ar=ihi(np.abs(real[0]),real[1]);ai=ihi(np.abs(imag[0]),imag[1])
    squared=ihi(*madd(*mmul(ar,0.,ar,0.),*mmul(ai,0.,ai,0.)))
    return ihi(*msqrt(squared,0.))


def _exact_readout(C,epsilon):
    """Normalized Chebyshev square roots cancel against orbit embeddings."""
    cheb=((1,),(0,1),(-1,0,2),(0,-3,0,4),(1,0,-8,0,8))
    result=[]
    for row in C:
        entries=[]
        for m in LABELS:
            multipliers=[]
            for p in CUBIC_POWERS:
                value=1
                for a,b in zip(map(abs,m),p):
                    value*=cheb[a][b] if b<len(cheb[a]) else 0
                multipliers.append(F(value)/epsilon**sum(p))
            x=sum((F(float(row[j]))*multipliers[j] for j in range(20)),F(0))
            y=sum((F(float(row[20+j]))*multipliers[j] for j in range(20)),F(0))
            # -i * i**sum(m), exactly one of {1,-1,i,-i}.
            phase=(sum(m)-1)%4
            real=x+(y if phase==0 else -y if phase==2 else 0)
            imag=y if phase==1 else -y if phase==3 else F(0)
            entries.append((_QI.make(real),_QI.make(imag)))
        result.append(entries)
    return result


def oblique_readout_box(center,radii,C,epsilon,*,speed_radius=F(3,500000),
                       phase_radius_degrees=F(341,20),phase_subdivisions=16):
    """Uniform row noise bounds for estimated speeds/phases in a finite box.

    Phase is the fixed witness gauge: native phase +2*pi*(N-N0)*MID_TIME.
    It is not silently identified with native phase for changed frequencies.
    Returns hard per-axis noise gains, with both axes included, for the
    preconditioned twelve-shape update.  It does not assert initialization.
    """
    epsilon,speed_radius,phase_radius_degrees=map(F,(epsilon,speed_radius,phase_radius_degrees))
    if epsilon<=0 or F(float(epsilon))!=epsilon or speed_radius<0 or not 0<=phase_radius_degrees<=45:
        raise ValueError('Expected positive binary-exact epsilon, nonnegative speed radius, and phase radius<=45 degrees')
    if not isinstance(phase_subdivisions,int) or phase_subdivisions<1:
        raise ValueError('Expected a positive phase subdivision count')
    C=np.asarray(C,float);radii=np.asarray(radii,float)
    if C.shape!=(12,40) or radii.shape!=(12,) or not np.isfinite(C).all() or not np.isfinite(radii).all() or np.any(radii<=0):
        raise ValueError('Expected a 12x40 preconditioner and positive radii')
    pi=_QI.make(*pi_bounds())
    gram=frequency_gram_certificate()
    G=[[(_QI.make(*gram['gram_intervals'][i][j][0]),
          _QI.make(*gram['gram_intervals'][i][j][1])) for j in range(3)] for i in range(3)]
    Gmid=np.array([[complex(float((z[0].lo+z[0].hi)/2),float((z[1].lo+z[1].hi)/2))
                   for z in row] for row in G])
    Lproposal=np.linalg.cholesky(np.linalg.inv(Gmid))
    L=[[_point_complex(value) for value in row] for row in Lproposal]
    GL=[[_csum(_cmul(G[i][k],L[k][j]) for k in range(3)) for j in range(3)] for i in range(3)]
    residual=[]
    for i in range(3):
        row=[]
        for j in range(3):
            a,b=_csum(_cmul(_conj(L[k][i]),GL[k][j]) for k in range(3))
            a=a-int(i==j)
            row.append(max(abs(a.lo),abs(a.hi))+max(abs(b.lo),abs(b.hi)))
        residual.append(sum(row,F(0)))
    rho=max(residual)
    if rho>=F(1,1000):
        raise ArithmeticError('Whitening proposal failed its rigorous Gram check')
    # At the witness, <V_b,W_f> is the following exact geometric sum.
    cot_cache={}
    for d in range(-199,200):
        if not d:
            cot_cache[d]=(_QI.make(0),_QI.make(0))
        else:
            s,c=_sincos(pi*F(d,200))
            cot_cache[d]=(pi*DT*c/s,-pi*DT)
    DV=[]
    for m in LABELS:
        b=sum(a*c for a,c in zip(m,WITNESS_BINS))%200
        DV.append([cot_cache[f-b] for f in WITNESS_BINS])
    DVL=[[_csum(_cmul(DV[i][k],L[k][j]) for k in range(3)) for j in range(3)]
         for i in range(len(LABELS))]
    def frobenius_upper(matrix):
        total=_QI.make(0)
        for row in matrix:
            for a,b in row:
                total=total+a*a+b*b
        return float(ihi(*msqrt(*_iv(total))))
    lnorm=frobenius_upper(L);dvlnorm=frobenius_upper(DVL)
    # For A(N)=[V(N),W(N)] and fixed T=[[I,-DV0 L],[0,L]],
    # sigma_min(A0 T)>=1-rho.  Changes use centered time with a FIXED
    # witness phase gauge, preserving the 522/765 constants.
    perturb=ihi(*mmul(_outward_float(speed_radius,True),0.,
                      ihi(*madd(*mmul(522.,0.,ihi(*msqrt(*madd(1.,0.,*mmul(dvlnorm,0.,dvlnorm,0.)))),0.),
                                 *mmul(765.,0.,lnorm,0.))),0.))
    gamma=float(ilo(*msub(*msub(1.,0.,_outward_float(rho,True),0.),float(perturb),0.)))
    if gamma<=0:
        raise ArithmeticError('Augmented design neighborhood was not certified')
    H=_exact_readout(C,epsilon)
    base=[];terms=[]
    for row in H:
        b=sum((max(abs(z[0].lo),abs(z[0].hi))**2+max(abs(z[1].lo),abs(z[1].hi))**2
               for z in row),F(0))
        base.append(_outward_float(b,True))
        terms.append([[_cmul(row[m],DVL[m][j]) for j in range(3)] for m in range(len(LABELS))])
    tm=np.empty((129,36));tr=np.empty_like(tm);im=np.empty_like(tm);ir=np.empty_like(tm)
    for m in range(129):
        for i in range(12):
            for j in range(3):
                tm[m,3*i+j],tr[m,3*i+j]=_iv(terms[i][m][j][0])
                im[m,3*i+j],ir[m,3*i+j]=_iv(terms[i][m][j][1])
    n=phase_subdivisions
    centers=np.array(tuple(product(range(1-n,n,2),repeat=3)),int)
    codes=centers@np.array(LABELS,int).T
    trig={}
    for code in np.unique(codes):
        s,c=_sincos(pi*phase_radius_degrees*F(int(code),180*n))
        trig[int(code)]=(_iv(c),_iv(s))
    cm=np.empty(codes.shape);cr=np.empty_like(cm);sm=np.empty_like(cm);sr=np.empty_like(cm)
    for code,(c,s) in trig.items():
        mask=codes==code;cm[mask],cr[mask]=c;sm[mask],sr[mask]=s
    real=madd(*_interval_matmul(cm,cr,tm,tr),*_interval_matmul(sm,sr,im,ir))
    imag=msub(*_interval_matmul(cm,cr,im,ir),*_interval_matmul(sm,sr,tm,tr))
    value_upper=_abs_complex_upper(real,imag)
    # |exp(i*x)-exp(i*x0)|<=|x-x0| supplies a complex DISC for
    # each cell, retaining the signed center sum before taking absolute values.
    term_abs=_abs_complex_upper((tm,tr),(im,ir))
    phase_cell_radius=_outward_float(pi.hi*phase_radius_degrees/F(180*n),True)
    degrees=np.array([sum(map(abs,m)) for m in LABELS],float)
    radii_phase=ihi(*mmul(degrees,0.,phase_cell_radius,0.))
    disc=_positive_product_upper(term_abs.T,radii_phase)
    total=ihi(*madd(value_upper,0.,disc[None,:],0.)).reshape(len(centers),12,3)
    squared=ihi(*mmul(total,0.,total,0.))
    summed=np.zeros((len(centers),12))
    for j in range(3):summed=ihi(*madd(summed,0.,squared[:,:,j],0.))
    row_squared=ihi(*madd(np.array(base)[None,:],0.,summed,0.))
    row_norm=ihi(*mdiv(*msqrt(row_squared,0.),gamma,0.))
    # Pointwise per-axis eta gives complex normalized record norm<=sqrt(2)*eta.
    gains=ihi(*mmul(np.max(row_norm,axis=0),0.,ihi(*msqrt(2.,0.)),0.))
    weighted=ihi(*mdiv(gains,0.,radii,0.))
    return dict(epsilon=str(epsilon),estimated_speed_radius=str(speed_radius),
                fixed_witness_gauge_phase_radius_degrees=str(phase_radius_degrees),
                phase_subdivisions=n,phase_cells=len(centers),
                whitening_gram_residual_upper=str(rho),
                augmented_design_singular_min_lower=gamma,
                whitening_frobenius_upper=lnorm,witness_DV_whitening_frobenius_upper=dvlnorm,
                preconditioned_point_noise_gain_upper=gains.tolist(),
                unaugmented_complex_coefficient_row_norms_upper=ihi(*msqrt(np.array(base),0.)).tolist(),
                weighted_point_noise_gain_upper=weighted.tolist(),
                maximum_weighted_point_noise_gain_upper=float(max(weighted)),
                exact_polynomial_reproduction=True,leading_speed_derivative_annihilation=True,
                arithmetic='rational trig plus ivx A-fp; floating whitening proposal verified',
                optical_record_evaluations=0,full18_recovery_certified=False)


def nuisance_frequency_box(center,radii,epsilon,*,speed_radius=F(3,500000)):
    """Finite first/second speed discrepancy bounds after tangent removal.

    The complex degree<=3 Fourier nuisance norm retains signed coefficients;
    positive fundamentals are removed exactly. Degree4 uses a separate rotor
    derivative enclosure. The result is normalized complex record RMS per
    componentwise frequency error, before the oblique readout is applied.
    Midpoint phase errors are a separate quadratic channel.
    """
    center,radii=np.asarray(center,float),np.asarray(radii,float)
    if np.any(center[10:]!=0):raise ValueError('Beam centers must be zero')
    ep=F(epsilon);e=float(ep)
    if ep<=0 or F(e)!=ep or F(speed_radius)<0:
        raise ValueError('Expected positive binary-exact epsilon and nonnegative speed radius')
    cm,cr,jm,jr,_=interval_cubic_jet(center,radii)
    coeff_norm_sq=(0.,0.);positive_amplitudes=[]
    for m in LABELS:
        real=(0.,0.);imag=(0.,0.)
        for j,p in enumerate(CUBIC_POWERS):
            if sum(p)<2:continue
            factor=F(1);neg=0
            for pp,mm in zip(p,m):
                if abs(mm)>pp or (pp-mm)%2:factor=F(0);break
                q=(pp-mm)//2;factor*=F(comb(pp,q),2**pp);neg+=q
            if not factor:continue
            factor*=ep**sum(p)
            fm,fr=_iv(_QI.make(factor))
            real=madd(*real,*mmul(cm[0,j],cr[0,j],fm,fr))
            phase=(1-sum(p)+2*neg)%4
            component=mmul(cm[1,j],cr[1,j],fm,fr)
            if phase==0:real=madd(*real,*component)
            elif phase==2:real=msub(*real,*component)
            elif phase==1:imag=madd(*imag,*component)
            else:imag=msub(*imag,*component)
        degree=sum(map(abs,m))
        if degree==1:
            i=next(i for i,v in enumerate(m) if v)
            if m[i]>0:
                mean=mdiv(*madd(cm[0,i+1],cr[0,i+1],cm[1,i+1],cr[1,i+1]),2.,0.)
                real=madd(*real,*mmul(*mean,e,0.))
                positive_amplitudes.append(float(_abs_complex_upper(real,imag)))
                continue
            leak=(0.,0.)
            for axis in range(2):
                der=float(ihi(abs(jm[axis*20+i+1,10+axis]),jr[axis*20+i+1,10+axis]))
                leak=madd(*leak,*mmul(der,0.,radii[10+axis],0.))
            leak=ihi(*mmul(*mdiv(*leak,2.,0.),e,0.))
            real=(real[0],float(ihi(*madd(real[1],0.,leak,0.))))
        bound=_abs_complex_upper(real,imag)
        weighted=mmul(bound,0.,float(degree),0.)
        coeff_norm_sq=madd(*coeff_norm_sq,*mmul(*weighted,*weighted))
    cubic_norm=float(ihi(*msqrt(*coeff_norm_sq)))
    K=15
    params=[IvDual.param(c,r,i,K) for i,(c,r) in enumerate(zip(center,radii))]
    rotors=[IvDual.param(0.,1.,12+i,K) for i in range(3)]
    tau=_Series([IvDual.const(0.,K),IvDual.const(1.,K)]+[IvDual.const(0.,K) for _ in range(3)])
    outputs=[_axis_series(params,tau,rotors,a,{}) for a in range(2)]
    quartic=[];quartic_values=[]
    for out in outputs:
        derivative=ihi(abs(out.c[4].gm[12:15,0]),out.c[4].gr[12:15,0])
        total=(0.,0.)
        for value in derivative:total=madd(*total,value,0.)
        quartic.append(float(ihi(*mmul(*total,float(ep**4),0.))))
        quartic_values.append(float(ihi(*mmul(ihi(abs(out.c[4].vm[0]),out.c[4].vr[0]),0.,float(ep**4),0.))))
    quartic_norm=float(ihi(*msqrt(*madd(*mmul(quartic[0],0.,quartic[0],0.),
                                      *mmul(quartic[1],0.,quartic[1],0.)))))
    pi_upper=_outward_float(pi_bounds()[1],True)
    time_factor=float(ihi(*mmul(2*pi_upper,0.,_outward_float(MID_TIME,True),0.)))
    design_upper=float(ihi(*madd(1.,0.,*mmul(522.,0.,_outward_float(F(speed_radius),True),0.))))
    first=float(ihi(*mmul(time_factor,0.,ihi(*madd(*mmul(design_upper,0.,cubic_norm,0.),quartic_norm,0.)),0.)))
    amp=(0.,0.)
    for value in positive_amplitudes:amp=madd(*amp,value,0.)
    second=float(ihi(*mmul(*mdiv(*mmul(time_factor,0.,time_factor,0.),2.,0.),*amp)))
    return dict(cubic_nuisance_fourier_frequency_moment_upper=cubic_norm,
                quartic_rotor_derivative_complex_upper=quartic_norm,
                quartic_polynomial_axis_absolute_bounds=quartic_values,
                complex_record_frequency_linear_coefficient_upper=first,
                complex_record_frequency_quadratic_coefficient_upper=second,
                positive_fundamental_amplitude_sum_upper=float(ihi(*amp)),
                interpretation='Oblique readout error <= row_norm*(first*f+second*f^2), plus optical remainder and phase channels',
                physical_beam_linear_conjugate_leakage_included=True,
                optical_record_evaluations=0,full18_recovery_certified=False)


def phase_quadratic_box(center,radii,C,epsilon,readout,nuisance):
    """Retain C times polynomial conversion before bounding phase error.

    Returns K_i such that the EXACT degree-four phase-induced weighted shape
    error is <=K_i*p^2.  Cubic coefficient correlations are retained. The
    fourth homogeneous part uses its own small interval envelope. This is
    independent of frequency-conditioning because polynomial reproduction
    is exact at equal speeds before/after the phase comparison.
    """
    ep=F(epsilon);C=np.asarray(C,float);radii=np.asarray(radii,float)
    if ep<=0 or F(float(ep))!=ep:
        raise ValueError('Expected positive binary-exact epsilon')
    cm,cr,_,_,_=interval_cubic_jet(center,radii)
    monomials=tuple(a for a in product(range(5),repeat=3) if sum(a)<=4)
    cheb=((1,),(0,1),(-1,0,2),(0,-3,0,4),(1,0,-8,0,8))
    conversion=np.zeros((20,35),int);back=[]
    for k,a in enumerate(monomials):
        col=[]
        for j,p in enumerate(CUBIC_POWERS):
            v=1
            for aa,b in zip(a,p):v*=cheb[aa][b] if b<len(cheb[aa]) else 0
            conversion[j,k]=v
            v=F(2**sum(t>0 for t in a))
            for pp,aa in zip(p,a):
                if pp<aa or (pp-aa)%2:v=F(0);break
                v*=F(comb(pp,(pp-aa)//2),2**pp)
            col.append(v*ep**sum(p))
        back.append(col)
    d=np.zeros((2,35))
    for axis in range(2):
        for k in range(35):
            value=(0.,0.)
            for j in range(20):
                factor=_iv(_QI.make(back[k][j]))
                value=madd(*value,*mmul(cm[axis,j],cr[axis,j],*factor))
            d[axis,k]=float(ihi(abs(value[0]),value[1]))
    out=[]
    for i in range(12):
        bound=(0.,0.)
        for axis in range(2):
            for k,a in enumerate(monomials):
                factor=F(sum(v*v for v in a),2)
                coefficient=sum((F(float(C[i,axis*20+j]))*int(conversion[j,k])/ep**int(CUBIC_DEGREES[j])
                                 for j in range(20)),F(0))
                weight=_outward_float(abs(coefficient)*factor,True)
                bound=madd(*bound,*mmul(weight,0.,d[axis,k],0.))
        out.append(float(ihi(*mdiv(*bound,radii[i],0.))))
    fourth=nuisance['quartic_polynomial_axis_absolute_bounds']
    norm=float(ihi(*msqrt(ihi(*madd(*mmul(fourth[0],0.,fourth[0],0.),
                                   *mmul(fourth[1],0.,fourth[1],0.))),0.)))
    base=np.array(readout['unaugmented_complex_coefficient_row_norms_upper'])
    extra=ihi(*mdiv(*mmul(base,0.,ihi(*mmul(8.,0.,norm,0.)),0.),radii,0.))
    total=ihi(*madd(np.array(out),0.,extra,0.))
    return dict(cubic_weighted_phase_quadratic_coefficients=out,
                quartic_weighted_phase_quadratic_coefficients=extra.tolist(),
                complete_weighted_phase_quadratic_coefficients=total.tolist(),
                maximum_weighted_phase_quadratic_coefficient=float(max(total)),
                phase_in_radians=True,optical_tail_phase_effect_is_separate=True,
                optical_record_evaluations=0)
