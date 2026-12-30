"""Finite native-grid polynomial coefficient certificates, not optical fits.

The reusable linear witnesses bound a requested Taylor-coefficient row by
record error, a separately supplied optical Taylor tail, rotor uncertainty,
and a separately justified coefficient norm bound. Null directions are
reported instead of silently identifying regression and Taylor coefficients.
"""
from fractions import Fraction as F
from itertools import product
from math import isqrt

from .constructive_rotor_tolerances import _sqrt_upper,pi_bounds,TIME_VARIANCE
from .physical_jet import CUBIC_POWERS


def powers(degree):
    if not isinstance(degree,int) or not 0<=degree<=8:raise ValueError('Expected degree0 through8')
    return tuple(p for p in product(range(degree+1),repeat=3) if sum(p)<=degree)


def chebyshev_coefficients(degree):
    out=[(1,)]
    if degree:out.append((0,1))
    for j in range(2,degree+1):
        row=[0]*(j+1)
        for k,v in enumerate(out[-1]):row[k+1]+=2*v
        for k,v in enumerate(out[-2]):row[k]-=v
        out.append(tuple(row))
    return tuple(out)


def selected_monomial_map(degree):
    basis=powers(degree);cc=chebyshev_coefficients(degree)
    return tuple(tuple(cc[m[0]][p[0]]*cc[m[1]][p[1]]*cc[m[2]][p[2]]
                        if all(pp<=mm for pp,mm in zip(p,m)) else 0 for m in basis)
                 for p in CUBIC_POWERS)


def exact_dft_quotient(bins,degree,axis):
    """Exact raw-Chebyshev sampling quotient at zero origin phase.

    Frequencies are bins/10 Hz. Fourier rows are rational Gaussian numbers
    with denominator at most8. Their real/imaginary parts yield an integer
    matrix of exactly the same real nullspace as the200 native samples.
    """
    import sympy as S
    from sympy.polys.matrices import DomainMatrix
    if len(bins)!=3 or axis not in (0,1):raise ValueError('Expected three integer bins and axis0/1')
    if any(int(v)!=v for v in bins):raise ValueError('Expected integer DFT bins')
    basis=powers(degree);rows=[[0]*len(basis) for _ in range(400)]
    for j,p in enumerate(basis):
        support=sum(a>0 for a in p);weight=8//(2**support)
        for m in product(*[(-a,a) if a else (0,) for a in p]):
            frequency=sum(a*b for a,b in zip(m,bins))%200
            phase=(-sum(m)*axis)%4
            if phase==0:rows[frequency][j]+=weight
            elif phase==2:rows[frequency][j]-=weight
            elif phase==1:rows[200+frequency][j]+=weight
            else:rows[200+frequency][j]-=weight
    matrix=S.Matrix([row for row in rows if any(row)])
    reduced,pivots=DomainMatrix.from_Matrix(matrix).to_field().rref()
    rr=reduced.to_Matrix();free=[j for j in range(len(basis)) if j not in pivots]
    null=[]
    for j in free:
        v=[S.Integer(0)]*len(basis);v[j]=S.Integer(1)
        for row,pivot in enumerate(pivots):v[pivot]=-rr[row,j]
        null.append(tuple(F(x) for x in v))
    select=selected_monomial_map(degree)
    identifiable=tuple(all(sum(F(a)*b for a,b in zip(row,v))==0 for v in null) for row in select)
    return dict(degree=degree,axis=axis,bins=tuple(map(int,bins)),column_count=len(basis),
                exact_rank=len(pivots),nullity=len(free),powers=basis,
                selected_cubic_rows_identifiable=identifiable,
                unidentifiable_cubic_rows=tuple(p for p,ok in zip(CUBIC_POWERS,identifiable) if not ok),
                null_basis=tuple(null),sample_matrix=matrix,
                entire_time_identity=False,optical_record_evaluations=0)


def interval_polynomial_design(frequencies,origin_turns,degree,*,bits=100):
    """Outward dyadic trigonometry on the known native clock; no record."""
    import numpy as np
    from .validated_arithmetic import DyadicContext
    from .constructive_rotor_tolerances import _outward_float
    if len(frequencies)!=3 or len(origin_turns)!=3:raise ValueError('Expected three frequencies and phase turns')
    frequencies=tuple(map(F,frequencies));origin_turns=tuple(map(F,origin_turns))
    ctx=DyadicContext(bits);basis=powers(degree)
    scales={s:ctx.interval(2**s).sqrt() for s in range(4)}
    mids=np.empty((2,200,len(basis)));rads=np.empty_like(mids)
    for sample in range(200):
        trig=[ctx.sincos_turns(n*F(sample,20)+phase) for n,phase in zip(frequencies,origin_turns)]
        for axis in range(2):
            tables=[]
            for sc in trig:
                value=sc[1-axis];table=[ctx.interval(1)]
                if degree:table.append(value)
                for j in range(2,degree+1):table.append(2*value*table[-1]-table[-2])
                tables.append(table)
            for j,p in enumerate(basis):
                value=scales[sum(v>0 for v in p)]
                for i in range(3):value*=tables[i][p[i]]
                midpoint=float((value.lower+value.upper)/2)
                radius=max(abs(F(midpoint)-value.lower),abs(F(midpoint)-value.upper))
                mids[axis,sample,j]=midpoint;rads[axis,sample,j]=_outward_float(radius,True)
    return dict(midpoints=mids,radii=rads,powers=basis,frequencies=frequencies,
                origin_turns=origin_turns,degree=degree,arithmetic_bits=bits,
                optical_record_evaluations=0)


def _interval_gram(mid,rad):
    import numpy as np
    from .ivx import madd,mmul,mdiv
    count=mid.shape[1];gm=np.zeros((count,count));gr=np.zeros_like(gm)
    for am,ar in zip(mid,rad):
        value=mmul(am[:,None],ar[:,None],am[None,:],ar[None,:])
        gm,gr=madd(gm,gr,*value)
    return mdiv(gm,gr,200.,0.)


def _positive_ldl(mid,rad,lower):
    """Interval Schur elimination proving G-lower*I positive definite."""
    import numpy as np
    from .ivx import msub,mdiv,mmul,ilo
    am,ar=msub(mid.copy(),rad.copy(),float(lower)*np.eye(len(mid)),0.)
    # lower is the exact binary float supplied here.
    pivots=[]
    for i in range(len(mid)):
        pivot=float(ilo(am[i,i],ar[i,i]));pivots.append(pivot)
        if pivot<=0:return False,pivots
        if i+1==len(mid):break
        product=mmul(am[i+1:,i,None],ar[i+1:,i,None],am[None,i,i+1:],ar[None,i,i+1:])
        update=mdiv(*product,am[i,i],ar[i,i])
        am[i+1:,i+1:],ar[i+1:,i+1:]=msub(am[i+1:,i+1:],ar[i+1:,i+1:],*update)
    return True,pivots


def coefficient_sampling_certificate(design,axis):
    """Validate rank when possible and useful approximate linear readouts.

    Every binary proposal coefficient is treated as an exact rational.
    A row's identity defect is explicitly retained, even at rank loss.
    Interval operations use the repository's ivx A-fp contract.
    """
    import numpy as np
    from .ivx import madd,mmul,msub,ihi
    from .constructive_rotor_tolerances import _outward_float
    if axis not in (0,1):raise ValueError('Expected axis0/1')
    am=design['midpoints'][axis];ar=design['radii'][axis];degree=design['degree']
    basis=design['powers'];gm,gr=_interval_gram(am,ar)
    eig=np.linalg.eigvalsh(gm);lower=None;pivots=[]
    if eig[0]>0:
        for factor in (.9,.5,.1):
            proposal=float(eig[0]*factor)
            ok,pivots=_positive_ldl(gm,gr,proposal)
            if ok:lower=F(proposal);break
    gamma=lower/_sqrt_upper(lower) if lower is not None else None
    raw=selected_monomial_map(degree)
    B=np.asarray(raw,float)*np.sqrt([2**sum(x>0 for x in p) for p in basis])[None,:]
    # Minimum-L2 proposal. No numerical rank or pseudoinverse claim is trusted.
    operator=B@np.linalg.pinv(am,rcond=1e-14)
    pm=np.zeros((20,len(basis)));pr=np.zeros_like(pm)
    for j in range(200):
        pm,pr=madd(pm,pr,*mmul(operator[:,j,None],0.,am[None,j,:],ar[None,j,:]))
    # B's square roots get their own exact rational outward enclosure.
    bm=np.empty_like(B);br=np.empty_like(B)
    from .validated_arithmetic import DyadicContext
    ctx=DyadicContext(100)
    for i,row in enumerate(raw):
        for j,b in enumerate(row):
            value=ctx.interval(2**sum(x>0 for x in basis[j])).sqrt()*b
            bm[i,j]=float((value.lower+value.upper)/2)
            br[i,j]=_outward_float(max(abs(F(bm[i,j])-value.lower),abs(F(bm[i,j])-value.upper)),True)
    dm,dr=msub(pm,pr,bm,br)
    defects=[];gains=[];row_l2=[]
    for i in range(20):
        defects.append(_sqrt_upper(sum(F(float(ihi(abs(a),r)))**2 for a,r in zip(dm[i],dr[i]))))
        gains.append(sum(abs(F(v)) for v in operator[i]))
        row_l2.append(_sqrt_upper(200*sum(F(v)**2 for v in operator[i])))
    return dict(degree=degree,axis=axis,column_count=len(basis),
                verified_gram_lower=lower,verified_sampling_singular_lower=gamma,
                proposed_minimum_eigenvalue=float(eig[0]),
                interval_ldl_pivot_lower=tuple(pivots),
                monomial_row_l1_record_gains=tuple(gains),
                monomial_row_rms_record_gains=tuple(row_l2),
                monomial_row_identity_defect_l2_upper=tuple(defects),
                operator_binary=operator,optical_record_evaluations=0,
                arithmetic='dyadic design; ivx A-fp row identity/Gram; exact rational aggregation')


def rotor_design_perturbation(degree,frequency_l2_radius,midpoint_phase_l2_radius):
    """Uniform normalized-design operator bound, for all nominal rotors.

    Tensor Chebyshev columns embed isometrically into distinct label columns
    before sampling. The finite native Fourier differences are bounded by
    their Frobenius norm, irrespective of lattice aliases.
    """
    f,p=F(frequency_l2_radius),F(midpoint_phase_l2_radius)
    if min(f,p)<0:raise ValueError('Expected nonnegative certified rotor radii')
    labels=tuple(m for m in product(range(-degree,degree+1),repeat=3) if sum(map(abs,m))<=degree)
    moment=sum(m[0]*m[0] for m in labels)
    pi=pi_bounds()[1]
    bound=_sqrt_upper(moment*(p*p+(2*pi)**2*TIME_VARIANCE*f*f))
    return dict(degree=degree,label_count=len(labels),isotropic_label_second_moment=moment,
                normalized_design_difference_upper=bound,
                frequency_l2_radius=f,midpoint_phase_l2_radius=p,
                all_phases_and_frequencies_allowed=True)


def coefficient_error_enclosure(certificate,*,record_error,taylor_tail,
                                coefficient_l2_bound,rotor_design_difference=0):
    """Finite error of R*y as an enclosure of actual Taylor coefficients.

    coefficient_l2_bound bounds the normalized Chebyshev coefficients of the
    Taylor polynomial. For the rotor term only nonconstant coefficients are
    needed; using this full bound is conservative. Optical tails and clock/
    projection arithmetic must be supplied honestly; no optical claim follows
    from a polynomial fixture alone.
    """
    eta,tail,M,delta=map(F,(record_error,taylor_tail,coefficient_l2_bound,rotor_design_difference))
    if min(eta,tail,M,delta)<0:raise ValueError('Expected nonnegative error/norm bounds')
    radii=tuple(g*(eta+tail)+(defect+h*delta)*M
               for g,h,defect in zip(certificate['monomial_row_l1_record_gains'],
                    certificate['monomial_row_rms_record_gains'],
                    certificate['monomial_row_identity_defect_l2_upper']))
    return dict(cubic_monomial_error_radii=radii,record_error=eta,taylor_tail=tail,
                normalized_chebyshev_coefficient_l2_bound=M,rotor_design_difference=delta,
                conditional_on_supplied_physical_tail_and_coefficient_bounds=True,
                optical_record_evaluations=0)
