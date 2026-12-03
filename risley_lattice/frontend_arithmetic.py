"""A posteriori arithmetic certificates for the blind three-tone frontend.

SVD and eigenvector routines supply proposals only. Exact rational Hankel
compressions, projector residuals and unit-node eigenvector residuals bind
accepted proposals directly to the unknown separated three-tone signal.
No optical model is evaluated. A supplied physical signal-class envelope
is an explicit premise; a failed certificate is inconclusive.
"""
from dataclasses import dataclass
from fractions import Fraction as F

from .constructive_rotor_tolerances import _sqrt_upper,pi_bounds
from .validated_arithmetic import Dyadic,DyadicContext


@dataclass(frozen=True)
class Complex:
    real: object
    imag: object=F(0)
    @staticmethod
    def cast(value):
        if isinstance(value,Complex):return value
        if isinstance(value,complex):return Complex(F(value.real),F(value.imag))
        if isinstance(value,(tuple,list)) and len(value)==2:return Complex(F(value[0]),F(value[1]))
        return Complex(value if isinstance(value,Dyadic) else F(value))
    def __add__(self,value):
        v=self.cast(value);return Complex(self.real+v.real,self.imag+v.imag)
    __radd__=__add__
    def __neg__(self):return Complex(-self.real,-self.imag)
    def __sub__(self,value):return self+-self.cast(value)
    def __rsub__(self,value):return self.cast(value)+-self
    def __mul__(self,value):
        v=self.cast(value)
        return Complex(self.real*v.real-self.imag*v.imag,self.real*v.imag+self.imag*v.real)
    __rmul__=__mul__
    def conjugate(self):return Complex(self.real,-self.imag)
    def squared_norm(self):return self.real*self.real+self.imag*self.imag
    def reciprocal(self):return self.conjugate()*(F(1)/self.squared_norm())
    def __truediv__(self,value):return self*self.cast(value).reciprocal()
    def __rtruediv__(self,value):return self.cast(value)*self.reciprocal()


def _complex(value):
    c=Complex.cast(value);return Complex(F(c.real),F(c.imag))


def _adjoint(a):return [[value.conjugate() for value in row] for row in zip(*a)]


def _multiply(a,b):
    cols=list(zip(*b))
    return [[sum((x*y for x,y in zip(row,col)),Complex(F(0))) for col in cols] for row in a]


def _inverse(a):
    n=len(a)
    if any(len(row)!=n for row in a):raise ValueError('Expected square matrix')
    rows=[list(row)+[Complex(F(i==j)) for j in range(n)] for i,row in enumerate(a)]
    for j in range(n):
        pivot=next((i for i in range(j,n)
            if _interval_abs_lower(rows[i][j].real)**2+_interval_abs_lower(rows[i][j].imag)**2>0),None)
        if pivot is None:raise ValueError('The exact proposed matrix is singular')
        rows[j],rows[pivot]=rows[pivot],rows[j]
        div=rows[j][j]
        rows[j]=[v/div for v in rows[j]]
        for i in range(n):
            if i==j:continue
            factor=rows[i][j]
            rows[i]=[x-factor*y for x,y in zip(rows[i],rows[j])]
    return [row[n:] for row in rows]


def _sqrt_lower(x):
    x=F(x)
    if x<0:raise ValueError('Negative square root')
    return x/_sqrt_upper(x) if x else F(0)


def _gram_bounds(a):
    gram=_multiply(_adjoint(a),a)
    lower=[];upper=[]
    for i,row in enumerate(gram):
        assert row[i].imag==0
        off=sum((_sqrt_upper(v.squared_norm()) for j,v in enumerate(row) if j!=i),F(0))
        lower.append(row[i].real-off);upper.append(row[i].real+off)
    return min(lower),max(upper),gram


def _centered_hankel(record,shift):
    h=[[record[i+j+shift] for j in range(91)] for i in range(90)]
    rowmean=[sum(row,Complex(F(0)))/91 for row in h]
    colmean=[sum(col,Complex(F(0)))/90 for col in zip(*h)]
    mean=sum(rowmean,Complex(F(0)))/90
    return [[v-rowmean[i]-colmean[j]+mean for j,v in enumerate(row)] for i,row in enumerate(h)]


def _interval_complex(value,ctx):return Complex(ctx.interval(value.real),ctx.interval(value.imag))


def _interval_abs_upper(value):
    return max(abs(value.lower),abs(value.upper)) if isinstance(value,Dyadic) else abs(F(value))


def _interval_abs_lower(value):
    if not isinstance(value,Dyadic):return abs(F(value))
    return F(0) if value.lower<=0<=value.upper else min(abs(value.lower),abs(value.upper))


def _interval_norm_upper(values):
    return _sqrt_upper(sum((_interval_abs_upper(v.real)**2+_interval_abs_upper(v.imag)**2 for v in values),F(0)))


def _node(turns,ctx):
    sine,cosine=ctx.sincos_turns(F(turns));return Complex(cosine,sine)


def certify_blind_pencil(record,left_basis,right_basis,node_proposals,*,
                         normalized_pointwise_error,epsilon,bits=160):
    """Certify rational frequency centers directly, without an exact SVD.

    Record entries are exact rationals/binary complex values. left/right
    bases have shape90x3 and91x3. For each lag1,20, node_proposals supplies
    three rational frequency coordinates and three complex eigenvectors;
    lag1 coordinates are Hz and lag20 coordinates are cycles modulo1 Hz.

    The premise is the same broad physical three-tone class: .3<=|N|<=3.5,
    signed pair gap>=.5, leading amplitude>=4.6, and a pointwise normalized
    arbitrary residual bounded by delta. Signal sigma3>=222*epsilon.
    No fixed true centers, phases or optimizer status are consulted.
    """
    z=tuple(map(_complex,record));u=[list(map(_complex,row)) for row in left_basis]
    v=[list(map(_complex,row)) for row in right_basis]
    delta,ep=F(normalized_pointwise_error),F(epsilon)
    if len(z)!=200 or len(u)!=90 or len(v)!=91 or any(len(row)!=3 for row in u+v):
        raise ValueError('Expected200 samples and90x3/91x3 proposed bases')
    if delta<0 or ep<=0:raise ValueError('Invalid signal-class envelope')
    gl,gu,G=_gram_bounds(u);vl,vu,_=_gram_bounds(v)
    if min(gl,vl)<=0:raise ValueError('Proposed subspace basis is not certified independent')
    uh=_adjoint(u);h0=_centered_hankel(z,0);uh0=_multiply(uh,h0)
    projected=_multiply(_multiply(u,_inverse(G)),uh0)
    residual_sq=sum(((a-b).squared_norm() for row,proj in zip(h0,projected) for a,b in zip(row,proj)),F(0))
    observed_projection_residual=_sqrt_upper(residual_sq)
    noise=91*ep*delta
    angle=(observed_projection_residual+noise)/(222*ep)
    if angle>=1:raise ValueError('Proposed left subspace does not capture the signal')
    # For an orthonormal basis of range(U), principal-angle capture gives
    # sigma_min(Ubar*W)>=sqrt(718/15)*(1-angle). Raw U adds sqrt(gu/gl).
    kappa=_sqrt_upper(gu/gl)*_sqrt_upper(F(116)/F(718,15))/(1-angle)
    a0=_multiply(uh0,v);a0_lower_squared,_,_=_gram_bounds(a0)
    if a0_lower_squared<=0:raise ValueError('Compressed observed Hankel is not certified invertible')
    a0_lower=_sqrt_lower(a0_lower_squared);a0_inverse=_inverse(a0)
    compressed_noise=_sqrt_upper(gu*vu)*noise
    # This also proves the exact signal compression B0 is invertible.
    if a0_lower<=compressed_noise:raise ValueError('Compression may lose a true signal direction')
    difference=(1+kappa)*compressed_noise/a0_lower
    ctx=DyadicContext(bits);lag_rows={}
    for lag in (1,20):
        proposal=node_proposals[lag]
        frequencies=tuple(map(F,proposal['frequencies']))
        vectors=[list(map(_complex,row)) for row in proposal['vectors']]
        if len(frequencies)!=3 or len(vectors)!=3 or any(len(row)!=3 for row in vectors):
            raise ValueError('Expected three unit-node coordinates and eigenvectors per lag')
        if lag==1 and any(abs(n)>10 for n in frequencies):raise ValueError('Short frequency is outside its principal branch')
        if lag==20 and any(abs(n)>F(1,2) for n in frequencies):raise ValueError('Long frequency is outside its principal branch')
        a=_multiply(_multiply(uh,_centered_hankel(z,lag)),v)
        pencil=_multiply(a,a0_inverse)
        nodes=[];radii=[];residuals=[]
        for n,vec in zip(frequencies,vectors):
            norm_lower=_sqrt_lower(sum((w.squared_norm() for w in vec),F(0)))
            if norm_lower<=0:raise ValueError('Zero eigenvector proposal')
            node=_node(n*F(lag,20),ctx);nodes.append(node)
            image=[row[0] for row in _multiply(pencil,[[w] for w in vec])]
            error=[_interval_complex(w,ctx)-node*_interval_complex(x,ctx) for w,x in zip(image,vec)]
            eigres=_interval_norm_upper(error)/norm_lower
            residuals.append(eigres);radii.append(kappa*(difference+eigres))
        radius=max(radii)
        if radius>=1:raise ValueError('A certified node disk reaches zero')
        for i in range(3):
            for j in range(i):
                d=nodes[i]-nodes[j]
                lower=_sqrt_lower(_interval_abs_lower(d.real)**2+_interval_abs_lower(d.imag)**2)
                if lower<=radii[i]+radii[j]:raise ValueError('Certified unit-node disks do not force distinct true nodes')
        frequency_error=10*radius/(pi_bounds()[0]*(1-radius)*lag)
        if lag==1 and any(abs(n)>F(7,2)+frequency_error for n in frequencies):
            raise ValueError('Short node cannot be unwrapped into the native speed prior')
        lag_rows[lag]=dict(frequencies=frequencies,node_radius=radius,
            frequency_error_hz=frequency_error,eigenvector_residuals=tuple(residuals))
    coarse,fine=lag_rows[1],lag_rows[20]
    e1,e20=coarse['frequency_error_hz'],fine['frequency_error_hz']
    if e1+e20>=F(1,2):
        raise ValueError('Certified errors are too large for unambiguous principal-branch matching')
    # Short proposals lie in[-10,10], true speeds in[-3.5,3.5], and
    # e1<.5. Therefore a close node cannot use a nonzero20-Hz alias.
    # Long proposals lie in[-.5,.5]; every true native alias uses |k|<=5.
    matches=[];indices=[]
    for n in coarse['frequencies']:
        hits=[(j,m+k) for j,m in enumerate(fine['frequencies']) for k in range(-5,6)
              if abs(m+k)<=F(7,2)+e20 and abs(n-(m+k))<=e1+e20]
        if len(hits)!=1:raise ValueError('Certified coarse/fine alias matching is not unique')
        j,center=hits[0];indices.append(j)
        lo,hi=max(center-e20,-F(7,2)),min(center+e20,F(7,2))
        if lo>hi:raise ValueError('Certified speed interval misses its native prior')
        matches.append(dict(center=(lo+hi)/2,radius=(hi-lo)/2,interval=(lo,hi)))
    if len(set(indices))!=3:raise ValueError('Two coarse nodes matched the same long node')
    radius=_sqrt_upper(sum((row['radius']**2 for row in matches),F(0)))
    return dict(frequencies_hz=tuple(row['center'] for row in matches),
        frequency_intervals=tuple(row['interval'] for row in matches),
        frequency_error_l2_hz=radius,existing_frequency_GN_gate_passed=radius<=F(1,2000),
        ordinary_frequency_unwrapping_gate_passed=True,
        coarse_plus_fine_frequency_error_upper=e1+e20,
        observed_projection_residual_upper=observed_projection_residual,
        signal_subspace_sine_upper=angle,signal_pencil_eigenvector_condition_upper=kappa,
        observed_compression_singular_lower=a0_lower,compressed_noise_norm_upper=compressed_noise,
        exact_signal_pencil_difference_upper=difference,lag_certificates=lag_rows,
        SVD_status_or_accuracy_trusted=False,eigensolver_status_or_accuracy_trusted=False,
        arithmetic='exact rational compression and projectors; outward dyadic unit-node residuals',
        physical_signal_class_is_premise=True,physical_order_recovered=False,
        optical_record_evaluations=0)


def propose_and_certify_blind_pencil(record,*,normalized_pointwise_error,epsilon,bits=160):
    """Use ordinary numerical subspaces/eigenvectors, then certify proposals."""
    import numpy as np
    z=np.asarray([complex(float(_complex(v).real),float(_complex(v).imag)) for v in record])
    rows=np.arange(90)[:,None];cols=np.arange(91)[None,:]
    def h(lag):
        a=z[rows+cols+lag]
        return a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean()
    left,_,right=np.linalg.svd(h(0),full_matrices=False)
    u=left[:,:3];v=right.conj().T[:,:3]
    a0=u.conj().T@h(0)@v
    proposals={}
    for lag in (1,20):
        pencil=(u.conj().T@h(lag)@v)@np.linalg.inv(a0)
        roots,vectors=np.linalg.eig(pencil)
        n=np.angle(roots)/(2*np.pi*lag/20)
        proposals[lag]=dict(frequencies=n.tolist(),vectors=vectors.T.tolist())
    return certify_blind_pencil(record,u.tolist(),v.tolist(),proposals,
        normalized_pointwise_error=normalized_pointwise_error,epsilon=epsilon,bits=bits)


class _CachedContext(DyadicContext):
    def pi(self):
        if not hasattr(self,'_cached_pi'):self._cached_pi=super().pi()
        return self._cached_pi
    def trig_terms(self):
        if not hasattr(self,'_cached_terms'):self._cached_terms=super().trig_terms()
        return self._cached_terms


def _profile_enclosure(record,frequencies,epsilon,ctx,*,step_required=True):
    """Interval execution of the exact three-tone plus DC profile algebra."""
    from .constructive_rotor_tolerances import MID_TIME
    z=tuple(map(_complex,record));n=tuple(map(F,frequencies));ep=F(epsilon)
    if len(z)!=200 or len(n)!=3 or ep<=0:raise ValueError('Invalid profile inputs')
    mean=sum(z,Complex(F(0)))/200
    y=[_interval_complex((v-mean)/ep,ctx) for v in z]
    tau=[F(k,20)-MID_TIME for k in range(200)]
    e=[[Complex(ctx.interval(1),ctx.interval(0))]+[_node(f*t,ctx) for f in n] for t in tau]
    adj=_adjoint(e)
    gram=[[v/200 for v in row] for row in _multiply(adj,e)]
    inverse=_inverse(gram)
    ey=[[v[0]/200] for v in _multiply(adj,[[a] for a in y])]
    amplitudes=[row[0] for row in _multiply(inverse,ey)]
    fitted=[row[0] for row in _multiply(e,[[a] for a in amplitudes])]
    residual=[a-b for a,b in zip(y,fitted)]
    if not step_required:return dict(amplitudes=amplitudes,residual=residual)
    einverse=_multiply(e,inverse);columns=[]
    pi=ctx.pi()
    for j in range(3):
        w=[value[j+1]*Complex(F(0),2*pi*t) for value,t in zip(e,tau)]
        direct=[a*amplitudes[j+1] for a in w]
        ed=[[v[0]/200] for v in _multiply(adj,[[a] for a in direct])]
        projected=[row[0] for row in _multiply(einverse,ed)]
        wr=sum((a.conjugate()*b for a,b in zip(w,residual)),Complex(F(0)))/200
        columns.append([-a+b-row[j+1]*wr for a,b,row in zip(direct,projected,einverse)])
    jacobian=[list(row) for row in zip(*columns)]
    jj=_multiply(_adjoint(jacobian),jacobian)
    jr=_multiply(_adjoint(jacobian),[[v] for v in residual])
    normal=[[Complex(v.real/200,F(0)) for v in row] for row in jj]
    rhs=[[Complex(-row[0].real/200,F(0))] for row in jr]
    step=[row[0].real for row in _multiply(_inverse(normal),rhs)]
    return dict(step_intervals=tuple(step),amplitudes=amplitudes,
                step_midpoint=tuple(v.midpoint for v in step),
                step_arithmetic_error_l2_upper=_sqrt_upper(sum((v.width*v.width/4 for v in step),F(0))))


def certified_phasor_turns(amplitudes,*,arithmetic_allowance=F(1,10**8),bits=160):
    """Check proposed phase turns by interval rotation, not trusted atan2.

    The supplied intervals must enclose the exact LS amplitudes. A positive
    rotated real part and |imaginary|/real bound certify the angular error.
    The ordinary angle function proposes a rational turn coordinate only.
    """
    import math
    ctx=_CachedContext(bits);allowance=F(arithmetic_allowance)
    if allowance<0:raise ValueError('Negative phase arithmetic allowance')
    phases=[];bounds=[]
    for a in amplitudes:
        real=a.real.midpoint;imag=a.imag.midpoint
        turns=F(math.atan2(float(imag),float(real))/(2*math.pi))
        rotated=a*_node(turns,ctx).conjugate()
        if rotated.real.lower<=0:raise ValueError('The computed phase sector is unresolved')
        error=_interval_abs_upper(rotated.imag)/rotated.real.lower
        if error>allowance:raise ValueError('The requested phase arithmetic error was not certified')
        phases.append(turns);bounds.append(error)
    return dict(raw_midpoint_phasor_turns=tuple(phases),
                phase_arithmetic_error_radians=tuple(bounds),arithmetic_allowance=allowance,
                atan2_accuracy_trusted=False)


def validated_three_line_refinement(record,initial_frequencies,*,normalized_record_error,
                                    epsilon,bits=160,each_update_error=F(1,10**12),
                                    phase_arithmetic_error=F(1,10**8)):
    """Execute32 validated frequency steps and certify final phasor phases.

    The caller has certified the initial l2 frequency error <=.0005Hz and
    the physical three-line signal class. At each step integer interval
    arithmetic encloses the exact GN update; its rational midpoint is used.
    The finite theorem charges the verified step error explicitly. Interval
    division or gate failure is inconclusive, never physical impossibility.
    """
    from .constructive_blind_rotor import three_line_profile_transfer
    n=tuple(map(F,initial_frequencies));ctx=_CachedContext(bits)
    delta,allowance=F(normalized_record_error),F(each_update_error)
    stages=[];arithmetic_bounds=[]
    for radius in (F(1,2000),F(1,20000)):
        if stages and stages[-1]['frequency_error_l2_hz_upper']>radius:
            raise ValueError('First validated stage did not enter the second frequency ball')
        transfer=three_line_profile_transfer(normalized_record_error=delta,
            iterations=16,initial_radius=radius,each_update_error=allowance)
        for _ in range(16):
            enclosed=_profile_enclosure(record,n,epsilon,ctx)
            error=enclosed['step_arithmetic_error_l2_upper']
            if error>allowance:raise ValueError('Frequency step arithmetic exceeds the declared allowance')
            n=tuple(v+d for v,d in zip(n,enclosed['step_midpoint']))
            arithmetic_bounds.append(error)
        transfer['inverse_execution_arithmetic_certified']=True
        transfer['each_update_error_charged']=allowance
        stages.append(transfer)
    final=_profile_enclosure(record,n,epsilon,ctx,step_required=False)
    phases=certified_phasor_turns(final['amplitudes'][1:],
        arithmetic_allowance=phase_arithmetic_error,bits=bits)
    return dict(frequencies_hz=n,raw_midpoint_phasor_turns=phases['raw_midpoint_phasor_turns'],
        frequency_error_l2_hz_upper=stages[-1]['frequency_error_l2_hz_upper'],
        midpoint_phase_error_componentwise_radians_upper=
            stages[-1]['midpoint_phasor_phase_l2_error_upper']+F(phase_arithmetic_error),
        stages=stages,total_frequency_updates=32,
        each_update_arithmetic_allowance=allowance,
        maximum_executed_update_arithmetic_error=max(arithmetic_bounds),
        phase_certificate=phases,execution_arithmetic_certified=True,
        initial_frequency_ball_and_signal_class_are_premises=True,
        all_input_acceptance_or_runtime_proved=False,optical_record_evaluations=0)


def validated_blind_frontend(record,*,normalized_pointwise_error,epsilon,bits=160,
                             each_update_error=F(1,10**12),phase_arithmetic_error=F(1,10**8)):
    """Accepted-record blind frontend, with every execution error checked."""
    pencil=propose_and_certify_blind_pencil(record,
        normalized_pointwise_error=normalized_pointwise_error,epsilon=epsilon,bits=bits)
    if not pencil['existing_frequency_GN_gate_passed']:
        raise ValueError('The certified blind pencil did not enter the frequency basin')
    refinement=validated_three_line_refinement(record,pencil['frequencies_hz'],
        normalized_record_error=normalized_pointwise_error,epsilon=epsilon,bits=bits,
        each_update_error=each_update_error,phase_arithmetic_error=phase_arithmetic_error)
    return dict(pencil_certificate=pencil,refinement_certificate=refinement,
        frequencies_hz=refinement['frequencies_hz'],
        raw_midpoint_phasor_turns=refinement['raw_midpoint_phasor_turns'],
        frequency_error_l2_hz_upper=refinement['frequency_error_l2_hz_upper'],
        midpoint_phase_error_componentwise_radians_upper=
            refinement['midpoint_phase_error_componentwise_radians_upper'],
        accepted_record_frontend_execution_certified=True,
        supplied_physical_signal_class_envelope_required=True,
        all_input_acceptance_or_runtime_proved=False,optical_record_evaluations=0)
