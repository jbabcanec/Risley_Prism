> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/HARDWARE_TRANSPORT_2026_09_27.md)

# Explicit seven-degree hardware transport

This follow-up keeps all seven non-rotor outer coordinates unknown. It
supplies a uniform forward variation bound, which can be combined with a
rotor bound and an independently certified anchor residual to localize
compatible inner coordinates. It does not identify the outer coordinates
or certify any observed-data exclusion by itself.

The domain is the native hardware/source prior and the three signed
wedge angles in [-7,7] degrees. Rotor states are arbitrary. The existing
seven-degree branch theorem covers every state along the paths used below.
No optical states, observations, derivative boxes, expression values or
forward/inverse trials are evaluated. This is free differential algebra
and exact arithmetic on previously proved scalar envelopes.

The result, per axis and uniformly in time, is

    |F_n1| < 12d, |F_n2| < 12d, |F_n3| < 10d,
    |F_beta| < 52d                  (beta in radians),
    |F_beta_degrees| < (286/315)d,
    |F_d| < 145/64, |F_g| < 12265/4032.                 (1)

Here d is the workpiece distance, g the shared gap and beta that axis's
beam angle. The other axis's beam angle has zero derivative in this
axis-separated canonical model. These are upper bounds on sensitivity,
not inverse error constants. Earlier whole-envelope transport and outer
profiling arguments are credited in OUTSIDE_PHASE_ENVELOPES_2026_09_17,
NATIVE_OUTER_PROFILE_2026_09_22 and the September17 exclusion notes. The
new contribution is explicit source-uniform seven-degree constants for
all seven hardware coordinates, using the frozen v10/v11 envelopes.

## 1. Exact index derivatives retain the correlated factors

At one prism use the established quantities

    B=sqrt(n^2-a^2), c=sqrt(1-s^2),
    q=ac+Bs, T=Bc-as, R=sqrt(1-q^2),
    b=qc-Rs, v=qs+Rc, M=BR/(vT),
    Q=P+3a/B, P_next=M Q+ell*b/v.

All denominators are positive. Differentiating with respect to n while
holding incoming a,P and effective sine s fixed gives

    b_n=n*s*v/(B*R),
    M_n=-M*n [a*s/(B^2*T)+s^2/(B*R^2*v)],
    (P_next)_n=M_n Q-3M*a*n/B^3+ell*b_n/v^3.           (2)

For the multiplier identity, logarithmic differentiation gives

    M_n/M=n/B^2 - n*q*s/(B*R^2)
                  + n*b*s/(B*R*v) - n*c/(B*T).

Combine the first and last terms using T-Bc=-as, and the middle terms
using -qv+bR=-s(q^2+R^2)=-s. This proves (2) without separating the
correlated multiplier into unrelated intervals. No sign is assigned to
M_n or the total index response.

## 2. Uniform adjoint envelopes

Use the frozen response envelopes, with indices i=1,2,3:

    U=11/8, D0=37/256, nmax=29/16,
    a_cap=(7/16,7/12,3/4), Bmin=(6/5,8/7,21/20),
    Rmin=(11/15,9/16,1/5), Vmin=(13/16,2/3,2/5),
    m=(3072/3577,55296/69445,57344/100589),
    Qcap=(285/32,3527/256+7g/9,302299/14336+1115g/504).

They give M_i<U, M_i>m_i, v_i>Vmin_i and |Q_i|<=Qcap_i.
Set Zbar_i=U^(3-i), ell=(g,g,d) and

    Jbar_i=(3/Bmin_i)[1+(a_cap_i/Bmin_i)^2],
    E3=0,
    E_(i-1)=Zbar_i*U*Jbar_i
       +Zbar_i*(ell_i+D0*Qcap_i)/(m_i*Vmin_i^3)+E_i/m_i.

The exact adjoint recurrence in SEVEN_DEGREE_RESPONSE_ENVELOPES implies
|partial F/partial a_i|<E_i for i<3, with the final adjoint exactly zero.
Every E is affine in d,g with nonnegative coefficients. In particular
these bounds include changing incoming direction, all downstream prisms,
source-dependent positions and both gap propagation terms.

Because c>99/100, define positive

    Tmin_i=(99/100)Bmin_i-a_cap_i/8,
    MN_i=U*nmax [a_cap_i/(8 Bmin_i^2 Tmin_i)
                            +1/(64 Bmin_i Rmin_i^2 Vmin_i)].

Then |M_n_i|<MN_i. Combining (2) with the downstream adjoint gives

    |F_ni| < H_i,
    H_i=Zbar_i[MN_i*Qcap_i+3U*a_cap_i*nmax/Bmin_i^3]
       +nmax/(8 Bmin_i Rmin_i)
                       [Zbar_i*ell_i/Vmin_i^2+E_i].    (3)

The propagation term uses b_n/v^3=n*s/(B R v^2); it retains that
cancellation. The E_i term uses v<=1. Each H_i is affine in d,g with
positive constant and nonnegative linear coefficients. Therefore H_i/d
is maximized on d in [50,200], g in [2,15] at d=50,g=15. Exact rational
comparison gives H_i/d<(12,12,10). For orientation only, the rational
upper envelopes there are approximately (11.230,11.830,9.599).

## 3. Beam and geometry

The source-to-first-prism state is a0=sin(beta), P0=p+6tan(beta),
so differentiation gives

    F_beta=(partial F/partial a0)cos(beta)+6G sec^2(beta).

The whole beam prior has |tan(beta)|<15/32 and G<U^3. Thus

    |F_beta| < E0+6U^3[1+(15/32)^2] < 52d.            (4)

The last comparison again maximizes the affine numerator divided by d
at d=50,g=15; its rational value is below 51.087. Using pi<22/7 and
conversion pi/180 proves the degree bound 286d/315.

Directions do not depend on geometry. Consequently, exactly,

    F_d=b3/v3,
    F_g=M3(M2*b1/v1+b2/v2).

The established slopes 7/9,8/7,145/64 and M<U give the final two
constants in (1), since U^2*(7/9)+U*(8/7)=12265/4032.

## 4. A full hardware cell bound

Fix any inner tuple x=(A1,A2,A3,pX,pY) in its native seven-degree/source
domain and any rotor tuple. Let h,h0 be two native hardware tuples,
and let dmax=max(d,d0). Write dn_i=|n_i-n0_i| and similarly dd,dg and
dbx,dby, with beam differences in degrees. Integrate along the straight
hardware segment, which stays inside the native prior. From (1),

    ||F(h,x)-F(h0,x)||_sup <= E_h,

    E_h=dmax[12dn1+12dn2+10dn3+(286/315)max(dbx,dby)]
                         +(145/64)dd+(12265/4032)dg.  (5)

The record sup norm is the maximum over both axes and all samples.
The same E_h bounds max-axis RMS. Per-axis versions replace the beam
maximum by that axis's beam difference. Parameter-cell radii may replace
each absolute difference, with a distance upper bound replacing dmax.
Zero differences give zero nonstrict bounds; no impossible strict 0<0
conclusion is used.

For changing hardware AND rotors, telescope through an intermediate
system with one endpoint's hardware and the other endpoint's rotors.
All systems retain the same inner x. Add the hardware envelope to the
rotor envelope with the relevant distance upper bound. This yields an
actual full-thirteen-outer-coordinate variation bound on the seven-degree
domain. Candidate rotors need not have sign coverage; only the reference
fiber used by a separate inner inverse theorem needs that property.

This permits necessary localization tests for all eighteen unknowns.
It neither lower-bounds separation between distinct hardware tuples nor
provides a useful global cover size. On a broad cell the bound can be
vacuous; no optical residual or source-bound exclusion was run.

Evidence: experiments/hardware_transport_2026_09_27.py. Its report hashes
this note, the script and the frozen input proofs; it runs only free
algebra and exact scalar-envelope checks.
