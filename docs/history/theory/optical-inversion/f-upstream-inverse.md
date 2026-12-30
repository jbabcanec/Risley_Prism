> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/F_upstream_inverse.md)

# F. An upstream inverse that includes normal incidence

2026-09-29. Exact reconstruction and explicit error propagation. The input
is the direction and position of the ray entering prism 2 as functions of
the normalized tilt u of prism 1. Producing that input from scan data
remains an obligation of E and the assembly.

The existing F_upstream_lipschitz.md gives a different inverse using
finite symmetric pairs at larger tilts. This coefficient route is
included because E2 supplies entering rays only on a guaranteed small
upstream interval; it does not replace that existing finite-pair proof.

Angles in this note are in radians. Taylor coefficients include the
factorial: h(u)=sum c_j u^j. Do not substitute raw third derivatives for c3.

## 1. Angular reconstruction without division by incidence

Let beta be the direction incident on prism 1, T=tan(beta), A=sin(ax1),
and n=n1. The outgoing direction is

    h(u)=arcsin(n sin(alpha+arcsin(Au)))-arcsin(Au),
    alpha=arcsin(sin(beta)/n).

At u=0, h(0)=beta. Put

    F=n cos(alpha)/cos(beta)-1 > 0, H=1+3T^2.

### Lemma F1 (first and third angular coefficients)

    c1=A F,
    c3=A^3 F [1+(F+1)(F+2)H]/6.                         (F1)

Proof. For D(phi)=arcsin(n sin(alpha+phi))-phi, differentiate at zero:
D'=F and

    D'''=n cos(alpha)(n^2-1)(1+2 sin(beta)^2)/cos(beta)^5
         =F(F+1)(F+2)(1+3T^2).

Here n^2-1=cos(beta)^2 F(F+2). Composition with
arcsin(Au)=Au+A^3 u^3/6+O(u^5) proves (F1). These are identities of
analytic germs; there is no finite-difference approximation in them. QED.

### Theorem F2 (exact inverse, all native incidences)

If A!=0, beta,c1,c3 determine A,n uniquely on n>1, |beta|<pi/2.
Set R=6 c3/c1^3. The equation

    R=H+3H/F+(1+2H)/F^2                               (F2)

is strictly decreasing from infinity to H as F goes from zero to
infinity. Thus R>H and its unique positive solution is

    F=[3H+sqrt(9H^2+4(R-H)(1+2H))]/[2(R-H)],
    A=c1/F,
    n=sqrt(((F+1)^2+T^2)/(1+T^2)).                     (F3)

Proof. The derivative of the right side of (F2) is
-3H/F^2-2(1+2H)/F^3<0. The displayed root solves the resulting quadratic
and is the sole positive root. The last two formulas follow from the
definitions. The recovered sign of A is the sign of c1. QED.

At normal incidence H=1 and the same formulas apply. This replaces the
earlier formula using c2/T, which fails when T=0. No normal-incidence
case split, nonzero lateral coordinate, or generic-rank hypothesis is used.

## 2. Explicit Lipschitz constants for the angular readout

For two compatible angular responses assume declared bounds

    0<Amin<=|A|<=Amax, nmin<=n<=nmax, |T|<=Tmax,
    Fmin<=F<=Fmax, |c1|>=cmin>0, |c1|<=C1, |c3|<=C3,

and the same sign of A. One may take

    Fmin=nmin-1,
    Fmax=nmax*sqrt(1+Tmax^2)-1,
    cmin=Amin*Fmin, C1=Amax*Fmax,
    C3=Amax^3 Fmax[1+(Fmax+1)(Fmax+2)(1+3Tmax^2)]/6.

Let e1,e3,eT bound the pairwise errors in c1,c3,T. Then

    eR=6 e3/cmin^3 + 18 C3 e1/cmin^4,
    eH=6 Tmax eT,
    eF=(Fmax^2/3)[eR+(1+3/Fmin+2/Fmin^2)eH],
    eA=e1/Fmin+C1 eF/Fmin^2,
    en=(Fmax+1)eF/nmin
          + Tmax Fmax(Fmax+2)eT/nmin.                 (F4)

Proof. The same-sign segment between c1 values stays outside (-cmin,cmin),
so differentiating 6c3/c1^3 gives eR. Subtract (F2) first at fixed H
and then at fixed F. Its F derivative has magnitude at least 3/Fmax^2
and its H derivative is at most 1+3/Fmin+2/Fmin^2. This proves eF without
assuming that the straight segment between physical parameters is
physical. For n, bound the difference of n^2 using its displayed rational
expression on the (F,T) rectangle, then divide by n+n'>=2nmin at the
physical endpoints. This avoids assuming that intermediate rectangle
points have n>=nmin. The A bound follows directly from its quotient. QED.

If the angular function is known to pairwise error e0 at u=0, then
eT<=(1+Tmax^2)e0. Wedge error in radians is at most
eA/sqrt(1-Amax^2). Multiply angular errors by 180/pi for the native units.

## 3. Gap and source from position coefficients

Write P(u) for the coordinate on the entry plane of prism 2. Then

    P(u)=Q ell(u)+g t(u),
    ell=(1-m t)/(1-m tau), m=Au/sqrt(1-A^2u^2),
    t=tan(h(u)), tau=T/sqrt(n^2+(n^2-1)T^2),
    Q=p+6T+3tau.

Let P0,P1 be its constant and first Taylor coefficients. Direct
differentiation gives

    P0=Q+gT,
    P1/A=g(1+T^2)F+Q(tau-T).

### Theorem F3 (geometry and source)

Set D=(1+T^2)F-T(tau-T). Then

    D>=Fmin>0,
    g=[P1/A-P0(tau-T)]/D,
    p=P0-(g+6)T-3tau.                                  (F5)

Proof. tau and T have the same sign and |tau|<=|T|, so
-T(tau-T)>=0. Substitution of Q=P0-gT proves the formulas. QED.

This works at normal incidence and zero source offset. Either axis is
sufficient when A!=0. The gap recovered from the two axes must agree.

Here are explicit pairwise error constants. Declare |P0|<=P0max,
|P1|<=P1max, |tau|<=taumax and 0<=g<=gmax. For eP0,eP1 and the angular
errors from (F4), define

    etau=(nmax^2/nmin^3)eT
           +[nmax Tmax(1+Tmax^2)/nmin^3]en,
    eD=(1+Tmax^2)eF+[2Tmax(Fmax+1)+taumax]eT+Tmax etau,
    eU=eP1/Amin+P1max eA/Amin^2
           +(taumax+Tmax)eP0+P0max(etau+eT),
    eg=(eU+gmax eD)/Fmin,
    ep=eP0+Tmax eg+(gmax+6)eT+3etau.                    (F6)

The reciprocal-A bound uses the already matched sign. The tau derivative
bounds follow by differentiating its displayed expression; its radical
is at least nmin. For g use U'=g'D' and U=gD, whence
|g'-g|<=(|U'-U|+|g||D'-D|)/D'. The p formula completes the proof.
All position bounds can be taken from the native box and (F5).

## 4. Finite values in place of derivatives

The following elementary lemma makes the readout finite. Suppose f is
holomorphic on |u|<=r, bounded there by M, and its values at
u=0,h,2h,3h are available to error e, with 0<h<=r/6. Let V_jk=j^k,
j,k=0,...,3. The coefficient estimates are

    c_hat_k=h^(-k) sum_j (V^(-1))_kj f_hat(jh).

Then

    |c_hat_k-c_k| <= W_k h^(-k)[e+2M(3h/r)^4],
    (W0,W1,W2,W3)=(1,20/3,6,4/3).                       (F7)

Proof. Cauchy's estimate bounds each coefficient by M/r^l, so the tail
past degree three at each node is at most 2M(3h/r)^4. The inverse
Vandermonde row sum proves (F7). V is an exact rational matrix. QED.

For comparing two functions use their pairwise value error and 2M in
place of M. Thus e can tend to zero with h tending to zero, and the
coefficient error tends to zero; h proportional to e^(1/4) gives a
Holder-type bound for the third coefficient. Optimizing this elementary
readout is not needed for the exact inverse.

Explicit r,M are available from the tube construction in C, applied to
one prism about s=0: choose

    r <= min(1, r_star/Amax, v0^2/(6 L_b Amax))/2.

The outgoing sine changes by at most v0^2/12 on this disk. Since its
real squared vertical component is at least v0^2, the positive square
root in arcsin stays analytic. Integrating its derivative gives the
angle bound M_angle=pi/2+1. C's position recurrence, with D1,max=gmax,
gives M_position. Apply (F7) separately to h(u) and P(u).

## 5. Remaining interface with E

F is now explicit under its stated ray-function input, including T=0.
E2_entering_ray_readout.md now supplies the missing ray input, once
A2,n2,d are confined, uniformly on |u1|<=1/100 for native P=2 hardware.
That interval suffices for the finite-difference reconstruction in section
4 after reducing h so that 3h<=1/100. The plate-state E problem needs
a global hardware inverse. E4_global_algebraic_modulus.md now supplies
it, and N_native_accuracy.md composes E4, this note and E2 into the
longer-record theorem.
