> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/E2_entering_ray_readout.md)

# E2. Recovering the entering ray with known last-prism hardware

2026-09-29. A monotone scalar inverse and explicit stability constants.
This closes the interface from last-prism hardware to F on a small
upstream tilt interval. The hardware inverse E and physical ordering
G are still required first.

The identities and rational inequalities are checked exactly in
experiments/p2_theory_2026_09_28/EF_symbolic_2026_09_29.py.

## 1. A second-coefficient identity

Suppose the last prism's signed A!=0, index n and distance d are known.
For a fixed upstream state, write its one-axis response as a function
of normalized last tilt u:

    X(u)=d t(u)+Q ell(u), ell=(1-mt)/(1-mtau).

Let T be the unknown entering tangent. Define

    F=sqrt(n^2+(n^2-1)T^2)-1,
    tau=T/(F+1),
    H0=1+T^2+T^2/(F+1)^2,
    C=(1+T^2)(3F+4)/2+T^2/(F+1)^2.

Let X0,c2 be the constant and quadratic Taylor coefficients of X in u.
Then

    X0=dT+Q,
    c2=A^2 F[d T C-X0 H0].                            (R1)

Proof. Since m=Au+O(u^3), the quadratic coefficient may be computed
in m. At zero tilt,

    t_m=(1+T^2)F,
    t_mm=(1+T^2)T F(3F+2),
    ell_m=tau-T,
    ell_mm/2=tau(tau-T)-(1+T^2)F=-F H0.

Insert Q=X0-dT and collect terms. This gives (R1) with the displayed C.
All identities are on the positive transmitted branch. QED.

## 2. A uniform monotonicity margin

Put v=X0/d and

    f(T;n,v)=F T C-v F H0.

### Theorem R1

On

    13/10<=n<=9/5, |T|<=1/2, |v|<=9/10,

the function f is strictly increasing, with the explicit bound

    partial_T f >= mu=111/33800 > 0.                   (R2)

Consequently the unique compatible T is obtained by monotone inversion
of f(T;n,X0/d)=c2/(A^2 d) on [-1/2,1/2]. Then

    Q=X0-dT,
    P_entry=Q-3 T/sqrt(n^2+(n^2-1)T^2).                (R3)

Proof. F is even, F>=3/10 and

    F'=F(F+2)T/[(F+1)(1+T^2)],
    0<=F'<=2FT/(1+T^2) for T>=0.

Also H0 is even and increasing for T>=0. In fact the derivative of
T^2/(F+1)^2 is 2T n^2/(F+1)^4>=0. Hence

    0 <= (F H0)' <= F{ [2T/(1+T^2)] H0
                                 +2T[1+(F+1)^(-2)] }
                      <= (458/169)F,                  (R4)

using T<=1/2, F+1>=13/10 and H0<=945/676. The function C is even and
increasing for T>=0: both (1+T^2)(3F+4)/2 and T^2/(F+1)^2 are.
Therefore (F T C)' is even and at least F C>=49F/20 everywhere.
The derivative of F H0 is odd, with absolute value bounded by (R4).
It follows that

    f_T >= F[49/20-(9/10)(458/169)]
          =37 F/3380 >=111/33800.

This proves monotonicity without any assumption that T is nonzero.
Equations (R3) recover the entry coordinate because Q includes the
flat traversal of the last glass, namely 3tau. QED.

## 3. Why the required entering-ray range is available for P=2

Keep the native two-prism prior and vary only the first normalized
axis tilt u1 over |u1|<=1/100. Then |s1|<=31/10000 and |m1|<32/10000.
At the beam, |sin beta|<423/1000, |tan beta|<1/2, |tau1|<35/100.
The first exit's tangential component is bounded by

    |q1| < 423/1000+(9/5)(31/10000)=0.42858.

Its outgoing sine has modulus at most |q1|+|s1|<432/1000; hence
|T|<49/100 and |tau2|<36/100. The first geometric factor satisfies

    |ell1| <= [1+(32/10000)(49/100)]
                   /[1-(32/10000)(35/100)] <1003/1000.

The first flat-exit coordinate has modulus at most
5+6(1/2)+3(35/100)=181/20. Consequently

    |P_entry| < (1003/1000)(181/20)+15(49/100),
    |Q| < (1003/1000)(181/20)+15(49/100)+3(36/100)<18.

Thus |X0|/d<=|T|+|Q|/d<49/100+18/50=85/100<9/10.
Both hypotheses of Theorem R1 hold throughout this interval, for
each axis and for every native two-prism hardware specification on
the branch. This interval is enough to obtain all Taylor coefficients
at u1=0 used by F; reconstruction at every upstream torus point is
unnecessary.

The elementary trigonometric envelopes above follow from the alternating
Taylor bounds for sin and cos and pi<22/7; no optical sample is used.

## 4. Explicit propagation of hardware and response errors

For two candidate slices, suppose the last hardware obeys common native
bounds and |A|>=Amin>0 with matched sign. Let eA,en,ed,e0,e2 bound the
pairwise errors in A,n,d,X0,c2. Declare |c2|<=C2 and |X0|<=Xmax. Then

    eR=e2/(Amin^2 dmin)
          +C2[2eA/(Amin^3 dmin)+ed/(Amin^2 dmin^2)],
    ev=e0/dmin+Xmax ed/dmin^2,
    eT=[eR+7 en+(945/676)ev]/mu.                       (R5)

To justify the index constant, throughout the box F<1, C<5,
|C_F|<=15/8, H0<3/2, |(H0)_F|<1/4, and
|F_n|=n/(F+1)<=18/13. Thus

    |f_n| <=(18/13){(1/2)(5+15/8)+(9/10)(3/2+1/4)}<7.

Also |f_v|=F H0<=945/676. Subtract the two scalar equations, vary n,v
at fixed T within their rectangles, and use (R2) for the change in T.
The quotient differences give eR,ev. This proves (R5).

For the position in (R3), put

    etau=(nmax^2/nmin^3)eT
          +[nmax Tmax(1+Tmax^2)/nmin^3]en,
    eP=e0+dmax eT+Tmax ed+3etau,                        (R6)

where Tmax=1/2. Direction error in radians is at most eT. These formulas
give the direction and position errors required by F, uniformly on
|u1|<=1/100. For example one can take

    Xmax=(9/10)dmax,
    C2=Amax^2[dmax*(1/2)*5+Xmax*(3/2)]

in (R5); tighter declared bounds are allowed.

For actual finite values, use F's interpolation lemma to obtain c2.
C supplies a uniform analytic radius and response bound; interpolation
noise and the explicit remainder both enter e2. Monotone inversion
with bounded inputs retains the entire compatible T interval. If the
data interval misses f([-1/2,1/2]), that hardware candidate is excluded;
it is not replaced by an unconstrained root.

## 5. Scope

This proves the missing ray readout once A2,n2,d are confined. It handles
unknown incidence, zero incidence and zero Q uniformly on the interval
needed by F. It does not identify the last hardware itself and does not
choose the physical order. Hence it closes an interface, not the full
finite-scan inverse problem.
