> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md)

# Convex air margins and tighter fifteen-degree row transport

September 27, 2026. This new v21 result strengthens the frozen v20 local
comparison without changing the native full18 prior or any older artifact.
Only free symbolic identities, exact whole-domain scalar arithmetic,
unrelated generic controls and original-source symbolic compilation run.
No optical state, rotor, observation or numerical source is evaluated.

On the original three-prism branch, with all effective face sines arising
from native wedges of magnitude at most fifteen degrees, the following
quarter-margin bounds hold:

    all R_i^2 >= 1/4  =>  |F_sj|/d < (93,50,24)_j.       (1)

Moreover, one original half-margin anchor R_i^2>=1/2 and endpoint
effective-sine differences delta_j=|s'_j-s_j| satisfying

    (15/4)*delta1+(25/12)*delta2+(19/10)*delta3 <= 5/32   (2)

imply that the entire straight segment has quarter margins. Consequently

    |F(s')-F(s)| <= d*(93*delta1+50*delta2+24*delta3).    (3)

All other coordinates, including glass, common gap, distance, source and
beam, are fixed along this comparison but remain unknown in their original
native intervals. The segment is a comparison in effective sine coordinates;
it is not an assertion that a physical rotor traverses that straight line.
Compared with v20's (2011,890,196), the caps improve by factors greater than
21,17,8. Condition (2) also strictly contains the v20 sufficient tube
(8,4,2) dot delta <= 3/20. Neither statement is an inverse stability modulus,
a tolerance to an initialization error, or universal fifteen-degree recovery.

## 1. Convex propagation before separate absolute-value bounds

Use the frozen single-axis identities

    B=sqrt(n^2-a^2), c=sqrt(1-s^2), q=a*c+B*s, T=B*c-a*s,
    R=sqrt(1-q^2), b=q*c-R*s, v=q*s+R*c, Delta=T-R,
    M=B*R/(v*T), f_a=1/M, f_s=v*Delta/(c*R).

Native constants are |s|<13/50, c>24/25, 13/10<=n<29/16,
|a0|<7/16, |tan(beam)|<15/32, d in [50,200], gap in [2,15],
and each source position in [-5,5]. The rational glass bounds enclose the
actual binary64 prior. All eighteen unknowns are retained.

The convex identity already appears in v15. Write

    w=(R+v)/(1+c), q-b=s*w, b-a=s*Delta,
    b=(w*a+Delta*q)/(w+Delta).                          (4)

On a quarter-margin branch, |q|<=sqrt3/2<7/8. First obtain the preliminary
positive v>Rc-|qs|>101/400>1/4, without using (4). Also B>4/5 and
T>B*c-|as|>127/250 before any improved air bound, so all positive branches
remain well defined. Delta>0 follows from T^2-R^2=n^2-1>0.
Thus w>0. Starting with the strict native initial |a0|<sqrt3/2,
(4) puts every successive b strictly inside [-sqrt3/2,sqrt3/2]. Hence

    |a|,|b|<sqrt3/2, v>1/2,
    B,T>sqrt(47/50)>24/25,
    |a|/B, |q|/T <9/10.                               (5)

The last comparison uses (3/4)/(47/50)=75/94<81/100. This correlated
air-margin propagation, applied on quarter regions, is the main improvement
over v20. It does not infer a quarter margin from an arbitrary output.

Since Delta^2+2*R*Delta=n^2-1<585/256 and R>=1/2,
(9/8)^2+9/8=153/64>585/256 proves Delta<9/8. Therefore

    q_a=T/B <475/384<5/4,
    q_s=T/c <725/384<19/10,
    f_a=(c-a*s/B)*(c+q*s/R)
          <(475/384)*(291/200)=1843/1024<9/5,
    f_s=Delta*(1+q*s/(c*R)) <849/512<5/3,
    f_s/v^3=Delta/(c*R*v^2)<75/8.                      (6)

The first factor could also be bounded by 617/500 using (5); the displayed
slightly weaker bound suffices. The glass-position derivative satisfies

    J=3*n^2/B^3=(3/B)*(1+(a/B)^2)
                  <(25/8)*(181/100)=181/32<6.          (7)

This retains the dependence between the glass index and B. Combining an
unrelated upper n with a lower B would not give this constant. We reuse the
independently proved global transmitted-branch M<11/8 from the frozen
UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT note.

## 2. Contacts and the original unflattened adjoint

The frozen contact identities are

    C=(B/T)*(s+q*R*v/T),
    D=s*{c*[1-n^2*(R/T)^3]+s*(n^2-1)*(q/T)^3}.

The v15 scalar polynomial bounds q^2*R/T<2/5 and |q|*R^2/T<11/32 give
|s+q*R*v/T|<2831/4000. Because B/T=c+q*s/T<617/500,

    |C| <1746727/2000000<7/8.

The identity T^2-n^2*R^2=(n^2-1)*q^2>=0 implies
0<1-n^2*(R/T)^3<1. Also (n^2-1)/T^2<1 and (5) give
(n^2-1)*|q|^3/T^3<27/40. Consequently

    |D|<(13/50)*(1+(13/50)*(27/40))
                         =30563/100000<31/100.         (8)

Let P0=source+6*tan(beam), Q_i=P_(i-1)+3*a_(i-1)/B_i, and
P_i=M_i*Q_i+ell_i*b_i/v_i with ell=(gap,gap,d). The first native incoming
B1>6/5 gives |Q1|<5+6*(15/32)+3*(7/16)/(6/5)=285/32.
Using |b/v|<sqrt3<7/4, 3|a|/(B*d)<27/500, and U=11/8 yields

    qbar1=57/320,
    qbar2=U*qbar1+21/40+27/500=52731/64000,
    qbar3=U*qbar2+21/40+27/500=876489/512000,
    |Q_i|/d<qbar_i.                                   (9)

The same native gap and d are retained. Their positive ratios are bounded
uniformly, never interpreted as independently selectable physical values.
Let E_i be the outgoing angular adjoint at fixed P_i and e_i an absolute
upper bound for |E_i|/d. With e3=0 and ellbar=(3/10,3/10,1), the exact
adjoint identities and (6)-(8) imply

    e_(i-1)=U^(3-i)*[33/200+(72/5)*(ellbar_i+(31/100)*qbar_i)]
                  +(9/5)*e_i,
    |F_si|/d < (75/8)*U^(3-i)*(ellbar_i+(7/8)*qbar_i)
                  +(849/512)*e_i.                    (10)

Here 33/200=U*6/50 and 72/5=(9/5)*8. Exact scalar evaluation gives

    e=(81709196541/800000000,4095720537/80000000,
       710620431/32000000,0),
    response=(3808220642163/40960000000,
              818937508419/16384000000,30694269/1310720)
            <(93,50,24).

These are full original derivatives, with no later prism flattened and
no source position or glass index assumed known.

## 3. Connecting tube by a first-loss argument

Until any quarter margin is first lost, (6) bounds the triangular q
sensitivities by the rows

    (19/10,0,0), (25/12,19/10,0), (15/4,25/12,19/10).

Each row is componentwise bounded by the final row. At a half anchor,
|q_i|<=sqrt(1/2)<17/24. Condition (2) would therefore give, even at a
first loss,

    |q_i|<17/24+5/32=83/96,
    3/4-(83/96)^2=23/9216>0,

a contradiction. The other required denominators have the positive
floors established above, so they cannot fail first. The effective face
sine box is convex and c stays positive. This justifies integration of
(1) along the whole segment and proves (3), including equality in (2).
It does not assert a connecting segment for arbitrary half-margin endpoints.

## 4. Implementation and retained obligations

The new module wraps the frozen v20 cost parser, signed order bounds,
duplicate-state equality, original row identities and one separate-axis
RMS support. New symmetric costs are intersected with all older applicable
bounds. Generic premise flags are caller obligations, never source proofs.
Missing costs remain unresolved, and exact zero wedges require no division.

The original-source compiler reuses v20's cancellation-preserving lag
factorization and authenticates the new theorem constants. It retains the
entire source DAG, all eighteen candidate coordinates, original clock,
original row indices and additional source constraints. Symbolic compilation
does not establish data qualification. The future numerical wrapper reuses
the native-angle, candidate-input and direct half-output qualification gates,
then recomputes all used flow costs with the new bounds. It is implemented
but unexecuted here. No observed rows, even zeros, are supplied to it.

The independent audit uses a different generic row chain and source shape,
reconstructs the scalar proof and checks the source wrapper statically.
The result is a stronger local forward comparison. Global confinement,
positive inverse separation, strict physical reconstruction, useful runtime
and the historical recovery ledger remain unchanged.
