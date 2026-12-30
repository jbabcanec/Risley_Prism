> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md)

# A uniform three-prism source-gain floor through seven degrees

The exact seven-degree branch bounds imply a much stronger source-gain
floor when the exit root and outgoing vertical component stay correlated:

    G=F_p > 1391569403904/3569540986655 > 3/8.

The existing upper bound is G<(11/8)^3=1331/512. These inequalities hold
for both axes, all real times, arbitrary rotor settings, all native glass
and beam values, and all three wedges in the established seven-degree
domain. They also hold on its proved rational transformed outer box.
Source and geometry values do not enter this directional gain argument.
No optical state, record, derivative interval or numerical forward model
is evaluated. This is a mathematical gain theorem, not an inverse theorem
for unknown wedges or a claim of positive signed propagation lengths.

## Retain the ratio before bounding

Use the original single-prism quantities from the frozen branch note:

    B=sqrt(n^2-a^2), c=sqrt(1-s^2),
    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    v=q*s+R*c, M=B*R/(v*T).

All B,T,R,v are strictly positive on the seven-degree domain. The identity

    M=1/[(c-a*s/B)*(c+q*s/R)]                         (1)

is exact. Bounding R and v separately discards the cancellation in its
second factor. In (1), both factors are positive, c<=1 and |s|<1/8, so

    M > 1/[(1+A/(8 B_lower))*(1+Q/(8 R_lower))]       (2)

whenever |a|<A, B>B_lower, |q|<Q and R>R_lower; a nonstrict incoming bound
does not affect strictness because the other stage inequalities are strict.

The previously proved sequential caps are

    incoming |a|:  7/16, 7/12, 3/4;
    exit |q|:      2/3, 13/16, 125/128;
    exit R lower:  11/15, 9/16, 1/5.

The bound n>=13/10 and these incoming caps give glass-root lower bounds
6/5, 8/7 and 21/20 respectively, by squaring exact rational inequalities.
Consequently the successive positive factor upper bounds in (1) are

    stage1: 803/768 and49/44,
    stage2: 817/768 and85/72,
    stage3: 61/56 and1649/1024.

Their reciprocal products are

    M1>3072/3577,
    M2>55296/69445,
    M3>57344/100589.

Multiplying gives the stated exact G floor. No sign alignment between
incoming ray, face tilt or outgoing ray is assumed. The bounds use absolute
caps, and the original branch proof supplies factor positivity before
reciprocation. Zero wedges are included; the exact multiplier there is one.

## A useful denominator for backward response levers

The same identities provide the additional all-branch estimate

    M^2*v^3=B^2*R^2*v/T^2 <= 1.                     (3)

Indeed T^2=R^2+n^2-1 >= n^2 R^2 because n>1 and R^2<=1.
Also B^2<=n^2 and 0<v<=1. More explicitly the difference after multiplying
by the positive T^2 is

    T^2-B^2*R^2*v
      = (n^2-1)*(1-R^2)+n^2*R^2*(1-v)+a^2*R^2*v,

a sum of nonnegative terms. In a backward recurrence with this denominator,
it is safe to replace division by M^2*v^3 with a lower bound of one times
the numerator ONLY after that numerator has been proved nonnegative.
The accompanying response-ratio work uses this fact to bound the actual
three-prism lever terms. Equation (3) alone does not prove those terms'
signs or a wedge Jacobian margin.

## Deterministic consequences and their scope

With wedges, rotors and other hardware fixed, let Y be a record with
per-axis RMS position error at most eta, or per-coordinate error at most
eta. The source-normalized mean estimate from SOURCE_NORMALIZED_RESPONSE
obeys, after clipping at the native source endpoints,

    |p_hat-p_true| <= min(10, eta/G_min)
                  <= min(10, (8/3)*eta),

where the precise universally valid nonstrict bound is
min(10,(3569540986655/1391569403904)*eta). The exact multiplier is below
8/3. The displayed nonstrict bound also includes zero error and width
saturation. For two native source candidates that are each eta-compatible
with the SAME observed record at the same fixed wedges and other hardware,
the factor doubles before applying the native width cap. This is a fixed-wedge statement;
wedge, glass, rotor, beam or geometry uncertainty requires its own error
propagation. The native source width cap alone is not a reconstruction claim.

For the v9 atan source readout, the stronger position bound below gives

    W_z=G/(1+argument^2) > (3/8)/(1+(21/5)^2)
                        =75/3728 > 1/50.

This is a derivative in z=p/d, not physical p. The gain3/8 is not
substituted directly for W_z: the atan denominator remains and is bounded.

The existing exact source/angular reciprocity gives the derivative of the
three-prism outgoing sine with respect to incoming sine as 1/G. Thus on
the same connected incoming domain at fixed optics it is bounded by

    512/1331 < d a_out/d a_in < 8/3.

This is ray-input stability with optics fixed, not a smallest singular
value for the eighteen physical parameters. It is credited to the existing
symplectic identity; only the quantitative seven-degree gain floor is new.

## A sharper outgoing direction and position bound

The same seven-degree domain has R>1/5 and n<29/16. Since
T^2=R^2+n^2-1, the exact positive difference

    (R+4/3)^2-T^2
      >(8/3)*(1/5)+16/9-585/256 = 299/11520

proves Delta=T-R<4/3. The third incoming sine has absolute value<71/96,
and b3=a3+s3*Delta. Hence |b3|<29/32. The old branch proof already
establishes v3>0; now v3^2=1-b3^2>183/1024>4/25 gives v3>2/5.
The final slope has absolute value<145/64. This improves the old1/20
vertical margin without changing its prior transmission proof.

To bound positions, apply the exact recurrence

    P_next=(P+3*a/B)*M+ell*b/v

to absolute positions divided by d. Use the native d>=50, gap<=15,
source absolute value<=5 and beam tangent absolute value<=15/32. The
initial normalized position has cap P0=5/32. The consecutive glass terms
have caps7/320,49/1600,3/70 using the incoming/glass bounds above. First
and second slopes are bounded by7/9 and8/7 using the original sequential
direction margins; the final slope is bounded by145/64. Therefore

    P1 <= (P0+7/320)*(11/8)+7/30 =3673/7680,
    P2 <= (P1+49/1600)*(11/8)+12/35 =2241937/2150400,
    P3 <= (P2+3/70)*(11/8)+145/64 =64651067/17203200.

These are signed-position absolute envelopes; no positive propagation-leg
assumption is introduced. For Bflat from the source-normalized note,
the same priors give |Bflat|/d<=129/320<333/800, so

    |(F-Bflat)/d| < P3+333/800
                  =71811899/17203200 <21/5.

Combining this with G>3/8 proves the displayed normalized atan slope floor.
The physical source error factor for that raw-mean atan inverse can thus
use50 (distance cancels as before), with fixed wedges and other hardware.
The directly normalized source estimator still has the stronger8/3 factor.

The generic/source checks for this note inspect rational envelope arithmetic
and free identities. No actual covariance or source-normalized regional
criterion has been evaluated or proved. The five-degree conditional inverse
and the unresolved seven-degree and full18 inverse status remain unchanged.
