> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_TRIANGULAR_READOUT_2026_09_27.md)

# A triangular seven-degree readout with three scalar bisections

September 27, 2026. This new conditional algorithm theorem preserves the
previous frozen evidence. No optical state, record, numerical expression, forward call, derivative
box or inverse iteration is evaluated. The controls use analytic rotor
identities and free monotone scalar functions only.

At the exact supplied rotor design

    (N1,N2,N3)=(5/8,5/4,5/2) Hz, phases=(0,0,0),
    t_k=k/20,

four Y coordinates and one X coordinate determine the three signed wedges
and both source positions by two affine source steps and three monotone
scalar inversions. Bisection from the full wedge interval needs no initial
basin. This is a constructive inner method for this nominal design, not an
algorithm for its entire six-dimensional rotor neighborhood or for blind
full18 recovery.

All thirteen outer coordinates are supplied: these six rotor coordinates,
three glass indices, distance, gap and both beam angles. The seven hardware
coordinates retain their complete native ranges; they are not assigned
favorable values. The unknown wedges lie in[-7,7] degrees and the unknown
source coordinates remain in[-5,5]. Physical prism order is fixed.

## 1. Exact triangular rotor identities

Put A_j=sin(ax_j), a_star=sin(7 degrees), and let theta_k=pi*k/16.
The Y effective face sines are A_j*sin(2^(j-1)*theta_k). At the four
indices, the exact rotor rows are

    k=0: (0,0,0),
    k=8: (1,0,0),
    k=4: (r,1,0),          r=sqrt(2)/2,
    k=2: (h,r,1),          h=sin(pi/8)=sqrt(2-sqrt(2))/2.       (1)

Thus the row8 Y output is independent of A2,A3; row4 is independent of A3.
The X row at k=2 is

    (q,r,0),               q=cos(pi/8)=sqrt(2+sqrt(2))/2.       (2)

It gives the last source without dependence on A3. This choice substantially
reduces the final source-error propagation compared with an arbitrary X row.
Equations (1)-(2) are analytic identities, not evaluated optical expressions.

The canonical model traces its X and Y scalar axes separately and has
effective face sine sin(ax_j) times the corresponding rotor component on
this wedge domain. The source-affine recurrence is exact on each axis.
At row0 all Y effective face sines vanish, irrespective of the wedges;
every position multiplier is one and the incoming air direction is unchanged.
With a0=sin(beam_angle_y), t0=tan(beam_angle_y), the full flat offset is

    K_y=(6+2g+d)*t0+3*sum_i a0/sqrt(n_i^2-a0^2),
    Y_0=p_y+K_y.                                            (3)

The final d*t0 term is included. K_y is not the earlier atan offset Bflat,
which excluded that term. It depends only on supplied hardware.

## 2. Exact-data reconstruction and clipped approximate steps

Let I=[-a_star,a_star]. Denote clipping to a closed interval by clip.
For a continuous strictly increasing f on I define its clipped inverse

    T_f(y)=f^{-1}(clip(y,[f(-a_star),f(a_star)])).             (4)

It is defined even when y lies outside the endpoint image. With exact
compatible data the infinite-precision triangular construction is

1. p_y=clip(Y_0-K_y,[-5,5]).
2. A1=T_f1(Y_8), where f1(x)=F_Y(x,0,0;p_y) in effective sines.
3. A2=T_f2(Y_4), where f2(x)=F_Y(r*A1,x,0;p_y).
4. A3=T_f3(Y_2), where f3(x)=F_Y(h*A1,r*A2,x;p_y).
5. Obtain p_x from the exact X-row2 affine source relation
   X_2=B_X(A1,A2)+G_X(A1,A2)*p_x, clipping its solution to[-5,5].

Here F_Y denotes the canonical axis map with supplied hardware. The zeros
describe row independence in a mathematical formula; no such optical map
is instantiated or evaluated by this work. Step5 uses source-affine
coefficients and G_X>3/8. Finally ax_j=(180/pi)*asin(A_j).

Every pivot component in (1) is exactly one. The frozen seven-degree
response theorem gives the uniform scalar slope

    f'_j>m=3d/400>0.                                        (5)

The other effective sines and clipped source remain in their full native
domains at every approximate step. Thus all three clipped scalar inverses
are well-defined and unique on the complete interval, not merely near the
true solution. For exact compatible data each step reproduces the true
coordinate in order, proving exact uniqueness for these five measurements.

Finite bisection substitutes approximate previous coordinates. The next
target can then lie outside the next scalar image even with noiseless data.
Definition (4) is essential; no exact root is assumed at those intermediate
steps. Clipping preserves the error bounds below. For arbitrary inconsistent
data the construction still returns a native inner point, but does not prove
that the point fits the selected measurements or the full record.

## 3. Finite scalar oracle bound, including uncertain comparisons

If f has lower slope m, its clipped inverse satisfies for every x in I

    |T_f(y)-x|<=|y-f(x)|/m.                               (6)

This follows from endpoint projection and monotonicity. The ordinary exact
comparison bisection returns within b=a_star/2^J after J halvings.
Exact equality testing is not required for an interval-oracle version.
Start with the full interval, which contains T_f(y) even for an out-of-range
target. Request a midpoint enclosure [f_lower,f_upper] of width at most nu.
If y<f_lower keep the left half; if y>f_upper keep the right half.
Otherwise return the midpoint. Every certified comparison retains T_f(y),
and an ambiguous comparison gives |f(midpoint)-y|<=nu, hence error<=nu/m
by (6). After J retained halves return their midpoint. There are no endpoint
function queries. The returned error is at most max(b,nu/m), in particular
at most b+nu/m. Choosing nu<=m*b recovers the error bound b.

There are at most J function-enclosure requests per scalar solve. This is
an oracle-call bound, not an executed runtime or a bit-complexity bound.
It assumes supplied hardware and data can be enclosed to the required
precision and that the original unclipped scalar map is evaluated with
validated arithmetic. Known hardware uncertainty or evaluation error must
be propagated; it cannot be treated as exact supplied input. The existing
strict seven-degree branch theorem removes physical radical/denominator
singularities on the entire search interval, but an enclosure implementation
and its practical precision cost are not tested here.

## 4. Deterministic perturbation and truncation bounds

Let e_y bound the first clipped Y-source error; in exact hardware arithmetic,
e_y<=min(10,eta_0), where eta_0 is the row0 measurement allowance.
Let eta_8,eta_4,eta_2 be the other selected Y allowances and eta_x the X-row2
allowance. Let b_j bound the error of each returned scalar point relative
to its clipped inverse, including evaluation uncertainty. The old source
upper bound is Gplus=1331/512 and the new response upper bounds are
F_sj/d<(49,44,56). Therefore, with intrinsic width caps if useful,

    e1<=min(2a_star, b1+(eta_8+Gplus*e_y)/m),
    e2<=min(2a_star, b2+(eta_4+Gplus*e_y+d*49*r*e1)/m),
    e3<=min(2a_star, b3+(eta_2+Gplus*e_y
                               +d*49*h*e1+d*44*r*e2)/m).      (7)

These compare against any native inner point compatible with the declared
five coordinate allowances. They do not require a compatible point to be
unique under noise. Errors in the flat offset can be added to e_y; errors
in the subsequent scalar targets or values enter their respective allowances.

For the last affine source step, if its arithmetic/truncation adds b_x,

    e_x<=min(10, b_x+(8/3)[eta_x+d*(49*q*e1+44*r*e2)]).        (8)

There is no e3 contribution because the X rotor component for prism3 is
exactly zero at row2. Projection to the native source interval is nonexpansive.
Equations (7)-(8) are intentionally conservative and can saturate the native
width caps at small measurement errors. They are not a useful-noise claim.
If only a full-axis RMS allowance eta is supplied, an individual selected
coordinate may have error sqrt(N)*eta; it must not be assigned eta.

## 5. A finite noiseless accuracy bound

Assume exact compatible data and exact affine source arithmetic. Use the
same scalar tolerance b=a_star/2^J<1/(8*2^J). The exact radical comparisons
r<3/4 and h<2/5 give from (7)

    e1<=b,
    e2<=4901*b,
    e3<=(64701043/3)*b.                                  (9)

Since cos(ax)>99/100 and pi>3 on the native seven-degree interval,

    |Delta ax_j|<=(2000/33)*e_j in degrees.

The worst native distance in (8) yields

    e_x<=(1600/3)*(49+33*4901)*b,        e_y=0.             (10)

At J=38, exact rational comparison proves all three wedge errors below
0.001 degree and both physical source errors below0.001 in source units.
This needs at most114 scalar function-enclosure requests, plus the two
affine source computations. It is a uniform mathematical complexity bound
for this supplied nominal design, not an optical execution or empirical
performance result. Larger J gives arbitrarily small parameter error.

The approximate native points converge to the true inner point; the uniform
forward upper bounds also imply convergence of their complete records.
A finite iterate is not asserted to fit every record coordinate exactly.
A separately certified full-record residual may be combined with the
existing sign-design inverse modulus for an a posteriori guarantee.

A separate finite-arithmetic specialization is also explicit. Take J=40,
every scalar-query enclosure width nu<=epsilon=2^-60, and errors at most
epsilon in each affine source computation. Round each returned wedge-sine
point to a certified point of I with error at most epsilon, and allow at
most epsilon degree of final angle-conversion rounding, clipped to[-7,7].
For exact compatible target data,
m>=3/8 and Gplus/m<=1331/192. Thus all three scalar recurrences are bounded
by replacing b in (9) with

    w=1/(8*2^40)+(2035/192)*2^-60.

Here 2035/192 accounts for nu/m, returned-point rounding, and the propagated
Y-source error. The final wedge-angle bound is (2000/33)*c_j*w+epsilon,
with c_j from (9).
The X-source bound is epsilon+(1600/3)*(49+33*4901)*w and the Y-source
bound is epsilon. Exact rational comparison again gives wedge errors below
0.001degree and source errors below0.001, with at most120 scalar queries.
These are required certified arithmetic tolerances, not a claim that
ordinary floating point or a particular current implementation attains them.

## 6. What does and does not extend

The exact zeros and unit pivots in (1)-(2) are essential for this algorithm.
The six-dimensional neighboring rotor boxes in the sign-design theorem
retain injectivity/stability but generally lose this triangular structure.
No extension of the three-bisection algorithm to those boxes is claimed.
Likewise the exact mathematical grid is essential: binary floating time,
phase and trigonometric discrepancies need a deterministic model-error
allowance or a separate validated perturbed-readout argument.

The nominal rotor design and seven-degree monotonicity are prior inputs;
this note supplies the triangular constructive use of their special rows.
It does not enlarge the broad five-degree theorem, recover the thirteen
supplied coordinates, or settle general seven/fifteen-degree inversion.

Evidence: `experiments/seven_degree_triangular_readout_2026_09_27.py` and
its source-hashed report in `experiments/results/universal_attack_2026_09_27/`.
Only free analytic/symbolic and generic scalar controls are run.
