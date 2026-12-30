> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/T_scale_invariant_inverse.md)

# T. A global scale-invariant last-prism inverse

2026-09-30. Computer-assisted mathematical theorem. Exact symbolic Snell
coefficients and integer interval arithmetic prove the inequalities over
the entire declared rectangle. No fitted observations, sampled hardware,
nominal calibration box, or statistical guarantee is used. This is not a
Lean formalization.

The new result replaces the generic algebraic separation estimate for the
last-prism subproblem on R5 with a globally convergent inverse and an
explicit ordinary error bound. Its input is a labelled, normalized
last-prism response with upstream tilts held fixed. Supplying that response
from an ordinary moving scan, and identifying physical order, are distinct
steps. U_three_prism_order.md addresses the latter on R5.

## 1. Coordinates that remove the two unknown scales

Work on one axis. Let A=sin(ax) be the signed wedge, d the last distance,
T the entering ray tangent, n the glass index, and Q the ray position on
the zero-tilt exit reference plane. Q includes propagation through the
last plate; it is not the position on its entry plane. Define

    F = sqrt(n^2+(n^2-1)T^2)-1,
    r = X(0)/d = T+Q/d,     tau = T/(F+1).

In particular, r is NOT Q/d. For s=Au set

    w=sqrt(1-s^2), m=s/w, k=T w+(F+1)s,
    rho=sqrt(1+T^2-k^2),
    t=(k w-rho s)/(rho w+k s),
    lambda=(1-m t)/(1-m tau),
    X(u)/d = t+(r-T)lambda = sum_j f_j(F,T,r)(Au)^j.       (T1)

These are the unsquared positive-branch optical equations. Both radicals
in this formal series have constant term 1. Consequently every f_j is a
rational function of F,T,r, and

    c_j=[u^j]X = d A^j f_j.                               (T2)

Taylor coefficients include the factorial. The exact symbolic reproducer
derives f_0,...,f_5 by truncated series arithmetic, without finite
differences. Useful checks are

    f0=r,
    f1=F[(F+1)+(F+2)T^2-Tr]/(F+1),
    f2=F[T C-r H0],
    H0=1+T^2+T^2/(F+1)^2,
    C=(1+T^2)(3F+4)/2+T^2/(F+1)^2.

At T=r=0, f1=F, f3=F(F^2+F+1)/2 and
f5=F[3n^4-5n^3+7n^2-5n+3]/8 with n=F+1. These checks agree with E2/E3.

For A>0 define the three observable invariants

    U=c0 sqrt(c3)/c1^(3/2) = r sqrt(f3)/f1^(3/2),
    V=c2/sqrt(c1 c3)      = f2/sqrt(f1 f3),
    W=c1 c5/c3^2          = f1 f5/f3^2,
    Y=(W,V,U), x=(F,T,r).                                  (T3)

Both unknown scales A and d cancel exactly. For A<0 reflect u first:
multiply every odd coefficient by sign(c1). This makes c1,c3 positive
and recovers |A|; retain the sign to restore A afterwards.

## 2. The whole-range contraction theorem

Use the convex rectangle

    B=[3/10,401/1000] x [-21/1000,21/1000]
                         x [-61/1000,61/1000].             (T4)

Let weights w=(1,3/20,3/10), so |z|_w=max_i |z_i|/w_i, and set

        [ 204336469/32307800   0     0   ]
    P = [          0         1/3   1/6  ].
        [          0          0    2/5  ]

**Theorem T1.** Throughout B,

    ||I-P DY(x)||_w < 9/10.                                (T5)

Also, throughout the same rectangle,

    .29 <= f1 <= .42,       .20 <= f3 <= .32,
    |f2| <= .07,            |f5| <= .42,
    2/3 <= f3/f1 <= 4/5,
    |U| <= 1/4, |V| <= 3/10, |W| <= 2,
    sum_i w_i |partial_i log f1| <= 4,
    sum_i w_i |partial_i log(f3/f1)| <= 2.                 (T6)

Proof certificate. The program constructs the derivatives algebraically,
factoring rational expressions before interval evaluation. Square-root
row factors are retained separately. It covers B by closed dyadic cells
and verifies every inequality with enclosing integer arithmetic at scale
2^70. Each binary subdivision has exactly its parent as its union.
The saved prefix-free leaf paths have Kraft sum 1; replay reconstructs
and checks every cell and full coverage. The completed run used 543
leaves (1085 tree nodes); the largest certified norm was less than .898.
The norm, bounds, and coverage comparisons are exact rational comparisons.
Printed decimals and elapsed time are not part of the proof. QED.

The interval primitives use floor/ceiling integer division and integer
square roots, with no libm or floating-point rounding assumption. Rational
constants in generated SymPy expressions are enclosed before execution;
Python evaluation of a literal 1/3 is not used. The trusted computational
base is Python integer arithmetic, the interval implementation, and the
symbolic derivation. This is a reproducible computer-assisted proof, not
a claim that a test suite or a finite collection of hardware points proves
a continuum theorem.

The constant preconditioner has an algebraic reference value F=7/20 in its
derivation. That is only a choice of matrix: no actual hardware is assumed
close to this value. Inequality T5 is verified on all of T4.

**Corollary T2 (global inverse and algorithm).** For any x,x' in B,

    |x-x'|_w <= 10 |P(Y(x)-Y(x'))|_w.                     (T7)

For exact compatible data y=Y(x_true), the iteration

    x_(k+1)=clip_B[x_k+P(y-Y(x_k))]                        (T8)

converges to x_true from EVERY x_0 in B, with contraction factor at most
.9. At most .9^k times the initial weighted error remains after k steps.

Proof. Integrate I-P DY along the straight segment in B. This proves T7
and that x -> x+P(y-Y(x)) is a .9 contraction. Coordinate clipping is
nonexpansive in the weighted maximum norm and preserves the fixed point
x_true. Banach's argument on the closed rectangle proves the assertion.
For any other y the clipped iteration still has a unique fixed point;
its distance from a compatible truth is at most 10|P Delta y|_w. A fixed
point for incompatible noisy y need not have zero optical residual or
correspond to a physically feasible hardware specification. QED.

Per-step evaluation error at most delta in the weighted norm adds at most
10 delta to the limiting error. T8 is an exact-real algorithm with a
quantified route to bounded numerical arithmetic, not a benchmarked
floating-point implementation.

Once x is known, restore the physical quantities by

    |A|=sqrt(c3 f1/(c1 f3)), d=c1/(|A| f1),
    n=sqrt(1+F(F+2)/(1+T^2)), beta=arctan T, Q=d(r-T).      (T9)

Use the reflected positive c1,c3 in this formula and restore sign(A).
Thus five coefficients c0,c1,c2,c3,c5 recover five unknown physical
quantities. No incidence, offset, wedge or distance is supplied.

## 3. Inclusion of the broad R5 family

In R5, n_i in [1.3,1.4], |sin beta|<=.02, |p|<=1, g in [2,15],
d in [50,200], and all signed wedge angles and phases span their stated
18-degree ranges. At the all-upstream-flat slice,

    |T| < .020005,
    Q=p+(6+2g)T+3(tau1+tau2+tau3),
    |Q| < 1+36(.020005)+9(.020005)/1.3 < 1.859.

It follows that |r|<.061 and .3<=F<.401. These are rationally checked
outer bounds. Thus T4 contains the entire last-prism input family for R5,
including nonzero signed wedges arbitrarily close to zero. Wedge size and
d do not enter T5 because T3 cancels them. The signed endpoint 18 degrees
is included since sin(18 degrees)<.31.

The theorem also applies to any other entering state satisfying T4.
It does not assert that all native incidences up to 25 degrees or glass
indices up to 1.8 lie in T4. Quantitative separation below compares two
physical responses whose (F,T,r) both belong to B.

## 4. An explicit native-unit error bound

Suppose the truth has |A|>=a0, 0<a0<=.31, and both systems satisfy T4,
50<=d<=200, |A|<=.31. The competitor initially needs no wedge floor.
Suppose their five coefficients have pairwise error at most E and

    E <= a0^3/1000.                                      (T10)

Then the competitor has the same nonzero wedge sign and |A'|>=.9a0.
Write a*=.9a0. The following bound holds for the seven physical coordinates
obtained by applying the inverse to both axes:

    max error in (ax_deg,n,d,beta_x_deg,beta_y_deg,Q_x,Q_y)
        <= 23000 E/a*^5.                                (T11)

The shared A,n,d recovered independently from the two exact axis responses
must agree. T11 is a pairwise identifiability estimate; it does not pretend
that arbitrary perturbed coefficients produce a consistent two-axis model.

Proof details. T6 gives c1>=14.5a0 and c3>=10a0^3 at the truth after
reflection. The relative errors are at most 1/10000. Since
c3/c1=A^2(f3/f1),

    A'^2/A^2 >= (9999/10001)(5/6) > .81.

The segment between the two coefficient vectors stays in c1>=14.5a*,
c3>=10a*^3. Its ratios c1/c3 lie between the endpoint ratios.
Small relative changes and T6 imply on this segment |W|<5,
|U|<1/2, |V|<1/2. Differentiating the three coefficient invariants gives

    |Delta W| <= E/(3a*^5),
    |Delta V| <= E/(16a*^3),
    |Delta U| <= E/(25a*^3).

For example, the W derivative sum is at most
5/(14.5a*)+10/(10a*^3)+.21/a*^5 < 1/(3a*^5).
The last term uses c1/c3^2 <= (.42/.20)/(10a*^5).
The weighted row sums of P then give

    zeta:=|Delta(F,T,r)|_w <= (45/2) E/a*^5.              (T12)

Integrate the log-gradient bounds of T6 along the parameter segment:

    |Delta log|A|| <= .1 E/a*^3+zeta,
    |Delta log d| <= .11 E/a*^3+5zeta.

Use |Delta exp(z)|<=max(exp endpoints)|Delta z|, and differentiate T9.
The following bounds, in units of E/a*^5, are sufficient:

| Quantity | Upper bound |
| --- | ---: |
| d | 22600 |
| A | 7 |
| n | 25 |
| beta in degrees | 203 |
| ax in degrees | 448 |
| Q | 3900 |

For n the entire rectangle gives n>1.299, |partial_F n|<1.1 and
|partial_T n|<.02. For the angular conversions pi>3 and |A|<=.31
suffice. Finally |r-T|<=.082 and |Delta T|+|Delta r|<=.45zeta prove
the Q row. The reproducer checks all numerical comparisons rationally.
This proves T11. QED.

The inverse is exactly injective for every nonzero wedge. Uniform noisy
accuracy requires a positive wedge floor, consistently with P's exact
weak-wedge obstructions; the a0 dependence is not removed by normalization.

## 5. Finite response values, with a proved analytic radius

**Lemma T3.** For T4, d<=200 and |A|<=.31, X has a holomorphic
continuation to a neighborhood of |u|<=2, with |X|<150 there.

Proof. On this disk |s|<=.62, |w|>.78 and |m|<.8. Put
sigma=T/sqrt(1+T^2) and B_g=(F+1)/sqrt(1+T^2), so
|sigma|<.021 and |B_g-1|<=.401. The outgoing sine b solves

    b=sigma+m(B_g-sqrt(1-b^2)).                           (T13)

On the complex disk |b|<=1/2, the principal square root has modulus
greater than .86 and differs from 1 by less than .135. T13 maps that disk
strictly inside itself since .021+.8(.401+.135)<.5; its derivative has
modulus less than .8(.5)/.86<.5. Uniform contraction gives a holomorphic
fixed point, agreeing at zero with the physical branch. Moreover
v=sqrt(1-b^2), t=b/v, |t|<.6 and |tau|<.017. The transmitted radical
does not vanish: R=w(v-mb), with |mb/v|<.5. Thus the continuation agrees
with T1 and retains its nonzero denominators. Hence |lambda|<1.51 and

    |X| <= 200(.6)+200(.082)(1.51) <150.

All inequalities have strict slack, so a neighborhood of the closed disk
is included. QED.

The Bernstein ellipse of parameter 3 lies in this disk since its major
semiaxis is 5/3. Consequently each Chebyshev coefficient of X is bounded
by 300*3^(-k). For the difference of TWO responses the bound is 600*3^(-k).
Interpolate the difference at N+1 Chebyshev--Lobatto nodes
u_l=cos(l*pi/N), l=0,...,N. If pairwise value discrepancy is <=epsilon,
the difference polynomial's Chebyshev coefficients are bounded by
2epsilon. Aliasing folds each tail mode into an index <=N. The elementary
Chebyshev coefficient bound |[u^j]T_k|<=k^j/j! therefore gives

    |Delta c_j| <= (2epsilon/j!) sum_(k=0)^N k^j
       +(600/j!) sum_(k>N) 3^(-k)(k^j+N^j).               (T14)

For j=0 take k^0=1, including k=0. The coefficient bound follows directly
from (1-u^2)T_k''-u T_k'+k^2 T_k=0, with |T_k(0)|<=1,
|T_k'(0)|<=k. The tail sums are exact rational numbers, obtained from
(x d/dx)^j[x^(N+1)/(1-x)] at x=1/3. Thus T14 is a finite deterministic
derivative readout; no numerical differentiation assumption is hidden.

**Concrete sufficient example.** For a0=.1, N=48 and pairwise value
discrepancy epsilon<=5*10^(-21), T14 gives E<1.981*10^(-13).
T11 then gives native error <.000772<.001, from 49 normalized response
values on each axis. Chebyshev nodes are exact mathematical inputs;
node/evaluation errors must be included in the value-discrepancy budget.

These are NOT 49 time samples of the moving scan. The 5*10^(-21) allowance
is NOT a hardware-noise guarantee before the torus/rotor bridge. It is a
conservative, ordinary finite-value bound for this optical subproblem,
replacing the iterated algebraic-height estimate on this declared family.
Increasing N and reducing epsilon gives any desired positive accuracy.

## 6. Reproduction and limits

    python experiments/p2_theory_2026_09_28/T_scale_invariant_inverse.py

Report: experiments/results/p3_broad_2026_09_29/scale_invariant_inverse.json.
It includes all five nonconstant rational coefficients, the exact domain,
preconditioner, complete cover certificate, replay result, and the finite
value budget. The reported proof runtime concerns certificate generation,
not recovery of an unknown full three-prism system.

T proves a broad unknown-incidence and unknown-offset last-prism inverse.
U proves broad three-prism physical-order separation. Neither result by
itself certifies full eighteen-parameter recovery from 200 raw timestamps.
