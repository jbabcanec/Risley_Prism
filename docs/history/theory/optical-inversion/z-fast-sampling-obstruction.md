> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Z_fast_sampling_obstruction.md)

# Z. A fast-rotor obstruction at the fixed input precision

2026-10-01. Analytic existence proof and exact rational budget checks.
No optical record, recovery trial or statistical argument is used. The
pair of glass vectors exists by a topological argument; its coordinates
are not computed. This is not a Lean formalization.

**Theorem Z1.** In the R5 hardware family, with all three wedge sines
equal to 1/10, there are two three-prism systems with the following
properties.

* Both have zero source angles, positions and initial phases, gap 5,
  and workpiece distance 100.
* They differ only in their three glass indices. Each index lies in
  [1.31,1.39], and the infinity distance between the two glass vectors
  is exactly .08.
* They share three rationally independent speeds within
  1/(100Q) of 2.5 Hz, where Q=3003436130752, and satisfy every strict
  finite speed guard dist(v.N,20Z)>delta for 0<|v|_1<=Q, with
  delta=1/(10000Q^3), exactly as in W.
* There is one record of 200 timed positions at 20 Hz, each coordinate
  rounded to eight decimal places, compatible with both systems at
  hard per-axis input allowance eta=10^(-8).

Every estimator therefore has native-coordinate infinity error at least
.04 on one of these two explanations. In particular, the .001 target
cannot hold uniformly over the currently declared family at the fixed
input precision, even with fast, active, rationally independent rotors
passing W's complete finite nonresonance test.

The theorem is about the specified sampling protocol. It does not claim
that the two continuous traces agree between samples, nor that all fast
systems are ambiguous. A useful replacement regime must exclude or
resolve this sampled ambiguity. W's longer-record theorem is unaffected.

## 1. Exact reduction of a periodic sampled record

For a glass vector n, let H_n(u) be the exact one-axis workpiece position
when the source angle and position vanish and all three sine tilts are
s_i=u/10. Use the same geometry and glass vector on both axes. The exact
Snell recursion, with positive physical branches, is

    w=sqrt(1-s^2), B=sqrt(n^2-a^2), q=a w+B s,
    R=sqrt(1-q^2), b=q w-R s.                            (Z1)

Under (a,s)->(-a,-s), w,B,R stay unchanged and q,b change sign. The
position-transfer formulas in BRIEF and RAY_STATE_INVERSE have even
position multiplier M and odd displacement terms H and tau under this
same simultaneous reflection. Starting from zero source direction and
position therefore gives

    H_n(-u)=-H_n(u), H_n(0)=0.                          (Z2)

R5 supplies strict real branch margins on the whole tilt cube, so H_n
is continuous in n throughout [1.3,1.4]^3.

At the common clock N_i=5/2 Hz and sampling times t_k=k/20, all phases
equal pi*k/4. The entire record is therefore determined by just

    h1=H_n(1), h2=H_n(1/sqrt(2)).                       (Z3)

For k=0,...,7 its two coordinates are

| k mod 8 | x | y |
| --- | --- | --- |
| 0 | h1 | 0 |
| 1 | h2 | h2 |
| 2 | 0 | h1 |
| 3 | -h2 | h2 |
| 4 | -h1 | 0 |
| 5 | -h2 | -h2 |
| 6 | 0 | -h1 |
| 7 | h2 | -h2 |

This identity is exact for any number of samples on this grid. No
Fourier truncation or small-angle approximation is involved.

## 2. An exactly indistinguishable glass pair

For v on the Euclidean unit sphere S^2, define

    n(v)=(27/20,27/20,27/20)+(1/25)*v/||v||_infinity,
    f(v)=(H_{n(v)}(1), H_{n(v)}(1/sqrt(2))).             (Z4)

The normalization is continuous because v is never zero. All glass
indices lie in [131/100,139/100], and

    ||n(v)-n(-v)||_infinity=2/25.                       (Z5)

The Borsuk-Ulam theorem for a continuous map S^2->R^2 gives v with
f(v)=f(-v). By the sample table, the two glass vectors have exactly the
same entire sampled record at the common clock. Thus zero-noise
nonidentifiability already holds at that clock, with glass separation
.08. This is an existence proof, not a numerically located pair.

For completeness, this instance of Borsuk-Ulam follows from the circle
winding number. If f(v) never equals f(-v), normalizing f(v)-f(-v)
gives a continuous odd map S^2->S^1. Its restriction to the equator is
an odd circle map and has odd degree: an angle lift obeys
alpha(t+pi)-alpha(t)=(2j+1)pi for one integer j, so its full winding
is 2j+1. But the restriction extends across a hemisphere disk, and
hence has degree zero. This is a contradiction.

## 3. Independent clocks that pass the complete finite guard

Set

    Q=3003436130752=64*3607^3,
    delta=1/(10000Q^3), b=1/(100Q),
    C=(5/2,5/2,5/2)+[-b,b]^3.                          (Z6)

For any integer vector 0<|v|_1<=Q, the central value
(5/2)*sum(v_i) belongs to (5/2)Z, and its perturbation in C has
magnitude at most Qb=.01. If this central value is not a multiple of
20, its distance from 20Z is at least 5/2; thus the whole cube passes
this particular guard. If it is a multiple of 20, the failing set is
the slab |v.(N-(5/2,5/2,5/2))|<=delta.

Writing h=|v|_infinity, slicing in a coordinate of magnitude h bounds
the slab's relative volume by delta/(b*h). There are 24h^2+2 integer
vectors of maximum norm h. Overcounting all vectors through h=Q gives

    rejected fraction
      <=(delta/b)*sum_(h=1)^Q (24h+2/h)
      <=26delta Q^2/b=13/50<1.                         (Z7)

This is a deterministic volume bound, not a probability. A nonempty
open subset of C therefore passes all guards strictly. Choose a
rational point q in its interior and a sufficiently small nonzero
rational e. The vector

    N=q+e*(sqrt(2),sqrt(3),sqrt(5))                      (Z8)

remains in that open set. Independence of
1,sqrt(2),sqrt(3),sqrt(5) over Q shows that N_1,N_2,N_3 are rationally
independent. In particular all are nonzero and pairwise distinct.
The same N is used for both glass vectors. Speeds are within their
native prior and remain close to 2.5 Hz.

If a descending-speed convention is required, the good subset is
invariant under permutation of the speed coordinates. It therefore
meets the chamber N_1>N_2>N_3. Select N in that chamber while retaining
each glass in its original physical position. No permutation symmetry
of the optical hardware is asserted or needed.

## 4. Fixed input allowance, including eight-decimal rounding

Lemma W1, proved from S's independent complex sine-tilt continuation,
gives throughout R5

    |partial H_axis/partial s_i|<25000.                 (Z9)

Here A_i=1/10, so for each of the two axes and each rotor

    |partial H_axis/partial gamma_i|<2500.              (Z10)

Integrate this bound along the straight phase segment from the common
clock to N. With T=199/20, every sample of either system differs from
its common-clock record by at most

    E=3*2500*2*pi*b*T
      <Ebar=3*2500*(44/7)*b*(199/20)
      <1.562*10^(-9).                                  (Z11)

The two common-clock records agree exactly by Section 2. That common
record itself is therefore compatible with both perturbed systems at
allowance Ebar. Alternatively their componentwise midpoint record has
the same Ebar compatibility bound, by the triangle inequality.

Round the common-clock record to the nearest multiple of 10^(-8) in
each coordinate, breaking any tie either way. The added rounding error
is at most 1/(2*10^8). Exact rational arithmetic gives

    Ebar+1/(2*10^8)<10^(-8).                            (Z12)

Thus finite input precision is fully included in the fixed allowance;
no exact-real-valued observations or changing eta are required.

For any estimated glass vector n_hat, the triangle inequality and Z5
give

    max(||n_hat-n(v)||_infinity,||n_hat-n(-v)||_infinity)
      >=(1/2)||n(v)-n(-v)||_infinity=1/25=.04.           (Z13)

All three wedge sines equal .1, so the active-wedge floor is met. The
native wedge angle is arcsin(.1) in degrees and is below 18 degrees.
All remaining fixed coordinates lie in R5. This proves Theorem Z1.

## 5. What follows and what remains open

**Corollary Z2.** Without a fixed quantitative speed-separation floor,
for every eta>0 and every finite sample count K on the 20 Hz grid,
the same R5 family with active, individually fast, rationally
independent rotors admits an ambiguous glass pair with minimax error
at least .04 at hard per-axis allowance eta.

Proof. Keep the pair furnished by Section 2. For T=(K-1)/20 choose

    0<b<=min(1/4, eta/[100000(T+1)]).

Choose rationally independent speeds within b of the common 2.5 Hz
clock. By Z10 their per-system drift is less than
7500*(44/7)*b*T<eta/2. Round the common periodic record to a rational
grid fine enough to add less than eta/2 error. Both explanations are
compatible, with unchanged glass separation. This corollary does not
retain W's fixed delta as eta tends to zero; Theorem Z1 separately
proves compatibility with that particular guard at eta=10^(-8). QED.

The obstruction uses a period-eight sampling configuration and a small
allowed perturbation away from it. The complete W guard excludes exact
resonance but permits perturbations too small for this 200-point record
to resolve. An individual speed floor, active wedges, distinct speeds,
rational independence and the existing guard do not remove the problem.

The proof does not establish that any stronger sampling or excitation
condition suffices for global recovery. It also does not supply explicit
coordinates of the ambiguous glasses. The existence theorem suffices to
disprove a uniform guarantee on the stated class. The analytic continuous
trace and full-torus uniqueness statements remain compatible with it.

Reproducer:

    python experiments/p2_theory_2026_09_28/Z_fast_sampling_obstruction.py

The script checks the exact symbolic phase table and rational budgets;
it does not compute an optical trajectory or search for a glass pair.
Report: experiments/results/p3_broad_2026_09_30/fast_sampling_obstruction.json.
