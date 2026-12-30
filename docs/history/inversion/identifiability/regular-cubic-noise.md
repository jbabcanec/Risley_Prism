> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_CUBIC_NOISE_2026_09_17.md)

# Glass and wedge compensation creates an all-time cubic noise obstruction

September 17, 2026. Symbolic mathematics and exact scalar controls only.
No optical trajectory, numerical inverse or archived observation was evaluated.
The original ordered full18 prior and native accuracy threshold are retained.

## Result

Consider any allowed three-prism specification with centered vertical source
(both beam angles and both source positions zero), first wedge magnitude at
most 0.9 degrees, and second/third wedge magnitudes at most 2 degrees. All other
parameters retain their original priors. For every such system, another allowed
system differs in first glass index by exactly 0.003 and satisfies

    sup over all real t of ||F(theta,t)-F(theta',t)||_infinity
        <= B_* < 8.322e-6.                                  (1)

Only its first index and first wedge change. Its speeds, phases, other glasses,
geometry and source are identical. Consequently, at the ideal observation
y=F(theta) and deterministic allowance eta=1e-5, no estimator can guarantee
native maximum error below 0.001: its worst error over these two compatible
systems is at least 0.0015.

This holds at arbitrary timestamps and for arbitrarily long records. Speeds
may be nonzero, pairwise distinct and well separated; no resonance is used.
All wedges can be bounded away from zero: choose the starting first wedge in
[0.5,0.9] degrees and both downstream wedges in [0.5,2] degrees. The altered
first wedge remains nonzero and above 0.49 degrees.

The centered vertical source specifies the family used to prove the
obstruction; it is not supplied to an estimator as calibrated information.
Both systems are possible explanations under the complete full18 problem.
This does not establish the same bound for every nonzero source/beam setting,
or classify an arbitrary observation as belonging to this family.

## 1. Exact first-prism cancellation

Use radians inside trigonometric functions. At one time on either axis write

    s = sin(alpha_1) w,   |w|<=1,
    c = sqrt(1-s^2),      chi = sqrt(1-n^2 s^2),
    u = s (n c-chi),      v = n s^2+c chi.

The two choices of w are the cosine and sine of the same allowed rotor phase.
These are the exact flat-entry/tilted-exit formulas for incoming horizontal
momentum zero. The glass slope and the tilted-exit position are both exactly
zero, because the source is centered and vertical. Entry two therefore has
position gap*u/v.

Vary n while holding k=(n-1)sin(alpha_1) fixed. For each fixed time, z=k w is
constant, and s=z/(n-1). Direct differentiation gives

    s' = -s/(n-1),
    c' = s^2/((n-1)c),
    chi' = n s^2/((n-1)chi).

Using chi^2-c^2=-(n^2-1)s^2, the cancellation is exact:

    du/dn = -s^3 (n+1)/(c+chi) * (1+n s^2/(c chi)).          (2)

Thus the surviving directional change is cubic in the wedge-normal amplitude.
Equation (2) is not a truncated paraxial approximation; it bounds the exact
nonlinear model throughout the path.

## 2. A prior-preserving finite index change

Let d=3/1000. If the starting n is at most 7/4, choose n'=n+d. Otherwise
choose n'=n-d. Both endpoints and the segment between them stay inside the
original index interval, including its actual binary64 endpoints. Define

    alpha_1(nu) = (180/pi) asin(
        (n-1)/(nu-1) * sin(pi*alpha_1(n)/180)).              (3)

This defines a native degree-valued wedge at every point of the index path.
The signed principal arcsine keeps the original wedge sign and branch.
Increasing the index decreases its amplitude. On a decreasing path n>7/4,
the largest amplitude factor is less than 250/249. Since pi/180<11/630,

    |s| <= (11/700)*(250/249) < 2/125.                     (4)

This lies well inside the wedge prior. Every path member satisfies the
all-time small-angle physical bounds of
[OUTSIDE_OBSERVABILITY_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OBSERVABILITY_2026_09_17.md):
all three wedges are below 2 degrees, the source angles are zero, and the
remaining parameters retain their original ranges. No samplewise physical
test is substituted for that uniform theorem.

For completeness, (4) bounds the wedge amplitude itself by setting |w|=1.
Since sin(1 degree)>1/60-(11/630)^3/6>2/125, each path wedge is below one
degree in magnitude. If the starting wedge is at least 0.5 degrees, an
increasing-index path has amplitude ratio at least 100/101. The elementary
inequalities asin(r sin a)>=r sin a and sin(a)>=a(1-a^2/6) give the native
degree lower bound (100/101)*(1/2)*(1-(11/700)^2/6)>0.49. A decreasing-index
path increases its magnitude. This proves the bounded-away-from-zero claim.

For |s|<=2/125 and n<=181/100, c and chi exceed 99/100. Consequently

    (n+1)/(c+chi) * (1+n s^2/(c chi)) < 3/2.

Integration of (2) along the index segment yields, simultaneously on both
axes and at every time,

    |Delta u_1| <= (3/2)*(2/125)^3*(3/1000) =: d_u.        (5)

The index change has not been replaced by an infinitesimal argument.

## 3. Propagation through the unchanged downstream system

Use the exact two-time/state secant inequalities in Section 3 of the cited
observability note, now comparing the two systems at the same time. The
downstream indices and normals are identical, so their normal-difference
terms vanish. Both compared states and their value caps lie in the same
proved all-time envelope.

The outgoing first momentum is in the regular scalar interval |u_1|<1/2;
the slope map u/sqrt(1-u^2) has Lipschitz constant at most 125/64 there.
The first tilted-exit positions are exactly zero. Therefore entry two obeys

    |Delta x_1| <= d_u,
    |Delta p_2| <= 15*(125/64)*d_u.

Initialize U=1, V=15*(125/64). For prisms two and three use respectively
(E,G)=(20,15) and (32,200), the existing full-prior small-angle exit-position
and following-distance caps. Propagate

    W = (50/49) [V+(3+E/24)U],
    V_new = (197/192)W+(G+E/24)*(9/5)U,
    U_new = (21/20)U.                                     (6)

These constants bound the exact incoming direction and position differences
after division by d_u. Repeated subtraction preserves the shared geometry,
source and physical order. The resulting final position coefficient is

    C = 47948497487161/106212556800 < 452.

Thus (1) holds with the exact rational number

    B_* = C*(3/1000)*(3/2)*(2/125)^3 < 8.322e-6 < 1e-5.   (7)

The bound is pointwise uniform in w and all downstream phases. It has no
observation-horizon or frequency-separation term.

## 4. Inference consequence and its limits

The pair's first indices differ by 0.003. For any proposed full18 output a,

    max(||a-theta||_infinity, ||a-theta'||_infinity)
        >= |n-n'|/2 = 0.0015.

At y=F(theta), both are compatible with allowance 1e-5 by (7), regardless of
whether the estimator is required to return a compatible physical system.
At the midpoint of their ideal outputs, allowance B_*/2 suffices as well.
Noiseless ambiguity is not claimed: (2) is generally nonzero.

The all-time statement means adding samples cannot defeat this particular
worst-case bounded-error obstruction. It does not concern statistical
averaging under a separately assumed noise distribution. Actual floating
optical observations need their own certified discrepancy allowance; (7)
alone does not certify them or permit arbitrary extra error already filling
the budget.

This extends the explicit finite-noise obstruction beyond the earlier
0.008-degree weak-phase family and the near-collision construction. It uses
a different source subfamily, so those scopes should not be conflated. No
population coverage, archive recovery or complete all-case decision is claimed.

## Controls

`experiments/regular_cubic_noise_controls.py` verifies the differentiated
identity modulo the two exact root equations, all rational envelope constants,
the downstream recurrence, the original-prior index direction rule and the
native inference floor. It imports no optical model and evaluates no physical
trajectory. Its report preserves exact constants and source hashes.
