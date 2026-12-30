> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md)

# Flattening the optics: a connected domain and generic finite candidate sets

September 17, 2026. Symbolic mathematics and exact scalar/synthetic algebra only.
No optical trace, inverse decision, observation array or archive input was used.
All eighteen coordinates, their original priors and their physical order remain.

## 1. New structural result and its limits

For any fixed list of retained times, the strict physically admissible part of
the full prior is contractible. A concrete deformation flattens the **last**
prism first, then the second, then the first. It subsequently contracts the
remaining coordinates inside the flat-prism family. This is a property of the
parameter domain, not of an observation fiber. Compatible fibers can still be
disconnected, singular, or positive dimensional.

Consequently, if the exact sampled map has rank eighteen at one interior point
for that same time/model contract, one fixed eighteen-row Jacobian minor is
nonzero on a dense open subset of the entire strict interior domain. For fixed
rational times, the associated eighteen scalar observations have finite global
candidate sets outside a lower-dimensional exceptional set of their attainable
values. This reduces the **generic noiseless** candidate-generation question
to at most eighteen scalar equations. It does not prove uniqueness, give the
candidate count, resolve exceptional values, or supply useful computation.

The rank premise must not be silently transferred between literal binary64
timestamps and the ideal k/20 grid. The saved interval audit supplies existing
rank evidence under its own assumptions and literal-time contract; no new
optical rank evaluation or ideal-grid transfer was performed here.

## 2. The one-prism interval lemma

Fix an incoming forward air ray with horizontal component x, |x|<1, and index
n in the original glass interval. Put B=sqrt(n^2-x^2)>4/5. For a projected
exit-face slope m in [-1/3,1/3], the tangential transmitted quantity is

    h(m) = (x + m B) / sqrt(1+m^2),
    h'(m) = (B-mx) / (1+m^2)^(3/2) > 0.                 (1)

Indeed B-mx > 4/5-1/3 = 7/15. At m=0, h=x belongs to (-1,1).
Thus the strictly transmitted slopes {m: |h(m)|<1} form an interval containing
zero. If a slope m is transmitted, every slope between m and zero is also
transmitted. The positive transmitted branch remains forward throughout:
starting at m=0 it is forward, and a zero vertical component would contradict
the positive incoming vertical component and the Snell/branch identities.
The prior-wide forward and intersection margins give the quantitative version;
see [GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md) and
[ATTACK_PRIOR_MARGINS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md).

At a fixed rotor phase psi, let a=tan(alpha), c=cos(psi), s=sin(psi). The two
projected slopes are

    m_x(a)=a c/sqrt(1+a^2 s^2),
    m_y(a)=a s/sqrt(1+a^2 c^2).                         (2)

Their derivatives with respect to a are respectively c/(1+a^2 s^2)^(3/2)
and s/(1+a^2 c^2)^(3/2). As alpha is scaled continuously to zero inside its
original [-18,18] degree interval, each slope moves monotonically along its
own segment to zero, including zero primary rotor components and negative
wedges. The same scaling works simultaneously for both axes and every time.
This argument does not assume known phases, nonzero speeds, or distinct speeds.

## 3. Explicit contraction of the physical domain

Let P_T be the full-prior parameter set strictly admissible at the fixed
retained times T. Positions do not enter the transmitted-direction guards, and
the existing prior-wide intersection margins permit the model's signed
propagation. No additional positive-travel-length rule is introduced.

Start with any theta in P_T.

1. Scale alpha_3 to zero, fixing the other seventeen coordinates. Every
   incoming ray at prism three stays fixed. Equations (1)-(2) preserve strict
   transmission for each axis/time.
2. With prism three flat, scale alpha_2 to zero. The incoming rays at prism two
   are fixed. The flat third prism preserves its incoming air direction and
   is strictly transmitted for every forward incoming ray.
3. With the last two prisms flat, scale alpha_1 to zero by the same argument.

At a flat prism, refraction into glass and back through parallel planes returns
the exact incoming air direction. Glass propagation still changes position;
flatness is not being equated with an absent prism. Position changes cause no
new domain violation in the declared signed-propagation model.

These three paths define one continuous homotopy on P_T: use three consecutive
equal subintervals of the homotopy parameter, always scaling the original
coordinate for that stage. It fixes every already-all-flat parameter vector.
It is therefore a strong deformation retraction onto

    Z = {theta in the original prior: alpha_1=alpha_2=alpha_3=0}.

Every point of Z is strictly admissible at every time. Z is the product of the
other fifteen original coordinate intervals, hence convex and contractible.
Contracting those fifteen coordinates to interior midpoints finishes the
contraction. The same construction works with the interior of every native
prior interval, so the strict interior domain U_T is connected and open.

The homotopy preserves whichever fixed time set defines the initial domain;
it even works pointwise for an arbitrary time set. It need not preserve the
observations, a nonzero-wedge restriction, known-speed restrictions, or a
uniform optical margin imposed beyond strict transmission. Those are different
domains. In particular, the moderate-observation compatible set is not claimed
contractible.

## 4. One full-rank witness propagates a generic statement, not uniqueness

Let F_T:U_T -> R^m be the exact sampled position map. It is real analytic:
the trigonometric input functions are analytic, selected square roots have
strictly positive radicands, and denominators stay nonzero. Suppose

    rank D F_T(theta_*) = 18                              (3)

at one interior theta_* under precisely this time/model contract. Choose eighteen
scalar output rows J with a nonzero Jacobian determinant there, and write
G=F_J. The determinant d(theta)=det D G(theta) is analytic on connected U_T
and not identically zero. Its zero set has empty interior and measure zero.
Thus the same fixed row selection is locally invertible on a dense open set
of the entire physical interior; it need not be reselected at every point.
The analytic zero-set fact is classical; see
[Mityagin, The Zero Set of a Real Analytic Function](https://arxiv.org/abs/1512.07276).

Now let U_J impose physical validity only at times used by J. This may be
larger than U_T. The flattening proof also makes U_J connected, theta_* is in
U_J, and the same determinant remains nontrivial there. The candidate system
can therefore use only those selected observations and their required physical
guards. Every full-record solution survives it. All other observations and
physical guards are filters after candidate generation.

For fixed rational times, choose a common rational base step small enough for
the one-to-one speed tangent chart on the prior. The existing positive-root
algebraic graph then makes U_J and G semialgebraic in the transformed physical
coordinates. Literal finite binary64 times are rational, although their common
step can be extremely small and the rotor degrees correspondingly enormous.
This is a qualitative argument, not reuse of the compiled k/20 graph at other
times. Native/transformed Jacobians differ by invertible diagonal factors.

Let C_J={theta in U_J: det D G(theta)=0}. It is semialgebraic and has dimension
at most seventeen. Let B_J be the physically strict prior-boundary parameters
for the same selected times. It too has dimension at most seventeen. Define

    E_J = G(C_J) union G(B_J).                           (4)

Semialgebraic images do not increase dimension, so dim E_J<=17. For any
attainable selected record z outside E_J, all compatible candidates are
interior and have invertible D G. Each is isolated by the inverse function
theorem. The candidate fiber is semialgebraic, and a discrete semialgebraic
set is finite. Hence

    z not in E_J  =>  finitely many full-prior selected-record candidates. (5)

Using the closure of E_J, still of dimension at most seventeen, gives an open
set of good values in R^18. This does not yet provide proper continuation
across that open set: limiting critical optical-boundary values would also
have to be excluded for such a claim. No covering-map theorem is claimed here.
Finite semialgebraic stratification/triviality is classical; see
[Basu and Vorobjov, On the number of homotopy types of fibres of a definable map](https://www.math.purdue.edu/~sbasu/definable.pdf).

The image of G has dimension eighteen because of (3). Therefore (5) is a
nonvacuous generic statement relative to attainable selected records. It does
not declare any particular retained record generic, does not bound the number
of candidates, and does not imply that a locally regular truth cannot share
its record with an exceptional or distant explanation.

## 5. Evidence contract and remaining T5 obligation

The existing [local-identifiability audit](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/CLOSURE_WORK.md)
reports full-column-rank interval certificates for the reduced model's stored
200-sample ten-second prefix, under its declared arithmetic assumptions. Its
source constructs the sample times through numpy and treats them as the exact
stored values. It is evidence for that literal-time contract. Reading the
audit's theorem and source does not certify a separately rounded/idealized
timestamp vector. This note uses (3) as an explicit premise for any other
sampling contract; it neither reads archived parameter rows nor reruns rank
tests. An interior rank witness follows from a strict full-rank certificate
even if its center is on a prior boundary, by continuity and a small move into
the prior interior.

Nonzero deterministic allowance changes equality fibers into inequality sets,
usually of positive dimension, and is outside the finite-candidate claim (5).
Even in the noiseless case, finite fibers can be numerous and globally hard to
enumerate. The simple scalar map x -> x^2 already has two regular preimages
away from zero on a connected domain. Conversely, a regular preimage can share
a value with a singular continuum: the polynomial map

    H(x,y)=(x(x-1), x y),                                (6)

for which every (0,y) maps to (0,0), while (1,0) has Jacobian determinant one.
Thus a locally injective archived center alone cannot exclude a remote singular
compatible component. The exact controls verify (6) symbolically.

The optical contraction is a new domain theorem. Analytic genericity and
semialgebraic fiber finiteness are its classical consequences under (3).
This resolves a structural premise for a generic candidate strategy; it does
not close T5 or its all-case singular/equality requirement. The difficult step
remains complete global candidate/extremum computation with useful cost.

The first control execution reported one false failure because it compared
expanded and factored SymPy expressions by structural equality. The difference
is identically zero; the corrected control expands that difference. The initial
report, source and note remain preserved in the topology results directory;
`controls_corrected.json` is the final report. No optical experiment failed or
was rerun.
