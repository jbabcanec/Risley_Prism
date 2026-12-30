> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/UNIVERSAL_FULL18_THEORY.md)

# A universal decision relation for the full eighteen-coordinate inverse

September 16, 2026. Independent mathematical review. No optical evaluations,
optimizer calls, or archived-case experiments were performed. An explicit
instantaneous polynomial sign template, exact transformed-prior endpoints,
and their full-eighteen-coordinate symbolic binding have now been constructed.
The saved binding materializes one symbolic sample, k=1, without observation
data. The full inverse decision engine, universal partition, and selectors
described below have not been computed.

## 1. What can be universal

Fix the declared reduced per-axis optical model, ordered three-prism prior,
finite rational sample times, and eighteen positive rational native tolerances.
The observation vector y and deterministic allowance eta remain **free variables**.
There is one finite real-algebraic construction that classifies every such
observation, including singular and positive-dimensional inverse fibers.

Its possible outcomes are:

1. No compatible physically admissible system exists.
2. A compatible physically admissible estimate meets the specified accuracy
   for every compatible system; an exact estimate can be selected.
3. Compatible systems exist, but no estimate of the required kind meets that
   guarantee; an exact quantified obstruction can be returned.

This is universal resolution, not universal unique recovery. Degenerate data
can correctly belong to the third class. A positive-dimensional fiber can also
belong to the second class if its entire uncertainty is small enough.

## 2. Exact formulation and input contract

Use the invertible transformed physical coordinates x from
[ALGEBRAIC_INVERSE_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_INVERSE_THEORY.md): three speed half-angle
tangents, three wedge tangents, three phase half-angle tangents, three indices,
two distances, two beam tangents, and two source positions. Let u collect the
finite algebraic trace auxiliaries. Write H(x,u) for the exact graph equations,
the exact original prior, and all original strict physical branch guards. Let
o(x,u) be the polynomial output coordinates, using named auxiliaries as needed.

For m scalar observations define

\[
 C(y,\eta,x,u):=H(x,u)\ \wedge\ \eta\ge0\ \wedge\
      \bigwedge_{k=1}^m -\eta\le o_k(x,u)-y_k\le\eta,
\]

\[
 S(y,\eta,x):=\exists u\ C(y,\eta,x,u).
\]

The existing algebraic-equivalence argument makes projection onto x exactly
the compatible physical parameter set. Its proof, rather than a successful
floating-point parity test, is a hypothesis of this application.

The closed transmitted-root inequality and rational angular outer bounds used
by the LP relaxation are not substitutes for H. They define an outer problem
and can change both the classification and admissibility of the selected output.
Use the literal binary64-rational glass endpoints if that is the chosen prior;
use exact algebraic representations of the transformed angular endpoints.

These endpoint representations are now implemented in
[`exact_prior.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_prior.py) and saved in
[`transformed_prior.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/transformed_prior.json).
For Delta=1/20, each of the four positive tangent caps is specified by an
integer polynomial and a rational isolating interval. Exact Sturm counts
verify both the unique root in the interval and its index among positive
roots. The default profile preserves the original binary64 glass endpoints;
the exact-decimal 13/10,9/5 profile is a distinct explicit option. The physical
prior includes its endpoints; the open isolating intervals specify algebraic
numbers and do not replace the physical prior by open bounds. These are
coordinate bounds only: the strict optical guards must also be conjoined.

The physical guards refer to the specified finite sample times. They do not
assert admissibility at every real time between samples. The theorem also does
not identify the current model with the unavailable original cloud executable.

For exact times t_k=k/20 the existing polynomial rotor graph applies. A fixed
finite set of rational timestamps can instead use a common rational base step
and integer rotor powers. Choose that step small enough for a single inverse-
tangent branch over the speed prior. This may create enormous algebraic degrees.
Arbitrary unknown continuous timestamps are not free parameters of the present
polynomial theorem. A different fixed grid requires its corresponding graph.

The compiled mathematical partition applies to real y and eta. Finite exact
evaluation is promised for rational/algebraic input values with effective exact
representations, which include stored finite binary64 observations. An arbitrary
real-number oracle need not permit exact sign decisions at a boundary. At eta=0,
rounded observations may be inconsistent with the mathematical forward map.

## 3. Native accuracy remains polynomial

Let theta(x) denote the native coordinates. For an angular transformed coordinate
x_j, theta_j(x)=c_j atan(x_j), with

\[
 c_j=1/(\pi\Delta)\quad\hbox{for speed},\qquad
 c_j=360/\pi\quad\hbox{for phase in degrees},\qquad
 c_j=180/\pi\quad\hbox{for wedge or beam angle in degrees}.
\]

On the declared prior, both transformed inputs have magnitude below one and
their inverse-tangent difference has magnitude below pi/2. For a tolerance
tau_j not exceeding the full native coordinate width, put
kappa_j=tau_j/c_j and T_j=tan(kappa_j). Then

\[
 |\theta_j(x)-\theta_j(z)|\ \triangleleft\ \tau_j
 \quad\Longleftrightarrow\quad
 (x_j-z_j)^2\ \triangleleft\ T_j^2(1+x_jz_j)^2,          \tag{1}
\]

where triangleleft is either < or <=. Here kappa_j<pi/2, the denominator is
positive, and tangent is strictly increasing on the relevant interval. For
rational native tolerances and rational Delta, each T_j is real algebraic.
For the other seven coordinates use (x_j-z_j)^2 triangleleft tau_j^2.

When tau_j exceeds the full coordinate width, the comparison is automatically
true. For <= it is also automatically true at equality with that width. For <,
equality with the width must retain the comparison: opposite endpoints can
fail it. Thus no tangent is evaluated on an inappropriate branch.

Let G_tau^<(x,z) and G_tau^<=(x,z) denote the conjunctions of these eighteen
polynomial comparisons. This is the reason an exact native-unit accuracy
question is semialgebraic even though the map theta itself is not.

## 4. Universal finite classification and selectors

Choose one accuracy convention diamond in {<,<=}; the archive uses <. In the
strong output convention used here, the returned estimate must itself belong
to the compatible physical fiber. Define

\[
 E_\diamond(y,\eta,z):=S(y,\eta,z)\ \wedge\
       \forall x\,[S(y,\eta,x)\Longrightarrow G_\tau^\diamond(x,z)].
                                                               \tag{2}
\]

Let B={ (y,eta):eta>=0 }, and define three disjoint regions:

\[
 I=\{(y,\eta)\in B:\neg\exists x\ S(y,\eta,x)\},
\]
\[
 R_\diamond=\{(y,\eta)\in B:\exists z\ E_\diamond(y,\eta,z)\},
\]
\[
 U_\diamond=\{(y,\eta)\in B:\exists x\ S(y,\eta,x)\}
                  \setminus R_\diamond.
\]

**Theorem (compiled all-case resolution).** Under the exact graph and input
contract above:

1. I, R_diamond and U_diamond are effectively computable semialgebraic sets
   over real algebraic coefficients and partition B.
2. A finite cylindrical algebraic decomposition can refine this classification
   into cells on which the outcome is fixed.
3. There is an effectively constructible semialgebraic selector
   sigma:R_diamond -> R^18 satisfying E_diamond(y,eta,sigma(y,eta)). Its native
   output theta(sigma(y,eta)) meets every requested coordinate tolerance and
   is itself a compatible admissible system.
4. On the domain
   D={ (y,eta,z):(y,eta) in U_diamond and S(y,eta,z) }, there is an effectively
   constructible semialgebraic adversary selector a(y,eta,z) such that
   S(y,eta,a(y,eta,z)) holds and G_tau^diamond(a(y,eta,z),z) fails.

The theorem requires no Jacobian rank, distinct speeds, isolated roots, compact
fibers, uniform optical margin, or uniqueness assumption. All legal strata are
included, including zero wedges and exact speed collisions.

**Proof.** Substitute the existential auxiliary formulas defining S into (2).
Every atom is a polynomial sign condition with algebraic coefficients; (1)
handles native angular accuracy. Effective real quantifier elimination therefore
produces quantifier-free descriptions of E, I, R and U. The definitions establish
disjointness and exhaustiveness, with nonemptiness checked before accuracy.

For the success selector, perform a cylindrical decomposition of E with the
observation variables ordered before z. Over each base cell in R, select one
nonempty cell of E projecting onto it. Recursively choose its section value or
a point between its bounding sections. A midpoint works between finite bounds;
an offset from a bound works for a one-sided unbounded interval. These choices
are semialgebraic functions. There are finitely many cells, so this constructs
a finite piecewise semialgebraic selector. Boundary cells and strict intervals
are included. This construction does not require a lexicographic minimum, which
need not exist on an open fiber.

For the failure selector consider

\[
 A(y,\eta,z,x):=(y,\eta,z)\in D\ \wedge\ S(y,\eta,x)
                              \ \wedge\neg G_\tau^\diamond(x,z).
\]

Every fiber over D is nonempty by the definition of U. Apply the same cellwise
selection construction to A. For strict accuracy, the resulting counterexample
has some coordinate error >=tau_j; for non-strict accuracy, it has error >tau_j.
All steps are finite effective algebraic operations. No physical case list or
generic-root exception is used. QED.

The algorithmic basis is effective real quantifier elimination and cylindrical
decomposition; see Sections 2.1 and 2.2 of
[Basu's survey](https://www.math.purdue.edu/~sbasu/raag_survey2011_final-sep4-2014.pdf).
The classification, native comparison predicates, and success/adversary use here
are the direct application proved above, not claims that the source analyzed
this instrument.

### Other legitimate output conventions

If the estimate need only be physically admissible, replace S(y,eta,z) in (2)
by Phys(z):=exists u H(z,u). If an arbitrary vector in the native prior box is
allowed, replace it by that box predicate. The proof applies unchanged, but the
regions can differ. These conventions must not be interchanged in reporting an
impossibility result. In particular, U for compatible outputs alone does not
assert impossibility for unrestricted outputs.

## 5. Why diameters and midpoint rules do not settle this theorem

For a nonempty bounded native feasible set S, the unrestricted-output non-strict
radius equals half its maximum normalized coordinate width. This identity is
correct, but its coordinate midpoint need not satisfy the physical constraints
or fit the observations.

**A physical-center counterexample.** In one coordinate let
Theta=(-2,-1) union (1,2), F(x)=x^2, y=9/4 and eta=0. Then S={-3/2,3/2}.
With tau=2, its diameter is 3<2tau. An unrestricted center zero works, but every
physical z has |z|>1 and is more than 5/2 from one of the two explanations.
Neither a physical nor a compatible accurate estimate exists. This is a logical
counterexample to the general midpoint inference, not an assertion that this
specific one-dimensional fiber occurs in the Risley model.

**Strict accuracy is not a worst-case supremum <tau.** For S=(0,2), tau=1 and
z=1, every error is strictly less than one although the supremum equals one.
Replacing the quantified strict inequalities by a strict inequality on the
supremum would wrongly reject this estimate.

**Even all pair separations <2tau are insufficient for strict accuracy.** For
S=[0,2), tau=1, every pair has distance below two but no strict accurate center
exists. A center below one fails on values sufficiently close to two; a center
at or above one fails at zero. Every finite subset of S does have a strict
accurate center. Thus strict failure on an open-ended fiber need not have any
finite-pair, or even finite-subset, obstruction. The adversary relation in the
theorem handles this without demanding nonexistent endpoint witnesses.

**An infimum need not be achieved by a physical estimate.** Let
Theta=S=(0,1) union (1,2), with constant observations and tau=1. The infimum of
the physical worst-case radius is one, approached as z tends to one, but z=1
is forbidden and every allowed z has radius above one. Reporting only the
infimum would incorrectly claim a feasible non-strict estimator.

These examples explain why the quantifier order exists z / for all compatible x
and the output-membership predicate in (2) are necessary. A two-point ambiguity
witness is a powerful sufficient obstruction when available, not a universal
format for every strict or physically constrained failure.

## 6. Fixed-prism elimination gives a stronger per-record complexity theorem

The full auxiliary graph is not a necessary dimension bound for exact decision.
There is a model-specific alternative to computing the entire observation-space
atlas. The following result distinguishes these two compilation tasks.

Fix the three-prism chain, exact rational step Delta, consecutive times
t_k=k*Delta for k=0,...,n-1, all prior constants, and rational native tolerances.
For this subsection observations and eta are rational, as every finite stored
binary64 record is. More generally, they may lie in one fixed algebraic number
field of constant degree. Allowing independently represented algebraic data of
unbounded joint field degree needs additional complexity accounting.

### Eliminate a single instantaneous optical trace once

At one time, use the six instantaneous rotor components U_i,W_i as inputs,
together with glass, geometry, beam tangents and source positions. The two
output coordinates and eta are additional free inputs. The exact optical trace
is a polynomial formula in a fixed number of variables: the prism count and
optical-chain depth do not grow with the number of observations. Face
normalization can use 1+U_i^2+W_i^2; on the rotor substitution this equals
1+a_i^2. Retain all strict branch and nonzero-denominator conditions.

Eliminating only the internal optical auxiliaries produces a fixed quantifier-
free Boolean sign predicate Psi for physical compatibility with the two observed
coordinates. Denote its polynomial count and maximum degree by s0,d0. They
are finite constants depending on this fixed chain. An explicit reusable
one-axis threshold sign template is now available; the two-axis band predicate
is its finite composition described below. A Boolean predicate is essential:
repeated squaring into an unguarded polynomial would not preserve the branches.

### Constructed instantaneous sign template

[`axis_construction.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/axis_construction.json)
records the completed construction from the homogeneous optical equations in
[EXPLICIT_OPTICAL_RELATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXPLICIT_OPTICAL_RELATION.md). The saved template
contains 119,105 reachable arithmetic nodes, 16,850 sign nodes, and 11,197
root-free polynomial sign atoms. Its syntactic polynomial degree upper bound
is 17,408; this is not a measured expanded degree. The compressed artifact is
1,186,530 bytes. Construction took 13.328 seconds on this machine. These are
symbolic-construction measurements, not inverse-decision timings.

The template computes sign(output-threshold) and retains 19 strict/nonzero
physical guards. Its exposed comparison initially permits all three signs;
the bare exported conjunction therefore does **not** impose an observation
band. For each axis, substitute threshold=y-eta and require a nonnegative
comparison, then substitute threshold=y+eta and require a nonpositive
comparison. Conjoin the physical guards once per axis, eta>=0, and the exact
original prior. Swap the primary and secondary rotor components on the y
axis. This gives four uses of the same finite sign template, with no internal
ray or position variables and no discarded zero-wedge or collision strata.

The arithmetic leaves use exact rational coefficients, addition,
multiplication, and nonnegative integer powers. The branch-preserving sign
rules use no field division; norm-zero cancellations do not remove valid
branches. Exact scalar algebra controls and an independent serialized-artifact
audit are saved in
[`exact_radical_sign_check.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/algebraic_2026_09_16/exact_radical_sign_check.json)
and [`exact_optical_axis_audit.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/exact_optical_axis_audit.json).
They do not constitute proof-assistant verification of the entire compiler.
The earlier direct two-axis expansion stopped at its node cap; its preserved
`construction.json` is incomplete and must not be counted as a second completed
predicate. The reusable axis template is the completed construction.

### Substitute the exact rotor without adding sample variables

For one prism, with h=tan(pi*N*Delta), p=tan(phi/2), a=tan(ax), the complex
notation for two real rational functions is

\[
 U_k+iW_k=
 \frac{a(1+ip)^2(1+ih)^{2k}}
      {(1+p^2)(1+h^2)^k}.                                \tag{3}
\]

The numerator has total degree 2k+3 and the denominator degree 2k+2. Real and
imaginary parts have integer coefficients; the binomial coefficients have
bit length O(k). The denominator is strictly positive for every real h,p.

This substitution and the complete two-axis band/prior composition are now
implemented in [`exact_rotor_binding.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_rotor_binding.py).
The API accepts arbitrary distinct nonnegative integer sample indices at the
fixed exact step Delta=1/20. Degree grows with the largest supplied index;
the O(n) degree bound below assumes consecutive indices 0,...,n-1, or largest
index O(n). A sparse list of enormous indices has no bound in its length alone.
The implementation clears positive rotor-denominator powers at
each polynomial leaf, preserving its sign, and retains all eighteen shared
physical unknowns. It explicitly constrains the lower/upper threshold signs,
adds eta>=0, and embeds the exact coordinate-prior conjunction.

The saved [`full18_binding.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/full18_binding.json)
materializes **only k=1**, with y_x_1, y_y_1 and eta still symbolic. It reports
426,042 arithmetic nodes, 64,156 sign nodes, 42,541 polynomial atoms, and degree
upper bound 60,416. Its 43 sign-conjunction entries are additional to the 36
coordinate-bound comparisons represented by the embedded prior. Construction
took 12.125 seconds; the compressed artifact occupies 4,191,046 bytes. Both
the template and prior hashes are bound into the construction record. This
verifies a concrete symbolic full-18 composition, not recovery from one or
multiple measured samples. No observation record was supplied and no inverse
decision was performed.

### Exact simplification on the original prior

[EXACT_SIMPLIFICATION_LEMMAS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_LEMMAS.md) proves that only
the second and third exit-radicand guards need remain per axis on the original
prior. The selected roots imply forward propagation, the intersections and
final position denominator are positive, and the first exit radicand has the
uniform lower bound 413/24000. Both later exit tests remain strict. Therefore
sign(T/L-q) may use sign(T-qL) on the retained domain. The rotor identity
U_i²+W_i²=a_i² also permits replacing the homogeneous radial scale by 1+a_i²
before denominator clearing, without fixing any physical coordinate.

The retained prior/structural construction reduces the symbolic k=1 atom count from
42,541 to 38,507 and the named sign conjunction from 43 entries to nine, in
addition to the embedded prior. The degree upper bound remains 60,416.
Arithmetic nodes decrease from 426,042 to 416,712 and compressed size from
4,191,046 to 4,083,364 bytes. The exact rotor-norm shortcut was separately
bound against the same template; it increases arithmetic nodes to 473,588
without lowering the atom count or degree bound and is not the selected
materialization. A separate distributive attempt stopped at its node cap
without a complete predicate. Measured stages, exact controls and remaining
limits are in [EXACT_SIMPLIFICATION_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_PROGRESS.md).
Three local forward/denominator lemmas also passed Lean; the complete compiler
and prior-to-hypothesis map have not been machine-verified.

These reductions specialize the instantaneous relation to its required original
prior. They must not be applied to arbitrary unrelated instantaneous inputs.
The original strict branch convention, zero wedges, zero speeds, collisions,
and all eighteen unknowns remain in the composed physical formula.

Substitute (3) into each atom of Psi and multiply by sufficient **positive**
denominator powers. Polynomial zero, positive and negative tests are therefore
preserved exactly. A common multiplier such as the product over the three
prisms of [(1+p_i^2)(1+h_i^2)^k]^d0 suffices for a polynomial of total degree
at most d0. The resulting atom has degree O(d0*(k+1)), with constants depending
only on the fixed chain.

Conjoin these predicates for all n samples and add the original transformed
prior. This gives an exact quantifier-free compatible-fiber formula S_n(y,eta,x)
with:

- exactly eighteen physical variables x and no sample-specific quantified
  trace variables;
- O(n) polynomial atoms of degree O(n);
- coefficient bit lengths polynomial in n+B, where B bounds the bit length of
  the rational observations and allowance;
- dense polynomial encoding length polynomial in n+B, because a polynomial
  of degree O(n) in the fixed eighteen variables has only polynomially many
  possible monomials.

None of these steps assumes a nonzero wedge, generic speed, nonsingular inverse
Jacobian, or finite solution set. Physical prism order is unchanged. The
independent per-sample existential eliminations can be conjoined because their
auxiliaries have no cross-sample dependence once the shared eighteen parameters
and their exact rotor values are fixed.

**Corollary (fixed-model polynomial decision bound).** After the fixed one-sample
preprocessing, exact compatibility and complete physically compatible recovery-
to-tolerance decisions for a rational n-sample record have deterministic bit
complexity polynomial in n+B. The polynomial's exponent and multiplicative
constant depend on the fixed model, prior, grid step and tolerances and may be
astronomically large. A success estimate or a per-record symbolic adversary
description can be constructed within a fixed-dimensional algebraic procedure.

**Proof.** Feasibility of S_n uses eighteen variables. The accurate-compatible-
estimate formula is

\[
 \exists z\ \bigl[S_n(y,eta,z)\ \wedge\
        \forall x\,(S_n(y,eta,x)\Rightarrow G_\tau^\diamond(x,z))\bigr],
                                                               \tag{4}
\]

with only thirty-six variables. The observations and eta are numerical
coefficients in (4), not free elimination variables. The tolerance predicates
have fixed degree and coefficients in a fixed real algebraic number field.
Exact cylindrical decomposition in fixed dimension has complexity polynomial
in the number of input polynomials, their degree and coefficient bit length,
although the dimension-dependent exponent is very large. Substitution of the
preceding size bounds proves the claim. A decomposition keeping z as base
variables also constructs the good-center set or the failure relation, and
cellwise selection supplies the stated outputs. QED.

This is a theoretical improvement over treating the 903-variable lifted graph
as an unavoidable decision dimension. It does not establish that eliminating
the single-sample trace or evaluating the resulting predicate is practical.
It also does not say that the currently implemented root/LP methods have this
complexity.

### Boundaries of the complexity claim

The universal atlas of Section 4 leaves all 2n observations free, so its total
dimension grows with n. The fixed-dimensional polynomial bound applies to the
reusable one-sample predicate plus an exact **per-record** decision, not to a
small precomputed atlas over the entire observation space. It is one universal
algorithm with a proved decision rule; it does not require a case-specific
initializer or a list of degeneracy repairs.

If arbitrary rational timestamps are converted to a common base step, their
integer exponents can be exponentially large in their binary encoding. The
degree argument then depends on the largest exponent K, not merely on the
number of timestamps; polynomial complexity in the input timestamp bit length
does not follow. Likewise, varying the prism count, sample-grid constant, or
native tolerances can change the supposedly fixed dimensions or algebraic
constant degrees. The stated corollary does not suppress those costs.

## 7. Exact outputs and current status

For algebraic inputs, the transformed selector coordinates can be represented
as real algebraic numbers with isolating data. Native angles and speeds are then
the specified inverse-atan expressions. A rounded decimal replacement is not
automatically valid: a successful strict statement may have no uniform slack,
and an exactly compatible zero-noise estimate may be an isolated nonrational
point. If finite-format output is required, impose that output set explicitly
or verify the proposed rounded output against (2).

Both constructions may be enormous. Generic CAD has a dimension-dependent
exponent of double-exponential scale. Section 6 proves that this becomes a fixed
exponent for the reduced per-record problem, while also tracking degree and
coefficient growth; it supplies no usable implementation-level runtime bound.
Fixing the model permits one preprocessing problem. It does not show that this
preprocessing is affordable, its output is small, or the fixed exponent is mild.

The instantaneous optical sign template, exact prior coefficients, and saved
symbolic full-18 binding have been constructed as described in Section 6. The
subsequent decision-query layer is now implemented; see
[EXACT_DECISION_ENGINE.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_DECISION_ENGINE.md):

- [`exact_smt_graph.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_smt_graph.py) exports the strict
  compatibility relation as a small polynomial graph. It retains all eighteen
  physical unknowns and reintroduces thirty trace variables per two-axis sample:
  six rotor components, eighteen positive roots and six local positions. The
  isolated prior constants are shared. This representation trades auxiliary
  dimension for shorter expressions; it does not inherit the eliminated
  eighteen/36-variable dimension count without accounting for those auxiliaries.
- [`exact_native_accuracy.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_native_accuracy.py)
  constructs the exact native comparisons. Rational Taylor/Machin enclosures
  isolate the required tangent constants, and repeated-squaring circuits define
  them compactly. Degree-two auxiliary equations and logarithmic circuit length
  do not lower the constants' underlying algebraic degree.
- [`exact_recovery_queries.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_recovery_queries.py)
  builds feasibility and compatible-estimate/universal-truth accuracy queries.
  A positive compatible-center conjunct fixes the shared prior constants; all
  competing physical coordinates and trace auxiliaries are universally bound.
  The classifier checks feasibility before interpreting accuracy failure, so
  an empty fiber supplies no vacuous recovery guarantee.
- [`exact_real_backend.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_real_backend.py) provides
  bounded exact-real solver calls and exact algebraic model representations.
  SAT/UNSAT results are trusted backend outputs, not independently checked
  proof certificates. Resource-limited UNKNOWN results are not obstructions.

Validation so far consists of synthetic backend/algebra controls and parsing,
polynomial type checking and quantifier-scope checking of the complete symbolic
optical queries. **No optical query has been submitted to a solver check.** No
observed optical data were supplied, and no full18 inverse decision, archive
resolution or optical decision-runtime result has been obtained. Finite
Taylor/isolation and representation budgets can stop query construction;
backend limits can return UNKNOWN. The mathematical finite-decision theorem
does not guarantee completion within these implementation budgets.

The saved query-export example uses the exact rational tolerance 1/1,000,000
in each native coordinate solely to exercise the encoding. It does not replace
the archived acceptance convention. In particular, exact rational 1/1000 and
the exact binary64 rational stored by the literal `0.001` are different boundary
constants. A comparison with archived acceptance must select its intended
constant explicitly, rather than silently interchange them.

A separate exact last-prism reduction removes one constructed exit root per
axis; see [STRUCTURED_THRESHOLD_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/STRUCTURED_THRESHOLD_ELIMINATION.md).
Its eight-root threshold template compiled with 9,861 polynomial atoms and
degree upper bound 16,896, compared with 17,408 for the earlier axis template.
This modest improvement concerns the instantaneous threshold template, **not**
a reduced full18 bound or a solved inverse; arithmetic nodes and file size
increased somewhat.

No universal CAD, quantifier-free observation-space classification, or
observation-space success/adversary selector has been computed for the full
Risley inverse. Per-record extraction of transformed rational/algebraic
estimate coordinates is implemented, but has not been exercised on optics.
The compressed arithmetic circuit has not been expanded into a CAD polynomial
input. The implemented queries connect the representation to the exact logical
decision questions; they establish neither practical all-case runtime nor
resolution of the unprocessed archive.

## 8. What a degeneracy-handling theory can and cannot recover

### Exact nonobservability is an obstruction to every estimator

An explicit family lies inside the stated prior: set all three wedge angles
and both beam angles to zero, and set both source positions to zero. Take
interior glass indices and positive allowed distances. Every interface is
flat, the ray is normal to every interface, and its position at the workpiece
is (0,0) at every time. The transmitted-root, forward and intersection margins
are positive. The rotation speeds and phases have no effect on this trace.

In particular, two systems differing only in N1=-1 versus N1=1 produce
identical observations at every time. For any proposed speed estimate z,

\[
             \max\{|z-(-1)|,|z-1|\}\ge1.
\]

Thus no estimator can recover N1 to 0.001 for both systems from that optical
signal. This is an exact full-model counterexample to universal unique
eighteen-parameter recovery, independent of algorithm, precision, observation
duration, or computational budget. A complete resolver must retain the hidden
coordinates as an ambiguity. It cannot legitimately return invented values.

This example does **not** classify the 15,759 locally injective archived cases.
Those cases require their own global inverse argument under the common theory.

### Excluding exact zero does not supply uniform noise robustness

Fix the two distinct speeds above and replace the zero wedges in both systems
by the same small positive a. For each fixed finite observation record the
optical maps F(theta_minus(a)) and F(theta_plus(a)) are continuous in a near
zero: the flat normal-incidence configuration has strictly positive physical
margins. Hence

\[
 \|F(\theta_-(a))-F(\theta_+(a))\|_\infty\longrightarrow0,
 \qquad |N_{1,-}-N_{1,+}|=2.
\]

Given any eta>0, choose nonzero a small enough that the output separation is
at most 2 eta. Their midpoint observation is compatible with both systems at
that allowance, so some system suffers N1 error at least one. This is a
uniform-prior impossibility statement at positive noise; it is not an
impossibility proof for any particular noiseless archived observation.

The same family rules out constants C>0 and alpha>0 giving a uniform native
inverse bound `||theta-theta'|| <= C ||F(theta)-F(theta')||^alpha` over the
entire weak-wedge family. A change of optimization coordinates cannot alter
the identical or arbitrarily close observations in this argument.

### Singular but injective maps can still be inverted

A vanishing Jacobian is a different issue. For example F(t)=t^3 is globally
injective although its derivative vanishes at zero; its inverse is a cube root.
Rank-based local theorems do not cover every recoverable singularity.

For the optical problem let K be a compact semialgebraic set of transformed
physical coordinates on which the branch-preserving F is continuous and
injective. The semialgebraic Lojasiewicz inequality gives constants C>0 and
alpha in (0,1] such that

\[
 \|\theta(q)-\theta(q')\|
       \le C\|F(q)-F(q')\|^\alpha\quad(q,q'\in K).       \tag{5}
\]

**Proof.** On K x K take f=||F(q)-F(q')||^2 and g=||q-q'||^2.
Injectivity gives f=0 implies g=0. The inequality g^N<=c f yields the claim
with alpha=1/N; the inverse tangent chart is Lipschitz on the bounded prior.
The primary effective theorem and its precise description-degree assumptions
are in [Basu--Mohammad-Nezhad, Theorem 2.2](https://www.cambridge.org/core/journals/forum-of-mathematics-sigma/article/improved-effective-lojasiewicz-inequality-and-applications/022BF859F5714FDA8050F6DC1992E48B).

Without injectivity, for each fixed y in F(K) the same principle gives
`dist(q,F^{-1}(y) intersect K) <= C_y ||F(q)-y||^{alpha_y}`. This controls
distance to the entire exact solution set, not to a designated true member.

These results handle singular stability in a common mathematical framework.
They do not establish optical injectivity, useful constants, global containment
of an unknown system, or convergence of an optimizer. If quadratic lifting is
used to bound an effective exponent, its auxiliary dimensions must be counted;
eliminating them increases the polynomial degree. One cannot combine eighteen
physical variables with degree two without proving that representation.

## 9. Remaining universal implementation

The compatibility representation, exact native-accuracy constants, quantified
query construction and bounded exact-real backend interface are implemented.
The remaining target is to turn that logical implementation into useful,
auditable full18 decisions and outputs under the exact input contract. The
complete optical formulas have only been parsed and checked for types and
scope; synthetic solver controls do not establish performance on those formulas.
No optical feasibility or accuracy decision has yet been run.

Prioritize the threshold and affine structure, degree growth, and the tradeoff
between eliminating auxiliaries and retaining the thirty trace variables per
sample. The eight-root identity is an exact but modest reduction; compact
tangent-constant circuits likewise reduce representation size without erasing
algebraic complexity. Neither representation currently supplies an affordable
universal decision bound. The API permits further exact grid indices, but a
multi-observation decision or data recovery has not been demonstrated.

An eventual decision result must keep the compatible-output convention,
native tolerance constants, strict physical guards and nonempty-fiber check
explicit. Distinguish trusted solver decisions from independently verifiable
certificates, and preserve construction failures and UNKNOWN as unresolved
computations. Per-record transformed rational/algebraic model extraction is
implemented but untested on optical decisions. Universal observation-space
success/adversary selectors, useful obstruction certificates and the universal
partition remain open implementation work. Further
individual recovery trials and restarting the population campaign are outside
this direction. See [EXACT_DECISION_ENGINE.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_DECISION_ENGINE.md) for the
implemented boundary and current evidence.
