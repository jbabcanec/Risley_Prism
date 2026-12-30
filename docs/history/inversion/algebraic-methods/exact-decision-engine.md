> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_DECISION_ENGINE.md)

# Exact full-eighteen decision layer

September 16, 2026. The optical graph, exact native-accuracy predicates, query
builder, and bounded real-arithmetic backend are implemented. Both complete
symbolic query forms have passed parsing, type and quantifier-scope checks.
**No optical feasibility or accuracy decision has been executed.** The saved
queries contain one symbolic sample and no observation values. This work used
no optical point evaluations, archived cases, or inverse optimization.

This note records the executable layer beneath
[UNIVERSAL_FULL18_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/UNIVERSAL_FULL18_THEORY.md). A universal observation
partition and its selectors have not been computed. The bounded implementation
can return unresolved; it is not the unrestricted finite-decision theorem.

## 1. Preserve the optical graph instead of expanding every root sign

[`exact_smt_graph.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_smt_graph.py) exports polynomial
equalities and inequalities in all eighteen transformed physical coordinates.
No glass, geometry, beam, phase, wedge or speed coordinate is calibrated.
The exact original coordinate prior is supplied by
[`exact_prior.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_prior.py): four shared positive
algebraic tangent caps, their defining polynomials and isolating intervals,
and the literal binary64-rational glass endpoints. An exact-decimal glass box
would be a different prior.

For each requested sample, the graph retains thirty auxiliary real variables:
six rotor coordinates, eighteen positive optical roots, and six local ray
positions. Polynomial expressions are shared through named definitions. The
rotors are fixed by their exact rational formulas; positive-root equations
select unique roots; the retained nonzero intersection denominators determine
unique positions. Thus a strict admissible physical vector determines at most
one auxiliary trace, and the existence of that trace expresses compatibility.
The roots and positions have **not** been eliminated from the decision problem.

The export supports distinct nonnegative indices at the exact step
Delta = 1/20. Large indices increase the rotor powers and their degrees;
sample count alone does not bound that cost. Strict physical guards apply at
the requested sample times, not at every intermediate real time. Equivalence
is to the declared reduced per-axis mathematical model and original prior.

For the saved symbolic index k=1, the standalone graph has eighteen physical
variables, thirty trace auxiliaries and seven shared coefficient symbols:
four caps, two observations and their common allowance. It uses 457 polynomial
definitions and 116 assertions. After inlining definitions, its maximum
optical assertion degree is fourteen; cap polynomials raise the overall
maximum to twenty. These figures belong to this auxiliary representation and
this index. They cannot be combined with the eighteen-variable dimension of
the fully eliminated representation to claim an eighteen-variable degree-
fourteen decision problem. The separate graph check is saved in
[`graph_check.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/exact_smt_2026_09_16/graph_check.json).

## 2. The two questions actually encoded

Let C(y,eta,x,u) be the exact prior, strict optical graph and coordinatewise
observation bands. Here x contains all eighteen physical variables, u the
trace auxiliaries, and eta is a nonnegative deterministic allowance. Let
G_tau(x,z) mean that every native-coordinate error meets its specified positive
exact rational tolerance, with the chosen strict or non-strict convention.

[`exact_recovery_queries.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_recovery_queries.py)
constructs the compatibility question

\[
 \exists z,u_z\ C(y,\eta,z,u_z),                                      \tag{1}
\]

and the compatible-estimate accuracy question

\[
 \exists z,u_z\ \left[C(y,\eta,z,u_z)\ \wedge\
   \forall x,u_x\big(C(y,\eta,x,u_x)\Longrightarrow G_\tau(x,z)\big)
 \right].                                                           \tag{2}
\]

Free declared center constants in the satisfiability query supply the
existential quantifiers. Every competing physical variable and trace auxiliary
is explicitly universally quantified. Universally quantifying auxiliaries in
the implication is correct: incompatible auxiliary assignments have a false
antecedent, while every compatible trace must satisfy the accuracy comparison.
Dependency-ordered nested `let` expressions keep polynomial definitions inside
the relevant quantifier scope.

Shared cap constants remain outside the universal quantifier. The positive
center compatibility conjunct enforces their defining equations and isolating
intervals, so invalid cap values cannot make the competitor implication
vacuously true. Native-tolerance constants are likewise defined at top level.
Question (1) is decided before an UNSAT answer to (2) can be called an accuracy
obstruction. An empty fiber supplies no recovery guarantee.

The estimate in (2) must itself fit the observations and satisfy the physical
prior. Failure of (2) means that no **compatible** estimate has the stated
guarantee. It does not establish impossibility for an unrestricted output
vector, or for a physical output that is allowed not to fit the data.

## 3. Native accuracy without approximate transcendental constants

For transformed angular coordinates x and z, the native coordinate is
c atan(x). At Delta = 1/20, c is 20/pi for speed, 360/pi for phase in degrees,
and 180/pi for wedge or beam angle in degrees. Both transformed values lie
strictly between -1 and 1, so 1+xz is positive and their inverse-tangent
difference lies in the tangent chart (-pi/2,pi/2).

For a positive tolerance tau no greater than the coordinate's full prior
width, put T = tan(tau/c). Then, with the same comparison on both sides,

\[
 |c\arctan(x)-c\arctan(z)|\ \triangleleft\ \tau
 \quad\Longleftrightarrow\quad
 (x-z)^2\ \triangleleft\ T^2(1+xz)^2,
 \qquad \triangleleft\in\{<,\le\}.                                  \tag{3}
\]

The other seven coordinates use squared native differences directly. A
tolerance greater than the full native width makes its comparison true. At
exactly the width, only the non-strict comparison can be dropped: opposite
prior endpoints fail the strict comparison. Zero tolerances are outside this
API's declared input contract.

[`exact_native_accuracy.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_native_accuracy.py)
represents each required T = tan(p*pi/q), 0 < p/q < 1/2 in reduced form, by

\[
 \operatorname{Im}(1+iT)^q=0,\qquad \ell<T<r.                         \tag{4}
\]

The rational interval is proved to contain the intended root. Machin's
identity and alternating arctangent series give strict rational bounds for
pi. Alternating sine and cosine series bound tangent on an interval strictly
inside (0,pi/2). The algorithm refines until r-l < 3/q. Finite real roots of
(4) are tangent values at angles separated by pi/q within the inverse-tangent
chart. Since the derivative of tangent is at least one and pi > 3, distinct
roots are separated by more than 3/q. Therefore this interval contains exactly
the intended root, including when that root is rational.

Complex repeated squaring expresses (4) using degree-two equalities and
O(log q) named auxiliary pairs. Each pair equals a polynomial of earlier
variables, so the ladder is uniquely determined by T; it introduces no
additional root choice. This bounds the number of ladder operations, not the
bit cost of rational isolation or the cost of solving the combined formula.
The current isolator has an explicit 256-term ceiling and can raise a
construction-budget exception for extreme rational inputs. Such an exception
is not an impossibility result.

The exact-control record
[`native_accuracy_check.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/native_accuracy_check.json)
reports four independent small Sturm root counts, full-width strict/non-strict
controls, and an exponent q=180,000,000 represented with 76 auxiliary variables.
It contains no optical solve. Callers choose exact rational tolerances: the
rational 1/1000 and the exact stored binary64 value of `.001` are different
inputs. The exported example uses 1/1,000,000 for all coordinates solely to
check the encoding; it changes no research acceptance criterion.

The separate
[tangent-to-backend integration controls](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/native_tangent_backend_check.json)
passed eight synthetic decisions in 1.297 seconds: exact models for tan(pi/4)
and tan(pi/6), rejection of their negated defining facts, and strict versus
closed comparisons at exact equality. All eight decisions completed within
their caps, with four SAT, four UNSAT and no UNKNOWN results. These controls
connect the compact constant encoding to the exact backend; they contain no
optical graph or observation data.

## 4. Bounded execution and interpretation of answers

[`exact_real_backend.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_real_backend.py) accepts exact
real-polynomial SMT formulas through an isolated Z3 process. The compatibility
query is quantifier-free nonlinear real arithmetic; the accuracy query retains
its real universal quantifier. Time, memory and external wall-clock controls
limit a call. Exact model values are rational numbers or algebraic root
descriptors, not decimal approximations.

The backend uses Z3 5.1.0.0 with exact `zero_accuracy=0` and deterministic
witness settings. The primary algorithm descriptions are
[Programming Z3, Sections 6.4 and 6.5](https://z3prover.github.io/papers/programmingz3.html)
for quantified and quantifier-free nonlinear real arithmetic, and the
[Z3 strategy reference](https://microsoft.github.io/z3guide/docs/strategies/summary/)
for the exact-zero setting. The initial
[backend controls](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/exact_backend_2026_09_16/backend_check.json)
contain twelve synthetic polynomial decisions and nine invalid-input checks.
The final-source-bound
[resource controls](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/exact_backend_2026_09_16/backend_resource_check.json)
cover resource-status handling and four regressions after that handling was
corrected. Neither report contains an optical query. The Z3 memory limit
covers solver allocations; the external hard wall bounds the worker lifetime,
but there is no operating-system quota on total Python process memory.

The implemented classifier requires supplied exact observations and allowance.
Its possible reported outcomes are:

- Compatibility UNSAT: the stated mathematical data problem is inconsistent.
- Compatibility SAT and accuracy SAT with all eighteen exact model values:
  an accurate compatible estimate under the requested convention.
- Compatibility SAT and accuracy UNSAT: no compatible estimate satisfies the
  requested all-coordinate guarantee.
- UNKNOWN, resource exhaustion, unavailable backend, or incomplete exact
  model extraction: unresolved, without recovery or impossibility claims.

Input-validation or coefficient-construction failures currently raise explicit
exceptions before this classification. A finite allowance models a declared
deterministic uncertainty set. With zero allowance, exact rationalized stored
observations can be inconsistent with the mathematical forward map; a numerical
fit does not repair that logical issue.

SAT and UNSAT are trusted backend results, not independently checked proof
certificates. A successful transformed estimate is represented by exact
rational/algebraic coordinates; native angular outputs are exact inverse-
tangent expressions in those coordinates. The current wrapper does not build
the universal observation partition or an adversary selector for every failed
center. Independent certification of the compiler and backend remains separate.

## 5. What the saved full queries establish

[`recovery_queries_check.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/recovery_queries_check.json)
records a 0.390-second Z3 parsing, type and scope check of
[`full18_feasibility_symbolic.smt2`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/full18_feasibility_symbolic.smt2)
and
[`full18_accuracy_symbolic.smt2`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/full18_accuracy_symbolic.smt2).
The first has 55 declared constants and 116 assertions. The second has 276
declared constants, 228 assertions, and one universal quantifier over eighteen
physical and thirty trace variables. All eighteen estimate variables remain
free, and no competing physical variable leaks outside its quantifier.
The two files contain 37,413 and 111,606 bytes respectively; the metadata and
source/output hashes are saved beside them.

The record explicitly reports zero solver `check` calls, zero supplied
observation values, zero optical evaluations and zero inverse decisions.
Free symbolic observation constants in an exported satisfiability formula do
not constitute a classification for every observation. The independent
[`native_query_proof_review.json`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/decision_2026_09_16/native_query_proof_review.json)
also records the mathematical branch, native-unit and quantifier-scope review.

The useful implementation advance is a concrete, exact, full-eighteen input
and output contract for the desired accuracy question. The unresolved practical
issue is whether a bounded exact backend can decide an informative complete
optical instance at useful scale. Neither compact syntax, successful parsing,
nor a correct local algebraic identity answers that question. No universal
fast solver, additional recovered case, or resolved archived failure follows
from the current records.
