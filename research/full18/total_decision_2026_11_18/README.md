# Any Refinement

**Decision theorem.** Give Any Refinement a timed workpiece with any finite number \(N\) of rational timestamps and planar positions, and a rational tolerance \(\epsilon\ge0\). For the repository's ordered three-prism coupled vector-Snell model with all eighteen settings free in their prior, it returns one physical scanner meeting every coordinate bound or a finite proof that the full prior contains none. This includes \(\epsilon=0\), repeated times, speed collisions, and solutions lying exactly on a prior or measurement boundary. A valid physical ray must transmit and travel forward at each supplied time. The theorem permits arbitrarily small positive clearance.

The October inverse established global compatibility on the original clock. The implementation here accepts arbitrary finite rational schedules and returns replayable evidence for either decision. The termination statement permits unbounded time and memory as input sizes grow. The general proof search can be prohibitively expensive even for a short record. [Original global construction](../theory/global_inverse_completeness.md) · [Decision entry point](decide_workpiece.py)

## How refinement decides the workpiece

The numerical witness stage includes a sparse-clock phase fit for the original full18 prior. Each glass index is free, and the code enforces the phase limits at the declared zero of time. Both the worker and the caller replay a successful proposal on the original rows. [Phase coordinates, solver and validation](../clock_recovery_2026_11_19/README.md)

Keep an active set \(A\) of original reading indices. Its feasible scanners satisfy the hardware prior, every physical ray condition at those times, and both closed coordinate bands for each included reading.

1. Start from any subset \(A_0\). Solve for **one** scanner fitting the active readings. A verified contradiction on \(A\) immediately gives NO for the whole workpiece because every full solution must satisfy \(A\).
2. Replay that same scanner against all \(N\) original readings, using their original timestamps and the same phase origin. If it passes, return it with a YES certificate.
3. If the candidate misses a band or fails a physical ray condition, add at least one such reading to \(A\), keep all previous constraints, and repeat.

If \(K_i\) is the set of scanners satisfying reading \(i\), the invariant is

\[
\bigcap_{i=1}^{N} K_i \;\subseteq\; \bigcap_{i\in A} K_i .
\]

Each failed replay adds a previously inactive reading. With complete active-set solves and exact replay, there are at most \(N-|A_0|\) enlargements and at most \(N-|A_0|+1\) solves. This counts rounds. A single exact solve can be expensive, and the active set can grow to the whole record. A flat scanner witnesses the empty record.

In the executable the nonlinear solver performs refinement within each time allowance. The default worker carries its active readings forward when it retries with a larger allowance. An active-set infeasibility report directs an independent contradiction search. A parallel exhaustive search on the full graph guarantees termination even if the bounded worker runs out of time. Every completed verdict carries a certificate tied to the supplied workpiece. [Refinement worker](decision_backend.py) · [Proof race and verifier](decide_workpiece.py)

## Run and verify

When the immediate goal is one scanner, use **--yes-only** or the in-process Python function **quick_yes(times, pairs, epsilon)**. The new bench search estimates signed rotation rates from the timed spots, tries catalog wedge settings, and verifies the resulting physical chart on every reading. Four noisy N-BK7 simulation records produced verified YES results within 10 µm per coordinate. [Bench settings, runnable example and timings](../realistic_yes_2026_11_18/README.md)

The workpiece verifier also accepts complete NO proofs assembled from independent one-reading inequalities or a checked cover of the fourteen optical coordinates. The cover form needs at most five inequalities from distinct readings at each leaf. [Full-prior separation theorem and proof assembly](../global_separation_2026_11_18/README.md)

The command also tries geometry, signed-frequency and slow-motion methods on their supported schedules. The Phase 2 benchmarks used 200 spots. The point verifier handles irregular rational times directly. [Phase 2 stress tests and replayable certificates](../practical_2026_11_18/README.md)

The same command now tries short-arc scanner proposals, signed optical
projections, and an endpoint-motion bound that works at arbitrary screen
radii. The complete proof search handles cases these methods leave open.
[Phase 3 under adversarial perturbations](../phase3_2026_11_18/README.md)

From the repository root, solve the supplied record and replay the evidence against the same input.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/total_decision_2026_11_18/two_spot_workpiece.json --output decision.json
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/total_decision_2026_11_18/two_spot_workpiece.json --verify decision.json
~~~

The Python entry point is **any_refinement(times, pairs, epsilon)** in **decide_workpiece.py**. It accepts the same exact values and returns the same decision and certificate as the command. Existing callers can continue to call **decide**. [Python API](decide_workpiece.py)

Supply your own file using the same commands. The simplest input looks like this.

~~~json
{"timestamps":["0","1/1000000000"],"observations":[[0,0],[1,0]],"epsilon":"0"}
~~~

Times are in seconds from the scanner's specified phase origin. Coordinates and ε use native screen-length units. JSON decimals, integers, and fraction strings specify exact rationals. The earlier *samples* format with *time_exact*, *x*, *y* also works. An explicit **--epsilon** overrides the declared **epsilon** or **observation_error_per_coordinate_exact**. Rows may be out of order. Repeated times retain every reading's own measurement bands. The empty record admits a flat scanner.

**YES** includes all eighteen exact chart settings, either rational or specified by isolated algebraic roots. The chart-to-hardware formulas recover the signed speeds and physical angles. The result includes a maximum coordinate error bound and a decimal display of the scanner. Use its exact chart for replay. **NO** includes a verifiable obstruction, which can use a subset of observations if that subset already excludes the whole prior. The verifier binds the exact times, positions and ε and reconstructs the applicable equations. An interrupted search has produced no decision. [Clock, prior and hardware formulas](clock_graph.md)

## What is the range?

For a fixed schedule \(T=(t_1,\ldots,t_N)\), let \(P_T\) contain the scanner charts physical at all those times. Write

\[
 R_T=\{(F_\theta(t_1),\ldots,F_\theta(t_N)):\theta\in P_T\}.
\]

This is the joint range of **one** scanner over the entire record. It is semialgebraic in screen coordinates by projection. Keep the screen outputs free in the rational polynomial graph and eliminate the scanner and ray variables. The physical branch determines every sampled output from the eighteen chart coordinates. Thus \(\dim R_T\le18\), and with \(N>9\) its exact range has empty interior in \(\mathbb R^{2N}\). A collection of separately reachable spots can still be impossible as one timed workpiece. The code decides membership of \(y\) in \(R_T+[-\epsilon,\epsilon]^{2N}\) directly. [Exact graph](optical_graph.py)

There is also a single critical error for each workpiece,

\[
 e_*=\inf_{\theta\in P_T}\max_{i,j}|F_{\theta,j}(t_i)-y_{ij}|.
\]

A flat, centered scanner gives a finite upper bound \(\max_{i,j}|y_{ij}|\) on every nonempty input. Keeping the allowance as a free variable and projecting the graph onto that line produces an upward-closed semialgebraic set over the rationals. Hence \(e_*\) is real algebraic and the feasible allowances are either \([e_*,\infty)\) or \((e_*,\infty)\). Quantifier elimination can compute the endpoint and its inclusion flag in principle. The shipped decision takes ε as input and checks the actual fiber, including at equality. This characterization allows either endpoint type without claiming an example of each for the unrestricted optical range. Distance to \(R_T\) is 1-Lipschitz in the target's maximum coordinate norm by the triangle inequality. This also quantifies how a rounding error in the target can move its critical tolerance.

## Why one of two finite proofs must be found

1. **Compile exact sampled optics.** Take the common denominator of the timestamps and the native 20 Hz grid. A unit rotor for the refined clock is linked to the native speed by binary powers and strict principal-branch inequalities. Each Snell interface and plane intersection has polynomial equations and explicit strict tests for its physical branch. Prior and measurement bounds are closed. The resulting rational graph uses degree at most two even for very large clock numerators or denominators. Arbitrary row subsets preserve the identical native speed and phase contract. [Derivation](clock_graph.md)
2. **A real feasible point has a finite description.** The graph is an existential sentence over the rationals. The real algebraic numbers and the reals are real closed, so existence over the reals implies existence with every chart and ray coordinate real algebraic. These finitely many coordinates generate a finite separable extension of the rationals. By the primitive element theorem each is a rational polynomial in one real root \(\alpha\). Specify an integer square-free polynomial for \(\alpha\) and two rational endpoints isolating it. This is an exact scanner certificate even if the feasible set contains no rational point. The verifier substitutes all coordinates modulo the polynomial, tests shared roots using a polynomial gcd and Sturm counts, and otherwise refines the isolator until the sign is separated from zero. Each sign test terminates. [Witness search and verifier](algebraic_witness.py)
3. **An empty graph has a rational contradiction.** Replace \(g\ge0\) by \(g-s^2=0\) and \(g>0\) by \(g s^2-1=0\), with a fresh real \(s\) each time. Denote all lifted equations by \(f_i=0\). The real Nullstellensatz gives a finite identity \(-1=\sum_i a_i f_i+\sum_j c_j b_j^2\) with rational polynomials and positive rational \(c_j\). A common real zero would make the right side nonnegative. The checker multiplies out the two sides exactly. The converse uses the real prime ideal theorem and transfer for real closed fields. This remains valid when a sequence of rays converges to grazing and the limit itself is excluded. [Proof and exhaustive search](nonexistence.md)
4. **Search both sides fairly.** Finite vectors of natural numbers encode the defining polynomial, isolator, and rational coordinate polynomials. Every such positive receipt occurs at a finite index. On the negative side enumerate finite sets of ideal columns and square columns and solve their coefficient equations over the rationals. A valid identity has a linearly independent such representation with the required square signs. Each side advances by a finite step before the next round. A feasible problem must eventually produce a positive certificate, and an infeasible problem must eventually produce a negative one. No numerical residual, solver timeout, or claim of uniqueness enters the argument. [Driver](decide_workpiece.py) · [Negative checker](nonexistence.py)

The proof extends to algebraic screen readings and algebraic tolerances on the same rational clock. Adjoin one variable for each algebraic constant with its defining polynomial and rational isolating interval and use that variable in its measurement bands. The published JSON interface accepts rational values including finite decimals.

Finite encodings matter. For example, at zero tolerance take two readings at the same time, one at the origin and one at \((x,0)\). This input is feasible exactly when \(x=0\). If arbitrary computable-real approximation oracles counted as input, choose \(x=2^{-h}\) when a machine halts at step \(h\), and zero otherwise. Simulating through the requested precision gives an approximation oracle. Deciding that pair for every oracle would decide halting. Finite decimals and exact fractions avoid this problem. The rational-clock construction also relies on a common tick.

## Making the proof search usable

The solver first tries exact screen and motion bounds, a flat scanner, and spectral support inequalities. Numerical proposals include a shared-geometry fit on the original clock and slow-rotation and clustered-exposure fits on their applicable schedules. Each numerical candidate requires full physical verification. A second route searches the eighteen algebraic scanner coordinates and computes their unique physical rays. The optional **--fit-seconds** and **--exact-seconds** settings budget accelerators while the two-sided decision retains its completeness guarantee. [Original benchmark witnesses](../feasibility_2026_11_18/README.md) · [Exact candidate replay and timings](backend.md)

The open problem is to find either a feasible scanner or a global contradiction quickly from the readings alone, especially near the minimum feasible tolerance. For YES this requires a candidate that survives every reading. For NO, one option is to discover one-reading inequalities that jointly cover the full optical prior. The existence proof supplies a finite cover, and its cost depends on how many cuts and optical cells are needed and what it costs to certify the cuts. A useful runtime estimate would relate those quantities to the record length, timing and distance from the feasibility boundary. Exact boundary contact also needs to be accounted for. [Global row certificates and remaining costs](../global_separation_2026_11_18/README.md)

The supplied two-spot workpiece requests motion of one unit in \(10^{-9}\) seconds. Each position has a verified stationary-scanner solution on its own. For these two small-radius endpoints let \(L\) be the proved screen displacement bound per unit change in the prism face slopes. The greatest face slope change is at most \(2(22/7)(7/2)(13/40)|\Delta t|\), using the whole speed and wedge priors. This is below \(1/100\), so the endpoint estimate applies and gives a screen displacement below **0.032672**. The requested displacement of **1** proves **NO** for every scanner. The same inequality subtracts \(2\epsilon\) from the required coordinate motion for noisy readings and checks both endpoint radius guards. [Workpiece](two_spot_workpiece.json) · [Saved NO proof](two_spot_no.json) · [Endpoint bound and hypotheses](../global_2026_11_18/positive_radius.md)

## Reproducible checks

~~~powershell
python -S -B research/full18/total_decision_2026_11_18/decision_checks.py
python -S -B research/full18/total_decision_2026_11_18/clock_check.py
python -B research/full18/total_decision_2026_11_18/backend_checks.py
python -B research/full18/total_decision_2026_11_18/native_search_checks.py
python -B research/full18/total_decision_2026_11_18/nonexistence_replay.py --weak-model
~~~

The controls distinguish a touching band from a band shrunk by \(10^{-32}\), find an isolated irrational solution, reject altered certificates, and exercise an open-boundary polynomial refutation. An independently constructed moving-prism ray checks all 412 graph atoms at zero error on an irregular clock. A separate 200-row nonconstant exact scan checks all 11,711 graph coordinates from a supplied chart. A conditioned optical contact test admits zero flight on the weak graph and rejects it under the physical strict guard. These graph and candidate checks have different evidence from a blind solve. Unseeded NLSAT exceeded a 15-second test budget on even one zero spot and a two-spot moving record. The flat shortcut solves the zero spot directly. Practical runtime on an arbitrary finite workpiece remains open. [Decision controls](decision_checks.py) · [Independent moving-ray check](clock_check.py) · [Contact checks](nonexistence_replay.py) · [Backend controls](backend_checks.py)
