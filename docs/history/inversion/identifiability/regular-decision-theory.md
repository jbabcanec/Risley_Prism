> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_DECISION_THEORY_2026_09_17.md)

# What regular compact observations decide, and what they do not

September 17, 2026. Mathematical audit and exact scalar controls only. The
latest `HANDOFF.md`, `DIARY.md` and preceding decision/regularity notes were
read. No optical evaluation, optical inverse decision, archive read or recovery
campaign. T10 remains deferred.

The main new algorithmic warning is precise: **compactness does not make an
arbitrary counterexample-guided strict-accuracy loop terminate**. An explicit
rational sequence below fails forever at exact tolerance equality, even for
an identity forward map. A separate, credited consequence of the existing
weak-phase estimate shows that the newly regular moderate-observation domain
still has no uniform positive parameter-separation modulus. These are limits
of inference from regularity, not new optical recovery or uniqueness claims.

## 1. Complete exact decidability is already proved

`UNIVERSAL_FULL18_THEORY.md` already proves finite exact algebraic classification
for rational/algebraic observations and deterministic allowances, including
strict tolerance equality, singular fibers and all original full18 coordinates.
`OUTSIDE_CENTER_GEOMETRY_2026_09_17.md` and `OUTSIDE_SYNTHESIS_2026_09_17.md`
already reduce the output decision to eighteen coordinate projections followed
by an accurate-center feasibility test. Those results do not require the new
moderate-observation condition. Recasting them as a new completeness theorem
would overstate this pass.

The new condition

\[
             |y_{k,a}|+\eta_{k,a}\le50\quad\text{for every retained coordinate}
\]

does give something additional. `ATTACK_OPTICAL_SEPARATORS_2026_09_17.md`
forces all compatible sampled roots above
\((1/5,3/3250,1/25)\). The bounded closed optical graph with those weaker
non-strict lower bounds projects to a compact physical domain, and its
compatible set \(S\) agrees exactly with the original strict sampled model.
The four affine coordinates retain their complete prior fibers. Thus \(S\)
is compact, possibly empty, and consists of strictly physical sampled systems.
This is the compactness result in `ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md`.
It makes coordinate extrema attained and removes sampled critical-closure
ghosts. It does not automatically resolve strict output-tolerance boundaries.

For a fixed finite rational timestamp vector the exact transformed optical
graph is semialgebraic. Native angular error comparisons with rational
tolerances are also exact algebraic predicates, using the existing tangent
addition construction. Exact equality is therefore a finite algebraic sign
question for the declared input representation, not an unknown theorem of
analysis. The existing compiled engine has not established useful running
time or implemented a completed full inverse decision on this observation
class. These are separate obligations.

## 2. Attainment yields finite extremal witnesses, not a fixed-call algorithm

Assume \(S\ne\varnothing\), use native coordinates, and set

\[
 a_j=\min_{\theta\in S}\theta_j,\qquad
 b_j=\max_{\theta\in S}\theta_j.
\]

For strict coordinate tolerances \(\tau_j>0\), the complete set of arbitrary
accurate centers is the open rectangle

\[
 C_\tau=\prod_{j=1}^{18}(b_j-\tau_j,\ a_j+\tau_j).       \tag{1}
\]

Accordingly:

- An arbitrary center works exactly when \(b_j-a_j<2\tau_j\) for every \(j\).
  A coordinate midpoint belongs to the original native prior rectangle.
- A compatible physical output works exactly when \(S\cap C_\tau\ne\varnothing\).
- A merely physically admissible output is a third convention: intersect
  \(C_\tau\) with the specified physical domain, not automatically with \(S\).

Compactness is what makes both endpoints in (1) strictly excluded. If one
width equals \(2\tau_j\), strict arbitrary-center recovery fails. For
non-strict accuracy all intervals in (1) become closed, so that equality can
instead succeed. No rounding of these decisions is allowed.

Choose one compatible minimizer and one compatible maximizer per coordinate.
Their union \(W\subset S\) contains at most 36 systems. For every native output
\(z\),

\[
 \forall\theta\in S:\ |z_j-\theta_j|<\tau_j\ (\forall j)
 \quad\Longleftrightarrow\quad
 \forall w\in W:\ |z_j-w_j|<\tau_j\ (\forall j).          \tag{2}
\]

This follows by taking the largest distance on each attained coordinate
interval; it is a compact-set corollary of the already proved center geometry.
For an arbitrary-estimator obstruction, two extrema from one coordinate of
width at least \(2\tau_j\) suffice as explicit incompatible-accuracy witnesses.
For a compatible-output obstruction, the same finite witness set still leaves
the global question \(S\cap C_\tau=\varnothing\). A disconnected fiber can
miss a nonempty center rectangle, so a diameter bound alone remains insufficient.

The existence of these witnesses is not a promise that 36 feasibility calls
find them. Each is a global attained extremum of the full compatible set.
The present circuit elimination removes the four affine existential variables
exactly, but its fourteen nonlinear coordinates and their global sign conditions
still have to be accounted for. See `REGULAR_COUPLED_EXCLUSION_2026_09_17.md`.

## 3. A compact, regular strict-equality loop that never finishes

This is a synthetic one-dimensional algorithmic counterexample, not a claimed
optical inverse fiber. Let the physical prior be \([-1,1]\), let the forward
map be the identity, and take observation \(y=0\), allowance \(\eta=1\), and
strict native tolerance \(\tau=1\). Then \(S=[-1,1]\). The map is globally
injective and has derivative one; no forward singularity causes the problem.
Its best arbitrary and compatible center is zero with worst error exactly one,
so strict recovery fails and non-strict recovery succeeds.

Consider a loop that keeps compatible witnesses, finds a center strictly
accurate for those witnesses, and asks for a compatible counterexample. Start
with the witness \(+1\). For \(k=1,2,\ldots\), choose

\[
 z_k=4^{-k},\qquad w_k=-1+\tfrac12z_k.                    \tag{3}
\]

Every \(z_k\) and \(w_k\) is physically compatible. The new witness is valid:

\[
 |z_k-w_k|=1+\tfrac12z_k>1.
\]

After witnesses \(+1,w_1,\ldots,w_k\), the feasible centers are exactly

\[
                         (0,z_k/2).
\]

The next center \(z_{k+1}=z_k/4\) belongs strictly to this interval. Thus every
finite step is valid and every finite witness collection admits an accurate
compatible center, although the true accurate-center set is empty. The two
endpoint witnesses \(\{-1,+1\}\) would settle the issue immediately; the
adversary is never forced to choose the missing extremizer \(-1\).

Consequently a completeness proof cannot simply combine compactness, forward
Lipschitz bounds, a feasible-center oracle and arbitrary valid counterexamples.
It needs a rule that actually resolves attained extrema or exact equality, or
another termination proof. This does not prove that every such algorithm fails,
nor a complexity lower bound for exact algebraic methods.

An initial informal scratch schedule used \(z_k=2^{-k}\) with the same witness
formula. That schedule was rejected: its next center lands on the strict upper
endpoint and is not admissible for the previous witness. The saved controls
retain this expected rejection and validate the corrected schedule (3).

## 4. Regular optical observations still have no population separation gap

Here is a direct consequence of the previous weak-phase sensitivity theorem,
with an explicit moderate-output check. It is credited to that theorem rather
than presented as a new sensitivity mechanism.

Take a centered vertical source, three wedge magnitudes at most \(0.1^\circ\),
and any original indices, phases, speeds and geometry. Both beam angles and
source positions are zero in this witness subfamily. Since
\(|s_i|\le\pi/1800<1/500\), the old small-angle estimates give

\[
 |u_i|\le3i/500,\quad |q_i|\le3i/400,\quad
 |g_i|\le(i-1)/200\qquad(i=1,2,3).
\]

For upper position bounds let \(P_1=0\), \(G=(15,15,200)\), and compute

\[
 E_i=\frac{50}{49}\left(P_i+\frac{3(i-1)}{200}\right),\qquad
 P_{i+1}=\frac{197}{192}E_i+G_i\frac{3i}{400}.             \tag{4}
\]

This gives \(P_4<5\). Therefore every output of every system in this subfamily
has magnitude below five, at every real time. All transmitted roots and other
physical guards obey the old uniform strict small-angle margins. The new
moderate-observation regularity condition is thus well inside its range here.

For a concrete pair family, fix speeds \((1,2,3)\), let the second and third
wedges be \(0.1^\circ\), and let the first wedge be \(\epsilon^\circ\),
\(0<\epsilon\le0.1\). Compare first phases zero and one degree, with all
remaining coordinates identical. The shared nuisance values remain unknown to
an estimator; they are chosen only to define allowed full18 explanations.
Every speed is nonzero and distinct, and every wedge is nonzero. Their native
maximum distance is exactly one, while the existing first-prism phase bound
with \(M_1=1352\) gives

\[
 \sup_{t\in\mathbb R}\|F(\theta_\epsilon,t)-F(\theta'_\epsilon,t)\|_\infty
 \le1352\left(\frac{\pi}{180}\right)^2\epsilon
 <\frac{40898}{99225}\epsilon\longrightarrow0.           \tag{5}
\]

Thus no strictly positive lower bound on output separation for one-degree
native alternatives holds uniformly even on this regular moderate class with
distinct speeds and positive wedges. The same conclusion applies to every
finite timestamp list and to whole traces. Removing optical critical layers
does not remove weak parameter effects.

Equation (5) does not assert exact equality for any positive \(\epsilon\).
It is a limit/separation obstruction, not an explanation of noiseless optimizer
failures or a replacement for exact finite-data identifiability. It also does
not contradict an observation-specific positive residual gap when a proposed
strictly accurate center actually covers the full compatible compact fiber.
The latter is an instance-dependent fact, not a uniform population bound.

## 5. Finite-time structure and the remaining claim

The exact-grid Borsuk construction already rules out a general full18
parameter-uniqueness theorem for 200 rational-grid samples. Sontag's 37-time
theorem separates whole-trace equivalence classes only for generic distinct
times on a family analytic throughout a common interval. Samplewise moderate
observations supply no unsampled-time physical regularity, no certified generic
time tuple, and no classification of those whole-trace equivalence classes.
Equation (5) additionally prevents upgrading exact separability alone to a
uniform positive precision guarantee on the admitted regular class.

A Pfaffian zero-count route was checked at the level of its hypotheses against
[Gabrielov and Vorobjov, Sections 2--3](https://www.math.purdue.edu/~gabriea/GV02.pdf).
It requires a correctly constructed finite chain on a simple time domain, with
all its auxiliary functions analytic there; counting generic zeros alone does
not cover multiple zeros. Full-interval branch regularity would be additional
to the present samplewise condition. No chain-degree audit or useful count
certifying 200 samples was completed in this pass, and no such theorem is claimed.

The precise unresolved requirements are useful global confinement and exact
sign/extremum computations over the surviving nonlinear domain, with a complete
termination rule at strict tolerance equality. A general existence theorem for
exact algebraic classification is already available. Its impracticality and the
absence of a completed optical implementation must not be called a missing
mathematical decidability theorem.

The rational grid and literal stored timestamps remain separate contracts.
The exact decision theorem can in principle encode either fixed rational
timestamp vector through an appropriate common base step, but the presently
compiled small-step graph is the declared \(k/20\) graph. No new timestamp or
floating optical discrepancy bridge is established here.

## 6. Controls

`experiments/regular_decision_theory_controls.py` checks the corrected infinite
loop inequalities over a finite prefix, the rejected scratch schedule, compact
strict/non-strict endpoint logic, and the exact optical envelope arithmetic in
(4)--(5). It does not execute a forward optical trace or an inverse decision.
The infinite-loop proof is the formula and induction above; a finite prefix is
a reproducibility control, not a numerical proof of an infinite assertion.
The first control invocation failed before execution because one scalar check
was missing a closing parenthesis. Its source and error are preserved as
`initial_syntax_failure_source.py` and `initial_syntax_failure.json` in
`experiments/results/regular_decision_2026_09_17/`; the corrected report uses
its own current source hash.
