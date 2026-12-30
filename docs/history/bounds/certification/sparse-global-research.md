> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SPARSE_GLOBAL_RESEARCH_2026_09_27.md)

# Sparse global optimization: verified literature and the actual optical graph

September 27, 2026. This is a source-based assessment and a symbolic graph
audit. It evaluates no optical observations and invokes no optimization
solver. All eighteen physical parameters remain unknown.

## The primary result worth using

Jie Wang, Victor Magron, Jean-Bernard Lasserre and Ngoc Hoang Anh Mai,
**CS-TSSOS: Correlative and Term Sparsity for Large-Scale Polynomial
Optimization**, ACM Transactions on Mathematical Software,
[DOI 10.1145/3569709](https://doi.org/10.1145/3569709).
The [authors' full text, arXiv:2005.02828v2](https://arxiv.org/html/2005.02828v2)
was retrieved and read, especially Sections 3 and 4.

Theorem 4.1 says that, at a fixed relaxation order, the term-sparsity
sequence reaches the corresponding correlative-sparsity relaxation after
finitely many sparsity steps **when the specified maximal chordal extension
is used**. Section 4.1 then adds redundant ball constraints on each variable
clique; with the required compactness and correlative-sparsity construction,
increasing relaxation order converges to the global optimum. Theorem 4.2
gives a sparse representation of a strictly positive polynomial. These are
global lower-bound/positivity results, not a guarantee that order one or two
recovers our parameters, or that any hierarchy level finishes quickly.

An important distinction is stated in the original abstract of Wang, Magron
and Lasserre's **Chordal-TSSOS**, [DOI 10.1137/20M1323564](https://doi.org/10.1137/20M1323564):
the faster chordal variant lacks the theoretical convergence guarantee of
the original TSSOS construction. One must not use the fastest heuristic
chordal option and cite Theorem 4.1 as if its hypotheses held automatically.

Section 4.3 of CS-TSSOS also distinguishes convergence of bounds from
extracting an optimizer. Sparse moments do not by themselves give a single
consistent physical vector. Numerical small-rank tests are proposals;
our deterministic contract still needs exact identities, validated physical
margins, and a full-record residual check.

## What the repository actually had

`risley_lattice/sparse_moment.py` is explicitly a first-order outer moment
proposal. Its default bags are polynomial supports, and its metadata says
`running_intersection_verified=False`. It correctly does not claim sparse
hierarchy convergence. Its previous inconclusive low-order optical runs
therefore do not test the full CS-TSSOS theorem. Conversely, citing CS-TSSOS
does not retroactively upgrade those proposals into certificates.

The reduced transfer graph already retains all eighteen physical unknowns,
has quadratic equations, and supplies finite rational bounds for every
auxiliary. It closes some strict physical guards and uses enlarged rational
angle bounds, so it is an OUTER graph. Excluding this larger set is useful
for physical exclusion. Finding a feasible point in it is not yet physical
existence or a recovered optical system.

## A new verified structure on all 200 samples

`risley_lattice/correlative_cover.py` constructs the correlative graph by
making each complete polynomial support a clique. It adds a shared clique
of all eighteen physical coordinates, eliminates auxiliaries by a
deterministic minimum-degree rule, and retains the shared physical core
until last. Elimination creates a parent tree of bags. A separate checker
verifies every polynomial support is contained in a bag and that the bags
containing each variable form a connected subtree (running intersection).

Contained bags are removed only by contracting a tree edge toward a
containing neighboring bag. This preserves running intersection and support
coverage. The resulting cover is checked again. No physical variable is
calibrated or eliminated as an output, and no constraint is dropped.

For the COMPLETE symbolic 200-sample reduced transfer graph the saved audit
finds:

* 17,243 graph coordinates, including all eighteen physical unknowns;
* 27,424 polynomial equations/inequalities, all covered;
* 12,014 maximal bags after removing 5,229 redundant bags;
* largest bag size 39, hence largest dense order-two moment matrix size 820;
* verified running intersection for every graph coordinate.

These are exact graph counts from a particular construction, not sampled
hardware evidence. The ten-sample graph has a largest bag of 50 under the
same heuristic; monotone behavior in record length or a uniform optimal
treewidth theorem is not claimed.

There are still many blocks. Summing squared order-two block sizes gives
368,544,117 entries before accounting for symmetry, term sparsity, duplicate
moments, localizing matrices or solver overhead. Small maximum block size
alone does not establish practical whole-problem cost. Term sparsity and
selective strengthening are substantive next obligations.

All graph coordinates have finite rational bounds. After the exact affine
normalization into [-1,1], each bag admits the redundant ball inequality

    |bag| - sum_{i in bag} z_i^2 >= 0.

These inequalities preserve the entire bounded graph and supply the local
Archimedean condition used by the cited convergence route. The audit records
their exact supports and squared radii. Fixed-width-zero coordinates can be
substituted exactly when building a normalized hierarchy; they must not be
divided by a zero radius.

## What this allows, and what is still missing

This closes a concrete structural prerequisite for applying a convergent
sparse moment/SOS hierarchy to the existing full-record OUTER graph. It does
not implement that hierarchy, prove low-order exactness, certify a new
excluded physical region, or solve an observation.

The next justified implementation is to use these verified bags and local
balls, preserve equality ideals and shared separator moments, and inspect
the term-support growth before constructing an expensive order-two problem.
Increase both sparsity level and relaxation order in the way required by
the theorem. For a proposed exclusion, export a polynomial identity with
verified nonnegative/SOS terms and check it independently. A floating SDP
status is not an exclusion certificate.

Strict physical boundaries need separate care: a certificate excluding the
closed outer graph is sound for the strict model; failure to exclude may be
caused by an outer or boundary point. No compactness theorem turns that
failure into an impossibility claim. Exact native-prior constraints and
branch validation are required before feasible-point extraction can claim
reconstruction. The unresolved full18 task remains selecting or bounding
the shared nonlinear hardware from the observations.

## Other retrieved sources and why they are not a shortcut

Zha, Villanueva and Houska's [Interval Superposition Arithmetic](https://arxiv.org/html/1610.05862v2)
and Su et al.'s [Interval Superposition Arithmetic for Guaranteed Parameter
Estimation](https://arxiv.org/html/1810.11967),
[DOI 10.1016/j.ifacol.2019.06.124](https://doi.org/10.1016/j.ifacol.2019.06.124),
were also retrieved in full. Their factorable-function enclosures are
relevant to broad parameter boxes. Linear arithmetic complexity in the
number of variables is not a linear-complexity solution of global set
inversion. The separate global-inversion research note evaluates this
route's mixed-dependency limitation and contractor alternatives.

## Evidence

Reproduce with `python experiments/correlative_cover_control_2026_09_27.py`.
The report and self-contained graph covers are in
`experiments/results/universal_attack_2026_09_27/correlative_cover_control.json`
and `correlative_cover_1.json`, `correlative_cover_10.json`,
`correlative_cover_200.json`. Controls include a triangle of pair bags that
must fail running intersection, deliberately broken tree links, and a
missing-support example. No observations, solver calls or optical evaluations
occur. Retrieved source text is saved under the neighboring `research/`
directory for audit; the linked original articles remain the references.
