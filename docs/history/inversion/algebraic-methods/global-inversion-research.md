> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_INVERSION_RESEARCH_2026_09_27.md)

# Primary-source research on global contraction for the coupled inverse

September 27, 2026. This research pass read original papers, not only search
snippets. It preserves all eighteen unknowns, continuous ordinary glass,
the native parameter priors and physically transmitted wider-angle branches.
No optical record, forward evaluation, inverse iteration or archive sweep
was performed. The proposed implementations below have not been executed.

The most useful next implementation is **a network of exact optical,
rotor and affine-fiber contractors, strengthened by constructive
disjunction on shared hardware coordinates**. The literature supplies a
sound composition rule and practical scheduling techniques. It does not
prove a useful global runtime for this optical problem.

Interval superposition arithmetic (ISA) is worth retaining for inexpensive
enclosures of nearly separable expressions. It should not replace the
coupled inverse with a large coordinate grid: the mixed-dependence floor
proved below persists even as that grid is refined indefinitely.

## 1. Interval superposition arithmetic: verified claims and a sharp limit

Primary sources:

- Yanlin Zha, Mario E. Villanueva and Boris Houska,
  [Interval Superposition Arithmetic, arXiv:1610.05862v2](https://arxiv.org/html/1610.05862v2),
  especially Algorithms 1--2 and Theorems 4.3 and 4.7.
- Junyan Su, Yanlin Zha, Kai Wang, Mario E. Villanueva, Radoslav Paulen and
  Boris Houska,
  [Interval Superposition Arithmetic for Guaranteed Parameter Estimation](https://arxiv.org/html/1810.11967),
  Sections 3--6; published version
  [DOI 10.1016/j.ifacol.2019.06.124](https://doi.org/10.1016/j.ifacol.2019.06.124).

An ISA model assigns one interval coefficient to each coordinate's grid
cell and adds the selected coefficients. It uses `O(n N)` coefficient
storage and arithmetic work per primitive, with `n` coordinates and `N`
cells per coordinate. The parameter-estimation paper's sorted
ISM/interval intersection routine costs `O(n N log N)`. The paper
explicitly distinguishes this from global set inversion, whose arbitrary
accuracy still has exponential runtime. Its conclusion also reports that
its GPE example used fewer iterations but **more total CPU time than
SIVIA**. Thus neither reduced iteration count nor linear-sized storage is
evidence of a fast full18 solver.

The foundation's Theorem 4.3 bounds local enclosure width by

    O(diam(X)/N + diam(X)^2)

on a compact subset of a nonsingular domain with twice differentiable
atoms and appropriate remainders. Theorem 4.7 removes the second term for
separable functions represented through separable intermediate models.
The forward optical radical is not uniformly twice differentiable at a
critical exit. The existing reverse radical has a positive lower bound,
but replacing that atom does not remove mixed hardware dependence.

### A representation-level obstruction derived in this pass

Let an enclosure on a rectangle have the coordinate-additive form

    f(x,y) in I(x)+J(y),

where `I,J` may be arbitrary interval-valued functions, including grid
functions with arbitrarily many cells. Fix other coordinates if present.
Let `W` be the largest pointwise width of this enclosure at the four
rectangle corners, and let

    Delta f = f(x1,y1)-f(x1,y0)-f(x0,y1)+f(x0,y0).

Then

    W >= |Delta f|/2.                               (1)

**Proof.** The midpoint `m(x,y)=mid I(x)+mid J(y)` has zero mixed
difference. At each corner, `|f-m|` is at most half that corner's interval
width. The four-term triangle inequality gives `|Delta f|<=2W`. No
smoothness, approximation algorithm, or asymptotic argument is required.

For `f(x,y)=x*y` with side widths `wx,wy`, (1) reads

    W >= wx*wy/2.                                  (2)

This bound is sharp: with center `(cx,cy)` and halfwidths `(rx,ry)`,

    xy = cy*x + cx*y - cx*cy + (x-cx)(y-cy)

is enclosed by the additive affine part plus `[-rx*ry,rx*ry]`.
The residual interval has width `2rx*ry=wx*wy/2`. A fine coordinate grid
can make the affine discretization error small, but cannot reduce this
mixed remainder while retaining only coordinate-additive intervals.
If `f_xy` has one sign and magnitude at least `mu` throughout a rectangle,
the integral formula for the mixed difference similarly gives
`W>=mu*wx*wy/2`.

This is an intrinsic limit of a single coordinate-additive interval model,
not a new impossibility theorem for ISA combined with physical subdivision,
multiple overlapping models, a change of coordinates, or higher-dimensional
blocks. The exact rational control is
`experiments/isa_dependency_floor_control_2026_09_27.py`.

**Optical consequence.** Products between independent geometry and ray
coordinates, such as the final free-propagation term `d_W*q3`, occur
explicitly in the lifted optical equations. Wedges, rotors and indices
also interact before propagation. Increasing `N` on one unchanged broad
coordinate box does not by itself recover these correlations. This
observation concerns exact algebraic subexpressions; no optical dataset
or quantitative error floor for the complete scan is inferred from it.
Using a two-coordinate block for one product removes this particular
additive restriction at `O(N^2)` block storage, but overlapping blocks
still need consistency constraints.

## 2. Constructive disjunction: use every sample while slicing one cause

Primary sources:

- Gilles Chabert and Luc Jaulin,
  [Contractor Programming, author manuscript](https://webperso.ensta.fr/Jaulin/paper_chabert_quimper.pdf),
  published in Artificial Intelligence 173 (2009), 1079--1100,
  [DOI 10.1016/j.artint.2009.03.002](https://doi.org/10.1016/j.artint.2009.03.002).
- Bertrand Neveu, Gilles Trombettoni and Ignacio Araya,
  [Adaptive Constructive Interval Disjunction: Algorithms and Experiments](https://www.lirmm.fr/~trombetton/publis/acid_constraints_2015.pdf),
  Constraints 20 (2015), 452--467,
  [DOI 10.1007/s10601-015-9180-3](https://doi.org/10.1007/s10601-015-9180-3).
  Algorithm 1 on manuscript page 4 and the scheduling discussion on
  pages 6--9 were inspected; the algorithm page was also rendered.

A contractor must return a subset of its input box while preserving
every feasible point. Composition, iteration and sound disjunction
preserve that property. The CID operator for coordinate `j` is

    partition its interval into slices B1,...,Br;
    apply the complete contractor C to each slice;
    return the hull of C(B1),...,C(Br).              (3)

Every compatible point belongs to a slice and survives that slice's
contractor, so (3) is sound. Unlike shaving only the chosen coordinate's
ends, this can narrow other shared coordinates through the same trial
slice. Empty slices may be removed. Disconnected surviving pieces can be
retained separately if useful; taking their hull is sound but loses their
separation.

The ACID paper adapts how many variables receive this expensive treatment
based on measured contraction gains. Its speedups are empirical, not a
polynomial completeness theorem. It specifically explains why calling
strong consistency to a fixed point on every coordinate can be too costly.

**Mapping to this repository.** A trial slice of `n2`, for example, must
be propagated through both axes, all times, the exact prism relations,
the shared rotor constraints and the affine geometry/source fiber.
It must not become a separate free glass value for each sample. The new
fixed-speed rotor disk feasibility primitive is an unusually strong
specialized block inside such a contractor network. An outer enclosure
of upstream rays supplies necessary face rectangles; inconsistency of
their common rotor disk can then reject the slice without recovering an
independent face for every observation.

What is missing is the complete sound feedback path from a disk's surviving
region back into the upstream hardware box, and certified handling of
speed intervals rather than a single exact speed. A disk rejection at
one proposed speed does not reject a neighborhood of speeds. Failed
branch verification is unresolved unless an actual physical violation
is proved. These are implementation obligations, not assumptions that
may be omitted to get faster apparent contraction.

## 3. Corner interval Taylor cuts: global pruning without an inverse Jacobian

Primary source: Ignacio Araya, Gilles Trombettoni and Bertrand Neveu,
[A Contractor Based on Convex Interval Taylor](https://www.lirmm.fr/~trombetton/publis/xnewton_cpaior_2012.pdf),
CPAIOR 2012. The abstract, page 5's inequalities, Algorithms 1--2 on
pages 8--9, and the convergence caveat were inspected. Page 5 was rendered
to verify the lower/upper derivative endpoints obscured in plain text.

For `f(x)<=0`, take a corner `v` of a box `B`. Enclose every partial
derivative on `B` by `[li,ui]`. Define an affine lower bound

    L_v(x)=f(v)+sum_i ai*(xi-vi),

using `ai=li` when `vi` is that coordinate's lower endpoint and `ai=ui`
when it is the upper endpoint. Each displacement has a known sign, so
`L_v(x)<=f(x)` on the whole box. Thus `L_v(x)<=0` is a necessary linear
inequality for every feasible point. Outward error in evaluating `f(v)`
must be put into the bound in the correct direction.

The paper combines cuts from two opposite corners for each constraint,
contracts coordinate bounds using LP minima/maxima, and iterates this
with a constraint-propagation contractor. It can handle rectangular
systems and inequalities without a nonsingular square Jacobian or a
known inverse basin. The paper explicitly requires verified LP
postprocessing: ordinary floating-point LP success is not a certificate.
It also notes that this endpoint form loses the quadratic local
convergence of midpoint Newton, suggesting a switch near a basin.

**Mapping to this repository.** Apply these cuts to short, regular reverse
prism equations and shared-hardware residual combinations. The current
reverse-ray saddle theorem does not obstruct valid affine lower cuts;
it obstructs pretending the reverse relation itself is convex. Reuse
the existing exact/rational dual acceptance path rather than trusting
an LP status. Keep the four geometry/source coordinates affine jointly
as already proved. Do not introduce a second dense lifted LP simply to
recreate the failed weak moment/LP relaxations documented on September 16.

The expected gain is sharper propagation on physical hardware cells
before branching. No theorem says the two-corner cuts remain sharp on
the broad full18 prior. Their utility must be measured against the
existing exact block constraints and coefficient correlations.

## 4. Recent correlated wrappers: useful later, with explicit rank gates

Two further original author manuscripts were inspected:

- Luc Jaulin,
  [Asymptotically minimal interval contractors based on the centered form](https://webperso.ensta.fr/Jaulin/paper_centeredActa.pdf),
  2024 author manuscript. It combines centered forms with Gauss--Jordan
  band diagonalization and gives asymptotic minimality near regular,
  narrow boxes. Its full-rank/narrow-box premises do not supply blind
  entry into those boxes and do not cover inactive-prism rank loss.
- Luc Jaulin,
  [A new wrapper for a reliable resolution of underdetermined nonlinear equations](https://webperso.ensta.fr/Jaulin/paper_gutter_ijar.pdf),
  author manuscript dated July 24, 2026. A "gutter" stores a box together
  with an affine solution plane and an inflation radius, preserving local
  correlations that a plain box discards. Proposition 1 is the sound
  centered-form implication

      f(x)=0, x in B => A*x in A*c-f(c)+(A-J(B))*(B-c),

  where `A=J(c)`. This implication itself does not need an inverse; tighter
  geometric distance/projection constructions require the stated matrix
  invertibility and error controls. The manuscript's small-box/full-rank
  discussion is essential. Its Definition 1 writes a strict distance
  `<rho` while later using `rho=0` for a flat: an implementation must
  explicitly resolve this boundary convention, for example with a closed
  `<=rho` enclosure. The rendered definition page was checked.

These wrappers are candidates for preserving a correlated weak hardware
fiber once localized. The existing problem is overdetermined in its
physical parameters; converting it into an underdetermined system by
adding one error variable per observation does not by itself deliver a
low-dimensional or sharp gutter. A huge identity block in those error
variables can make a rank condition trivial while leaving physical
confinement unsolved. This is a later representation experiment, not the
first implementation priority.

## 5. Concrete next implementation, and a strict success test

1. Define a sound contractor network for the existing exact reduced
   graph: physical branch guards; regular reverse prism relations;
   source/geometry affine fiber; shared rotor disk at exact fixed speed;
   equality of each shared physical quantity across both axes and times.
   Cache dependency information so unchanged blocks are not reevaluated.
2. Before any broad global run, add nonoptical adversarial controls proving
   that shared quantities cannot vary independently by sample. Include
   zero wedges, collisions, interval boundary roots, signed propagation
   and open strict branch limits. The root disk audit already supplies
   59,049 independent rational halfplane/disk checks.
3. Add CID slices on a small number of shared hardware coordinates. Rank
   the candidates by actual contraction gain and the dependencies of a
   short infeasibility certificate; do not force equal effort across all
   coordinates. A two/three-row disk certificate identifies a small set
   of sample constraints worth tightening together.
4. Add opposite-corner derivative cuts only where the exact block
   network stalls. Verify all accepted LP bounds. Return unresolved
   cells whenever arithmetic or strict-domain checks remain inconclusive.
5. Use midpoint/local validated inversion once the data-derived cell is
   inside its proved basin. A successful local step must still fit all
   400 observed coordinates with deterministic discrepancy bounds and
   return all eighteen native parameters.

The initial implementation gate is a genuine compatible-set contraction
on an entire cell, with proof that no compatible physical point was
removed. Shrinking a relaxation variable without tightening shared
hardware is insufficient. Ultimately the user requires a valid full18
explanation, including at least fifteen-degree transmitted configurations;
neither a sound contractor API, a research bibliography, nor another
theorem that exhaustive subdivision converges completes that requirement.

## 6. Reproducibility of this research pass

The verified primary manuscripts, temporary extracted text and rendered
pages are under `tmp/pdfs/global_inversion_2026_09_27/`. The source URLs,
PDF hashes, page counts and acquisition outcomes are recorded there in
`sources.json`. The arXiv HTML text inspected is saved by root under
`experiments/results/universal_attack_2026_09_27/research/`.

The four-corner product control is source-bound in
`experiments/results/constructive_turbo_2026_09_27/isa_dependency_floor.json`.
It evaluates only rational scalar polynomials and interval cells. It
does not constitute an ISA implementation or an optical benchmark.

## 7. Independent audit of the concurrent sparse-cover component

The separately developed `risley_lattice/correlative_cover.py` was audited
without using its edge-count running-intersection criterion. The audit
reconstructed every constraint support directly from exact nonzero
polynomial monomials, matched the saved graph names and constraint
labels, checked the parent forest by union-find, and traversed the
induced bag subtree for each variable. It also verified that the saved
compressed bags are maximal and every declared local ball uses exactly
its bag's coordinates.

All saved one-, ten-, and two-hundred-sample covers pass. The largest
case has 17,243 variables, 27,424 polynomial constraints and 12,014
maximal bags, with largest bag size 39. Its largest order-two moment
matrix has size 820, while the sum of full dense matrix entry counts is
368,544,117. These are structural sizes, not a measured SDP runtime or
memory allocation. The ten-sample greedy cover has a larger maximum
bag, 50; no uniform or monotone treewidth bound is claimed.

All exact rational coordinate bounds have positive width. Therefore
normalizing each coordinate to `[-1,1]` is well defined, and the proposed
bag inequality `|bag|-sum(z_i^2)>=0` is redundant. Such balls still have
to be added to an implemented hierarchy; a descriptor is not a solved
relaxation or an exact dual certificate. Unary observation inequalities
fit an existing bag, as does any polynomial exclusion condition using
only the retained eighteen transformed physical coordinates. Replacing
an equality by two inequalities changes no support.

The code control additionally checks all 1,024 labelled simple graphs
on five variables, with and without a three-variable retained core,
before and after compression. Every one of the nine rooted trees on
the triangle's three pairwise-edge bags fails the independent
running-intersection check, as required. The audit is
`experiments/inverse_graph_correlative_audit_2026_09_27.py`, with report
`experiments/results/constructive_turbo_2026_09_27/inverse_graph_correlative_audit.json`.
No optical record or forward evaluation is used. This closes the graph
component's quality check; it does not establish finite-order sparse-SOS
exactness or practical global inversion.
