> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_RELAXATION_COMPOSITION_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the composed optical relaxation

Date: 2026-09-27. Reviewer: inverse_graph agent.

**Verdict: pass for the stated symbolic preservation theorem.** I found no
correctness defect in `risley_lattice/optical_relaxation_2026_09_27.py` or
`paper/OPTICAL_RELAXATION_COMPOSITION_2026_09_27.md`. The construction keeps
the complete source problem, composes the necessary layers in the correct
order, and preserves the locality of bounds and corner inequalities.

The independent control is
`experiments/optical_relaxation_independent_audit_2026_09_27.py`. Its source-bound
report is
`experiments/results/constructive_turbo_2026_09_27/optical_relaxation_independent_audit.json`.
It passes **38 checks**. Optical evaluators, observation constructors, polynomial
point evaluation, polynomial contraction, and verified LP contraction entry
points are patched to raise throughout. None is called. This audit performs
only symbolic graph construction, exact comparison, and adversarial source/
certificate mutations.

## Preservation through the layers

Fix any solution of the recognized original graph inside its certified input
cell. The margin overlay checks the complete reference model, native priors,
declared outer bounds, and all original equations and guards. Its proved
inequalities and auxiliary enclosures contain that solution. The compiler also
checks the output name/index map, which the margin theorem itself does not need.

The margin overlay is correctly applied **before** any new variables are
introduced. This matters because its reference-source recognizer intentionally
requires the original variable list and bounds. The compiler installs the
resulting bounded cell on a copy of the source graph and retains the margin
inequalities there.

Lorentz supports are valid globally on their checked positive cone branches.
Each glass-root corner plane is valid on the complete rectangle used to
construct it. Those rectangles are taken from the already tightened graph and
remain bounds of every subsequent copy. Later layers only append necessary
equations and inequalities or introduce polynomially defined variables; they
do not restore broader incoming-direction or material bounds.

The shared-energy layer copies all preceding constraints and gives each new
energy variable its exact paired-axis sum of squares. Its interval bound
contains that value on the whole current cell. Its envelopes and ordered
cross-sample cuts follow from the shared material/amplitude theorem; no equality
of different sample energies is imposed. The output/geometry layer then copies
that full graph and defines its minors. Every derived equality and sign-free
geometry cone is necessary, including at zero determinant.

Inductively, the chosen original solution extends by its unique polynomial
auxiliary values to a solution of the returned graph. Conversely, every returned
solution projects to a point in the original source cell satisfying every
original constraint, because no source equation or guard was removed. This
proves the stated equality of projected real solution sets, conditional on the
supplied cell and source-graph semantics. It does not prove either set is nonempty
or that the source's closed outer model equals the original strict physical
model.

## Scope, replay, and failure paths

The compiler retains all eighteen physical coordinates and native prior
descriptors. It copies separately supplied constraints that are actually
present in the source graph. Constraints held outside that graph by a caller
remain an additional caller obligation; compilation cannot preserve an input
it was never given.

The source and extended graph fingerprints bind all coordinate names and
bounds, equations, inequalities, priors, output metadata, sample count and time
step. Verification recompiles from the actual source and requested selections.
Reported counts and proof flags are not authorities. The audit includes forged
graphs whose attacker also updates the reported extended fingerprint; replay
still rejects changed corner cuts, missing source guards, broadened local
material bounds, modified auxiliary bounds, missing priors, and altered output
metadata.

Child attachment checks **every** original coordinate against the complete
compilation cell. It then intersects the child's original-coordinate bounds
with the already tightened compiled bounds. It cannot accidentally broaden
the corner rectangles, restore an excluded auxiliary range, or transfer a
child-local cut to a larger hull. If the child contradicts a proved prior-wide
auxiliary bound, exclusion is justified by that empty intersection. Other scope
or replay failures remain unresolved.

Omitting cone ports omits necessary cuts while keeping the full source model.
Exceeding energy or geometry construction caps returns unresolved with no
replacement graph. Malformed selections, namespace collisions, invalid source
metadata, and source mutation during compilation likewise cannot yield a
replacement graph or a false exclusion. The caller must retain the original
problem on those paths. Successful compilation is not a solver fixed point,
an existence verdict, or completion of the inverse task.

## Independent evidence and limits

The two-sample independent control includes all three physical prisms, paired
energies in both sample orders, a cross-axis geometry pivot, local material and
incoming-direction rectangles, and an extra original shared-hardware obligation.
An independently assembled four-stage sequence matches the compiler's complete
exact graph fingerprint. The controls verify source retention, physical ranges,
original indices, quadratic degree, unique labels, scoped corner rectangles,
subcell attachment, broadening rejection on both relevant and unrelated
coordinates, construction caps, malicious self-hashed artifacts, and
mid-compilation source mutation.

The root's separate full-200-sample compilation is not rerun in this audit. The
preservation reasoning applies to any recognized finite sample count; this
small independent control checks the composition mechanisms without duplicating
the larger construction. Neither execution tests observed-data contraction or
optical reconstruction. The next mathematical/computational obligation remains
effective global confinement for the actual observation contract.
