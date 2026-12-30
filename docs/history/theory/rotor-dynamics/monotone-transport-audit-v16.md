> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/MONOTONE_TRANSPORT_INDEPENDENT_AUDIT_V16_2026_09_27.md)

# Independent audit of the finite response/flow relaxation

The exact finite interpolation theorem, directed closure and RMS dual were
read independently. The min-of-support-cones construction follows directly
from subadditivity, including negative directed costs. For a general Lipschitz
function whose weak gradient lies in K, the all-points support inequality
follows by mollification on the segment neighborhood and continuity; this
justifies necessity without assuming differentiability on a particular
exceptional line. The optical specialization is smooth on its seven-degree
box, so ordinary segment integration suffices there.

For arbitrary edge bounds, shortest paths have the stated orientation:
z_i-z_j<=C_ij. The constructed potential min_j(h_j+D_ij) satisfies all edges
by the directed triangle inequality. Negative cycles imply infeasibility.
Complete exact feature-cloud costs already obey the triangle inequality,
so closure cannot add noiseless information to that exact relaxation.

The RMS certificate first sums edges into a divergence. A single charge
sqrt(N)*eta*||lambda||2 applies to distinct selected rows of ONE axis, with
N the original count. Positive gap and strict squared comparison preserve
boundary equality. The converse for a nonempty finite potential polyhedron
follows from the Euclidean projection normal cone: active edge normals
represent y-z*, giving the separating flow. This proves completeness only
for the finite relaxation, not for any optical parameter family.

Independent controls enumerate729 sparse three-row integral edge systems
and compare with all27 integral interval potentials. Rounding a real feasible
potential down preserves integer difference constraints, so this is an exact
independent comparison. A distinct two-dimensional cloud is checked against
all slope-box vertices and18 coordinate increments of its extension.
A four-row repeated-feature example independently checks KKT-normal RMS
equality and strict exclusion, with no optimizer. Further controls verify
intermediate-error cancellation, negative paths, sample-count binding,
positive flow scaling, corruption refusal and resource exhaustion.

No optical coordinates, observations, rotor values or expressions are
instantiated. All source and physical-realizability premises remain false.
The old ordering, finite-lag cone and functional-noise predecessors are
explicitly credited by the author note. No unresolved publication theorem
is relied on: McShane metadata is labeled as metadata and the used asymmetric
claims have complete direct proofs.
