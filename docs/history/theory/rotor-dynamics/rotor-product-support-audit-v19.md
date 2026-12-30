> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROTOR_PRODUCT_SUPPORT_INDEPENDENT_AUDIT_V19_2026_09_27.md)

# Independent audit of the common-product rotor support

September 27, 2026. Reviewed the v19 module
`rotor_product_support_v19_2026_09_27.py`, its proof note and author controls.
No correctness defect was found. New independent files only; frozen v1–v18
and living research logs are unchanged. The original-source numerical APIs
were inspected but never executed. All numerical examples below are generic.

## Exact product geometry

For \(0<d_-\le d\le d_+\) and \(0\le\ell_j\le a_j\le u_j\), the
map \((d,a)\mapsto(d,r)\), \(r_j=da_j\), has exactly the image

\[
 d_-\le d\le d_+,\qquad \ell_jd\le r_j\le u_jd.
\]

The reverse inclusion follows from \(a_j=r_j/d\); positivity of the common
distance is essential. The image is a bounded convex polytope, even though
the original coordinate transformation uses products. Multilinear
interpolation gives a convex combination of the sixteen primitive box
corner images. Every one of those images belongs to the polytope, proving
equality with their convex hull. Degenerate intervals give repeated corners,
which are retained.

The independent control uses a different construction: it enumerates every
full-rank four-constraint active set among the eight defining halfspaces,
solves each system in exact rational arithmetic, and retains its feasible
vertices. This recovers the author's sixteen points for asymmetric intervals
and the correct smaller vertex set in a degenerate case. For 125 additional
signed coefficient triples it compares the vertex maximum with a separate
sign-selected amplitude formula and both possible common distance endpoints.

For any fixed rotor argument the support is linear in the products. A finite
maximum commutes with the supremum over the shared rotor set. Consequently
all sixteen whole-rotor corner upper bounds suffice. They are not independent
boxes for the three products. A negative combined coefficient can make the
smaller common distance decisive. The compiler retains complete corners
rather than assuming that the largest distance always maximizes support.

The independent constant-coefficient fixture uses \((-7,3,2)\), common
distance \([2,5]\), and amplitude intervals \([1,2],[2,3],[0,1]\).
Its exact common-product maximum is 20, whereas independent product intervals
give 41. With right side 26 and squared noise supports 4 and 9, the strict
gap is 6 against noise 5. Right side 25 gives equality and is retained.
This example is unrelated to the optical prior and asserts no physical
realizability.

## Signed support, baselines and sectors

For fixed row weights, each axis separately must have exactly zero total
weight. A total zero formed by opposite nonzero masses on different axes
does not cancel the two different physical baselines. The compiler checks
both masses independently.

In a declared closed sector, write \(A_j=\epsilon_j a_j\), \(a_j\ge0\).
Because \(r_j=da_j\ge0\), positive homogeneity gives

\[
 \sum_{k,a}\max(L_j\lambda_{ka}A_ju_{kaj}d,
                U_j\lambda_{ka}A_ju_{kaj}d)
 =r_j\sum_{k,a}\max(L_j\epsilon_j\lambda_{ka}u_{kaj},
                    U_j\epsilon_j\lambda_{ka}u_{kaj}).
\]

This uses no sign assumption on a rotor component or row weight and no
division by an amplitude. The physical gain constants are those of the
separate v19 reverse-flattening staircase theorem, with the stronger terminal
floor only for directly output-qualified rows. They are not bounds for an
arbitrary mixed-candidate fifteen-degree path.

Intersecting tangent boxes with three closed signs is exact. A negative
sector maps \([t_-,t_+]\) to \([-t_+,-t_-]\) after restriction; the result is
a nonnegative increasing interval. The map
\(t\mapsto t/\sqrt{1+t^2}\) is strictly increasing there, with derivative
\((1+t^2)^{-3/2}>0\). Its endpoint expressions retain the nonnegative square
root branch. An empty sign intersection returns no usable program.

Zero belongs to both signs. The independent free-box check covers all 27
points with coordinates in \(\{-1,0,1\}\) and verifies exactly
\(2^{\#\text{zero coordinates}}\) closed-sector memberships. A certificate
for one sector cannot exclude its complement. A box crossing signs requires
all its nonempty sector intersections; the implemented API returns only an
individual sector verdict and explicitly refuses a whole-candidate-box claim.

## Independent source association

The source test uses a sparse three-sample selection on both axes, unequal
signed weights, a negative first-wedge interval, an exactly zero second
wedge, a crossing third wedge, narrowed distance and an extra candidate
equality. No optical values or target values are assigned.

The compiler authenticates the complete original graph through the frozen
v18 flat-reference carrier. All eighteen chart inputs and the carrier's
complete original/substituted value-domain prefix remain in the DAG. Each
selected coefficient and corner has ancestors only among
\((h_1,h_2,h_3,p_1,p_2,p_3)\). An exactly zero amplitude can remove its rotor
ancestors from a particular selected corner, without removing those inputs
from the original candidate domain. This is an exact dependency reduction
of this necessary support expression, not a six-dimensional equivalent model
of the full inverse problem.

The independent control reconstructs each selected coefficient through the
complex Cayley identity

\[
 z_k=\frac{(1+ip)^2}{1+p^2}
     \left(\frac{(1+ih)^2}{1+h^2}\right)^k.
\]

Real and imaginary parts give the correctly oriented original axis factors.
Their exact unit identities justify the component clamps. This free symbolic
derivation is compared with all three compiled coefficient expressions,
preserving each selected time, axis, sign, weight and physical prism. The
six amplitude endpoint expressions are independently checked by their exact
squared identity and nonnegative branch. No trigonometric or numerical
physical-rotor value is evaluated.

Replay rejects changed caller weights, sector, narrowed input cell, sparse
row request, clock, canonical equation, output association and native glass
prior. It also rejects omitted corners, modified endpoint nodes, fabricated
scope and Boolean/integer aliases. Empty sectors and resource limits have
no partially usable program.

## Future numerical gate and proof limits

The actual numerical call chain was reviewed statically:

1. Reconstruct the same source program against caller-owned weights, sector,
   input cell and selected rows.
2. Require exactly the selected target keys and nonnegative per-axis RMS
   allowances; verify the same sector's exact fifteen-degree tangent bounds
   and original-output qualification using \(\sqrt N\eta_a\).
3. Form the data pairing and both original-axis squared noise supports.
4. Enclose every canonical corner over the same covered sector box, retain
   all original operation domains, and apply a strict two-radical comparison.
5. Recheck the original source fingerprint before reporting the sector result.

Qualification concerns every compatible physical candidate in that sector.
It does not certify physical membership or all original constraints at every
arbitrary box point. Additional coupled source constraints restrict the
product relaxation and remain obligations. The numerical source API has not
been run; no practical optical enclosure or exclusion is established.

The independent generic tests also preserve a canceled reciprocal singularity,
separate nonzero axis budgets and strict boundary roots. Node, operation and
rational-bit exhaustion remain unresolved. The report binds the final author
module, note, control/report and reused sources. Existing T5 rotor tests,
common-product cones and prior duals are credited in the author note; this
audit does not promote the specialization to a first rotor-only method,
blind full18 reconstruction or a runtime guarantee.
