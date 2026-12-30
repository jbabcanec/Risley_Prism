> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GEOMETRY_MINOR_SUM_INDEPENDENT_AUDIT_V26_2026_09_27.md)

# Independent audit of the finite geometry-minor sum

This v26 audit reads the author proof and reconstructs its determinant
identity independently. Numerical controls use unrelated rational matrices
and abstract expression DAGs. Actual equation sources are compiled only;
all numerical optical, observation, witness and DAG entrypoints are blocked.

For each axis, eliminating its common source column gives the geometry
Schur block as a sum of weighted outer products of same-axis edge vectors.
The two-dimensional Cauchy–Binet identity then sums over unordered pairs
of distinct edges. For cross-axis pairs the source masses cancel, leaving
the factor lambda_x^2 lambda_y^2. For same-axis pairs the factor is
(S_other/S_axis) lambda_axis^4. The proposed lower/upper mass bounds
therefore give valid constant lower coefficients. Every omitted term is
nonnegative. Reversing an edge or exchanging two edges changes at most
the minor sign; canonical duplicate rejection is essential to avoid
counting one determinant term twice.

All six guards are required. The positive sum lower bound proves a
positive determinant of an independently known Gram matrix; the trace
bound then gives its scaled-coordinate floor 27 delta/T^3. This step
uses Gram semidefiniteness and would be false for arbitrary symmetric
matrices. Positive weights and scales, and both positive source masses,
are genuine hypotheses. Failure of this four-column interface is neither
physical infeasibility nor loss of the existing lower-rank branches.

The distinct whole-cell fixture in this audit uses two free symbols,
q in [-1,1] and w in [-1/2,1/2], with a shared radical k=sqrt(1+w^2).
The two axes have geometry terminal columns (q+1)k and (q-1)k,
common source columns k, and middle geometry column k. Each individual
selected minor vanishes at one endpoint. Nevertheless the compiled
four-term lower expression is exactly

    (3/16) k^8 (q^2+1).

Collecting the entire expression proves a floor that separate square
enclosures miss. This is an abstract coefficient family, not a ray,
rotor sequence, optical parameter instance or observation. A second
fixture multiplies both terminal columns by q and retains its interior
rank loss. Independent dense rational matrices reconstruct all edge
pairs, the full determinant identity, selected lower sums and every
principal minor of the claimed Gram-floor difference.

The audit also checks unequal weights/scales, sparse pair selection,
orientation canonicalization, duplicate aliases, false mass/trace/sum
proposals, typed certificate tampering, complete source-domain retention,
collection fallback and resource refusal. The separate symbolic source
fixture uses five original samples and eight sparse rows, with both axis
choices and data-conditioned agreement premises. It verifies source,
clock, coordinate, row, prefix and native-restriction replay without
evaluating any of those expressions.

No mathematical or implementation defect was found. The new carrier
closes the fixed-axis/orientation representation gap of the v25 carrier.
It does not itself establish the return, amplitude, timing, transmission
or extension-agreement premises needed to apply the analytic optical
theorem. No actual optical Gram floor, full18 rank, observed-data
exclusion, physical existence or recovery is certified by these controls.
The companion report binds the final author proof, implementation and
report, as well as the frozen arithmetic and source compiler used here.
