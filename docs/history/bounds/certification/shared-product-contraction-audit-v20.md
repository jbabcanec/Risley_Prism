> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_PRODUCT_CONTRACTION_INDEPENDENT_AUDIT_V20_2026_09_27.md)

# Independent review of the shared-product contractor

September 27, 2026. The audit concerns the new v20 generic kernel and proof.
All executed examples are unrelated exact rational product problems. No
optical state, rotor, observation, DAG or derivative is numerically evaluated;
no frozen file is modified. No correctness defect was found.

For any nonnegative inequality multiplier mu, the upper objective bound is
mu*b plus the support of c-A^T*mu on the original common-product polytope.
The lower bound uses -mu*b and the lower support of c+A^T*mu. The code uses
these respective signs and all sixteen vertices, including repeated vertices
for singleton coordinates. It does not replace the residual by independent
copies of distance. The coordinate-box checker is a weaker independent
consistency check, not the accepted sharp correction.

The distinct independent fixture has fixed amplitude ratios(2/3,0,1/4),
distance in[2,8], and cuts r1>=2,r3<=5/4. Its exact feasible line is
(d,2d/3,0,d/4), d in[3,5]. Exact rational witnesses recover all coordinate
endpoints. The proposal path rounds a multiplier8/3 to a dyadic rational;
its residual-corrected r1 upper is10/3+2^-42. This safely retains the exact
line. An initial audit expectation of equality was corrected to account for
that documented rounding; no author code change was needed.
Thirty-two signed-objective/poor-dual comparisons verify both bound directions
against the exact line extrema. A different pair r1<=2,r3>=1 has no common
distance: multipliers(3,8) give residual -3r1+8r3, identically zero on the
product domain, and a strict zero-objective upper -2. Independent coordinate
correction gives10. The touching boundary r3>=3/4 instead admits d=3 and
correctly produces zero, not exclusion.

Every accepted coordinate bound refers to the same original problem. Their
intersection and the positive-distance ratio bounds are therefore sound.
Zero products, singleton amplitudes and distance singleton cases are retained.
The returned amplitude intervals are safe outer bounds, not exact optimization
of the ratios. Empty or unresolved results do not prove physical existence.

Untrusted optimizer status/objectives are ignored. A private LP copy prevents
proposal mutation from replacing the actual rows. Rounded/clipped nonnegative
multipliers remain valid because the exact residual is supported again.
Resource caps and missing proposals retain the original domain. Mathematical
replay checks the actual row ordering, common domain, objective requests,
multiplier witnesses, all vertices and declared settings; it does not attest
optimizer runtime or historical work. Typed hashing rejects Boolean aliases.

The noise helper combines original row weights before charging their support.
A distinct two-axis fixture cancels the entire second-axis weight vector while
retaining a first-axis difference. The resulting squared supports are(2/5,0),
and the four-bit outward root is11/16. The joint necessary cut is
r1+r3>=37/16. Each separate contrast charges both axes; their sum is weaker.
Original N, row IDs, sample/axis mapping, observed generic values and separate
RMS allowances must agree. Negative combination weights are refused.

The supplied support coefficients and cuts remain explicit unverified premises.
A source tag is descriptive metadata, not evidence that an optical cell has
the declared coefficients. Combining supports is valid on their common domain
of validity; the kernel does not establish that domain or source provenance.
All source, cut-necessity and actual-optical-exclusion flags remain false.
Applying these conclusions to a real candidate cell still requires fresh
source binding, valid whole-cell coefficient bounds and compatible original
noise/row assumptions. This audit does not execute that optical step.
