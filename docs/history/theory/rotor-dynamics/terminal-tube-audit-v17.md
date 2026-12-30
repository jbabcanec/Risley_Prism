> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_TUBE_INDEPENDENT_AUDIT_V17_2026_09_27.md)

# Independent review of the v17 terminal tube

The mathematical and source review found no correctness defect. The result is
a whole-shared-box certificate for the explicitly declared **generic tube
graph**. Its physical range, slope, projection and complete candidate-coverage
premises are not verified by this module, and its optical exclusion flags
correctly remain false. No author or frozen files were changed. Every
expression evaluated for this review was a free generic construction.

## Mathematical checks

Projection onto the closure of the actual restricted scalar image gives
\(|F-y|\ge\delta+m|s-c|\). The equality of the two scalar distances depends
on projecting onto the actual image interval, not an arbitrary enclosing
interval. An unattained image endpoint permits a unique limiting inverse
because the inverse is Lipschitz; it does not create a physical endpoint
root. The code distinguishes an open endpoint merely touching the working
band from an included singleton. The working-band helper correctly uses
\(\sqrt N\eta\) with original \(N\), preserving its sign before squaring.

After discarding a nonnegative cross term, the weighted square completion is

\[
 w(s-c)^2-2v(s-c)+v^2/w=(w(s-c)-v)^2/w\ge0.
\]

Thus the signs \(-2vc\), \(-v^2/(\gamma m^2)\), and the disk penalty
\(-2R\|\sum_kR(-k\omega)v_k\|\) are correct. A zero axis multiplier
requires a zero dual on that axis. The remaining weighted budget is exactly
\(N(\gamma_x\eta_x^2+\gamma_y\eta_y^2)\), not a collection of independently
inflated row budgets. Repeated axis/sample rows are rejected.

Adding fixed multiples of declared zero equations is an equality only on
their constrained graph. Enclosing the augmented expression on the entire
box therefore bounds the original functional on every graph point. It does
not verify that the graph represents every physical inverse branch. The
source and replay preserve that distinction. The note's affine graph relation
follows directly from the integral mean-value formula; it assumes no inverse
Jacobian, no root at the anchor and no square system.

The rational rotor support has the correct rotation convention. Independently,
\(v_i^TR(-(j-i)\omega)v_j\) has sine coefficient
\(v_{ix}v_{jy}-v_{iy}v_{jx}\), agreeing with the reused Bernstein engine.
All finite speed values in the supplied closed interval and the entire disk
are retained. The disk relaxes phase and signed-amplitude restrictions and
includes the zero wedge. A weak support or a strict energy equality remains
unresolved. A degree cap uses the established complete support fallback.

## Source review and distinct controls

The compiler retains the entire original DAG prefix, including domains of
unused or canceled reciprocals and roots. It encloses both the complete
grouped expression and its exactly collected equivalent, selecting the
stronger lower bound. Collection failure leaves the complete grouped
alternative; other domain/resource failure emits no exclusion. Distances
must be nonnegative on the whole supplied box. Constant slope positivity is
checked, while its physical meaning remains a hypothesis. Replay rebuilds
actual source expressions, boxes, row/equality associations, multipliers,
radius, speed interval and noise data; typed hashing blocks Boolean/integer
certificate substitutions.

The independent fixture differs from the author's three-row example. With
\(q\in[-1/2,1/2]\), let \(a=\sqrt{1+q^2}\), \(\delta=q^2+1/4\), and four
centers at two samples and both axes be

\[
 (a+1/2,\;2a-1/2,\;a-1/2,\;2a+1/2).
\]

Use dual \((-1,1,1,-1)\), axis multipliers \((2,3)\), slopes \((1,2)\),
and generic speed parameter \(h\in[-1/100,1/100]\). Exact collection gives

\[
 H(q)=10(q^2+1/4)^2+17/6\ge83/24.
\]

The independent norm identity is
\(\|v_0+R(-2\omega)v_2\|^2=32h^2/(1+h^2)^2\). The resulting lower bound
exceeds 3, while the original 200-sample weighted RMS budget at both
\(\eta=1/20\) is \(5/2\). Independent exact disk/nuisance probes confirm
the complete tube energy dominates the certificate. Promoting the centers to
independent inputs loses the exclusion; adding their actual graph equations
with multipliers \(2v\) restores it without solving any center root.

A separate generic three-time vector fixture has nonzero pair determinants
and tests the rotation sign by direct rational repeated rotations, rather
than reusing the Bernstein polynomial recurrence. Additional checks cover
open/closed intersections, exact boundaries, zero radius, unused singular
domains, caps, changed sources and corrupt certificates. The report binds
the final author module, note, control and author report.

The proof remains threshold-conditioned: points outside the working band
already violate the declared compatibility threshold, but the displayed tube
formula is not an unconditional original-output residual lower bound there.
The current implementation does not verify an actual whole-optical-cell
projection graph, integrate into the frozen cover driver, or demonstrate
full18 confinement.
