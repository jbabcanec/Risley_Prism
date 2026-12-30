> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROTOR_CELL_EXCLUSION_2026_09_27.md)

# Short rotor exclusions across continuous speed and upstream cells

September 27, 2026. Exact rational coefficients and synthetic normal controls;
no optical record, inverse trial or archive campaign was evaluated.

The fixed-speed checker now has a sound whole-cell extension. A certificate
using at most three original rows can exclude a continuous terminal-speed
interval together with every upstream parameter whose possible normals are
contained in the supplied rectangles. It also supplies a necessary linear
inequality on the rectangle right-hand sides, which can tighten shared
parameters when their dependence is retained. This is a sufficient exclusion
test, not an exact projection or an implementation of full18 inversion.

## Inputs and their optical obligation

For h=tan(omega/2) in a closed rational interval I, let

    n_i(h)=Rot(-k_i*omega)(c_i,s_i),
    n_i(h) dot z <= b_i(p),     ||z||^2 <= R^2.

The sample indices are nonnegative integers, and (c_i,s_i) need not be unit
vectors. Sector rows use k=0. Thus rational outer sector coefficients can
be included without introducing square roots to normalize their normals.
Use a rational upper bound r2>=R^2 and upper bounds u_i>=b_i(p) throughout
the entire upstream cell. A solution to the original problem must satisfy
the relaxed rows with u_i. Correlation lost in these upper bounds weakens
exclusion; it does not justify declaring an unresolved cell feasible.

The implementation does not derive these bounds from screen observations.
The guarded terminal inverse, all upstream variables, physical branches,
possible disjunctions, exact native angular endpoints and source/geometry
dependencies remain obligations of the caller. A bound verified only at
the midpoint of an upstream cell is insufficient. Finite h intervals must
stay on the intended half-angle branch; the native speed interval has no
pole. Both wedge signs must be retained unless one has been excluded.

## A uniform normal bound with common rotation removed

Choose nonnegative fixed multipliers lambda_i, with at least one positive.
Define g(h)=sum lambda_i n_i(h), and c=sum lambda_i u_i. A common rotation
does not change ||g||. For any reference sample index k0, put

    gbar(h)=sum lambda_i Rot(-(k_i-k0)*omega)(c_i,s_i).

Let h0 be the interval midpoint, w its halfwidth and m=min_{h in I}|h|.
Since d omega/dh=2/(1+h^2), each component of gbar has derivative bounded by

    L = 2/(1+m^2) * sum lambda_i |k_i-k0| (|c_i|+|s_i|).

The mean-value theorem gives component error e=L*w. Exact rational complex
arithmetic evaluates gbar(h0)=(vx,vy). Consequently, throughout I,

    ||g(h)||^2 <= U=(|vx|+e)^2+(|vy|+e)^2.

The implementation chooses a weighted median reference index, equivalently
an exact minimizer of the displayed sum over the support indices. A large
common sample number therefore costs nothing by itself. If every selected
row has the same index, e=0 and the combined norm bound is exact over any
finite h interval. Only differences of sample indices drive the speed cost.

## Exclusion and a reusable shared-parameter cut

Every compatible point satisfies

    g(h) dot z <= c,    g(h) dot z >= -sqrt(r2)*||g(h)||.

Therefore the exact rational comparisons

    c<0,    c^2>r2*U

exclude the entire speed/upstream cell. Equality is retained. A midpoint
Farkas witness has g(h0)=0 and c<0; a midpoint disk-separation witness has
c<0 and c^2>r2*||g(h0)||^2. Continuity supplies a sufficiently small speed
neighborhood for either strict certificate. This statement does not imply
a uniform neighborhood width, a finite global traversal by repeated local
certificates, or a practical all18 running-time bound.

The verifier reconstructs c and U from the original rows, interval and
multipliers. It does not trust reported margins, support geometry, optimizer
statuses or midpoint values. The midpoint generator uses the independently
audited exact disk checker, but verifier acceptance is separate from it.

For contraction instead of exclusion, choose a rational Gamma with
Gamma^2>=r2*U and Gamma>=0. Exact integer square-root rounding provides it.
The following necessary inequality is valid for every h in I:

    sum lambda_i b_i(p) >= -Gamma.

The row RHS need not be constants here. If b_i(p) are proved affine
functions of shared parameters, substitute those functions and retain
their exact cancellation. If they are represented by auxiliary graph
variables, the inequality is an additional shared-variable constraint.
It is not valid to substitute an unproved optical approximation.

## Executed controls and their limits

Implementation: `risley_lattice/rotor_cell_exclusion.py`.
Control: `python experiments/rotor_cell_control_2026_09_27.py`.
Source-bound results and self-contained witnesses:
`experiments/results/universal_attack_2026_09_27/rotor_cell_control.json`
and `rotor_cell_witnesses.json`.

* A pair at sample index199 excludes its entire stated half-tangent range
  [-100,100]; removing the common rotation makes the derivative cost zero.
  This is an algebra control, not the native speed prior.
* All802 rows of a200-sample synthetic normal problem are retained. Three-row
  certificates exclude the full wrong-speed interval [-.201,-.199], and the
  wrong-sign sector over [-.6,.6]. The cell containing the supplied compatible
  normal rotor remains unresolved, as required.
* A shared affine coefficient control has b0=b1=p-2 at indices20 and21.
  The necessary cut tightens p from [1,3] to a lower endpoint greater than
  1.98 throughout h in[-.01,.01]. Checking each row independently gives only
  p>=1. The exact feasible boundary p=2 is retained. This is a scalar
  coefficient control, not recovered glass or other optical hardware.
* Of100 deterministic rational coefficient cells,56 yield verified exclusions
  and44 remain unresolved. Another504 exact point checks supplement the
  whole-cell proof. Tangencies, zero radius, zero rows, corrupted witnesses,
  RHS widening and negative speed endpoints are covered.

This closes the fixed-speed-to-whole-cell certificate step. The material
remaining integration is to generate sharp outer normal rectangles across
unknown optical hardware and propagate the short cuts through those shared
dependencies. The full18 compatible reconstruction and15-degree inverse
guarantee remain open.
