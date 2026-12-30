> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROTOR_DISK_CERTIFICATES_2026_09_27.md)

# Exact fixed-speed rotor feasibility with short witnesses

This is one component of the full18 attack. It does not recover upstream
hardware or establish full18 recovery. It operates on supplied normal
rectangles, not directly on screen coordinates. The dependency on the fifteen
upstream arguments in `T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md` remains.

## Problem and algorithm

At one fixed terminal speed and wedge sign, the terminal normal constraints
have the form

    P = {z in R^2: a_i dot z <= b_i for i=1,...,m},
    Z = P intersect {z: ||z||_2^2 <= r2}.

There are four halfplanes per sample plus two phase-sector halfplanes. The
sector is the intersection `|y| <= t*sign*x`, with `t>0`. Its sign condition
is implied, including the origin. At 200 samples there are 802 rows.

For rational rows and rational nonnegative r2, an exact incremental
closest-point algorithm decides Z without a floating LP or a tolerance:

1. The closest point to zero before adding constraints is zero.
2. If the current closest point satisfies the new row, it stays optimal.
3. Otherwise the new optimum, if one exists, is on the new boundary line.
   Parameterize that line as its perpendicular foot plus a scalar multiple
   of its tangent. Each earlier row supplies one upper or lower bound on
   that scalar, or a constant constraint. Intersect the scalar intervals.
4. Empty intersection gives an exclusion certificate. Otherwise clip zero
   to the allowed scalar interval to obtain the new closest point.
5. Compare the final squared norm with r2, retaining equality as feasible.

Why step 3 holds: if a new optimum were strictly inside the new halfplane,
the segment toward the old closest point would initially remain feasible
and would strictly reduce the squared norm. The old point is excluded by
the new row. If the boundary line has no old feasible point, the same
segment argument shows that the new halfplane has no old feasible point.
Consequently the algorithm handles unbounded polygons, degeneracy and
lower-dimensional intersections without a general-position assumption.

At most m boundary restrictions inspect at most m earlier rows, giving
O(m^2) rational operations. This is an arithmetic-operation bound, not a
uniform bit-complexity or optical-solver runtime bound. Rational denominators
can grow with the number of rotor steps.

## Independently checked certificates

The verifier needs only the original rows and the returned witness:

* A feasible point z satisfies every row and `z dot z <= r2` exactly.
* A halfplane exclusion supplies nonnegative multipliers on at most three
  rows with `sum lambda_i*a_i = 0` and `sum lambda_i*b_i < 0`.
* A disk exclusion supplies nonnegative multipliers on at most two rows.
  Put `v=sum lambda_i*a_i`, `c=sum lambda_i*b_i`. Require
  `c<0` and `c^2 > r2*(v dot v)`. Every point in the disk has
  `v dot z >= -sqrt(r2)*||v|| > c`, contradicting the combined row.

The last certificate follows from the closest-point optimality conditions.
At a nonzero closest point p, one or two active normals admit nonnegative
weights with `v=-p` and `c=-||p||^2`. In two dimensions these weights are
found by solving a one- or two-row rational system. The generator verifies
these identities and then calls the independent witness checker. The
checker does not rerun optimization or trust the reported active set.

For a failed boundary interval, two contradictory scalar bounds plus the
new boundary give a three-row Farkas witness. A contradictory parallel row
needs only that row and the new row. A zero-normal negative-right-side row
is itself a one-row contradiction. No exclusion follows from numerical
failure, timeout or an unverified solver status.

## Exact rotor pullback and scope

With h=tan(omega/2), the one-step rotation is exactly

    c=(1-h^2)/(1+h^2), s=2*h/(1+h^2).

Repeated rational complex multiplication supplies every sample rotation.
Pulling each normal rectangle back by that rotation preserves the full
common initial normal. Zero wedge and zero speed are retained. Both signs
are solved separately; a zero normal retains its unknown phase and speed
fiber rather than turning them into recovered values.

The exact native phase cap tan(18 degrees), native squared amplitude cap,
and normal-rectangle endpoints need not be rational. The implemented
`solve_disk` intentionally accepts only rational coefficients. The same
proof applies over an exact ordered algebraic field, but this file does
not claim an implemented algebraic-number oracle. Rational outer bounds
can prove exclusion; rational inner bounds with a verified point can prove
existence for the original problem. An ambiguous enclosure must be refined
or retained as unresolved. Merely substituting a rational cap changes the
problem, and is not allowed as an optical guarantee.

`rational_rotor_rows` has explicit rational cap arguments. Its controls use
declared synthetic normal constraints. They do not approximate the native
prior or report optical recovery. Continuous-speed projection requires the
separate finite-event argument; one checked speed is not global coverage.

## Evidence

Implementation: `risley_lattice/rotor_disk_feasibility.py`.
Reproduction: `python experiments/rotor_disk_feasibility_control_2026_09_27.py`.
Reports: `experiments/results/universal_attack_2026_09_27/rotor_disk_control.json`
and self-contained rational rows/witnesses in `rotor_disk_witnesses.json`.

Controls include 800 deterministic rational coefficient systems compared
with an independent exhaustive active-face enumeration, permuted degenerate
fixtures, zero-radius and tangent cases, invalid-certificate rejection,
and 200 synthetic common-normal rectangles. The 802-row feasible example
required 13,932 row checks and 44 boundary updates; two inconsistent
alternatives yielded three-row exclusions. These are coefficient/rotor
controls, with zero optical evaluations and no archive trials.

The mathematical advance sought next is continuous-speed elimination and
its use over the full coupled upstream domain. This fixed-speed checker
does not close that domain or the full18 goal.
