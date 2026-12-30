> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REDUCED_ROTOR_PORTS_2026_09_27.md)

# Reduced graph ports and local rotor-cut feedback

September 27, 2026. This closes a symbolic integration interface: a whole
cell of the existing reduced polynomial graph supplies the necessary
rectangles, radius, speed interval and phase/sign sectors for
`rotor_cell_exclusion.py`. No separately computed terminal optical inverse
or fixed upstream hardware is required. Whether those rectangles become
sharp enough to solve full18 remains open.

Implementation: `risley_lattice/reduced_rotor_ports.py`.
Controls: `experiments/reduced_rotor_ports_control_2026_09_27.py`.
The graph is constructed symbolically; no observations, native optical
states, forward values, or contractor iterations on that graph are used.

## 1. What the graph actually stores

For physical prism index `i=0,1,2`, the first eighteen graph coordinates
include

    h_i = tan(pi*dt*N_i),   a_i = tan(alpha_i),
    p_i = tan(beta_i/2),    dt = 1/20,

where `alpha_i` is the signed wedge angle and `beta_i` the rotation phase
offset. Angles in these identities are radians. Native speed `N_i` is in
cycles per time unit. With `omega_i=2*atan(h_i)` and exact times
`t_k=k*dt`, the homogeneous rotor variables satisfy

    (U_i_k,W_i_k) = a_i (cos(k*omega_i+beta_i),
                         sin(k*omega_i+beta_i)).       (1)

These are TAN-wedge components. The effective sine-normal components
used by the scalar optical axes are

    (sin(phi_x),sin(phi_y)) = (U_i_k,W_i_k)/sqrt(1+a_i^2).

For example the graph's x-axis `Q` is `sqrt(1+W_i_k^2)` and
`tan(phi_x)=U_i_k/Q`. Confusing `(U,W)` with the normalized sine vector
would give the wrong disk radius. The generic rotor certificate kernel
does not require a unit-normal scale, so the adapter uses (1) directly.
This preserves the common homogeneous scale without introducing new
square-root bounds or an unknown per-sample normalization.

### Checked polynomial identities

The adapter locates variables by exact names and verifies the coefficients
of the necessary equalities, rather than trusting labels alone:

    h2_i=h_i^2,  p2_i=p_i^2,  a2_i=a_i^2,
    cstep_i*(1+h2_i)=1-h2_i,
    sstep_i*(1+h2_i)=2*h_i,
    cstep_i^2+sstep_i^2=1,
    U_i_0*(1+p2_i)=a_i*(1-p2_i),
    W_i_0*(1+p2_i)=2*a_i*p_i,
    U_i_k=cstep_i*U_i_(k-1)-sstep_i*W_i_(k-1),
    W_i_k=sstep_i*U_i_(k-1)+cstep_i*W_i_(k-1),
    U_i_k^2+W_i_k^2=a2_i.

Both denominators `1+h_i^2` and `1+p_i^2` are strictly positive over the
reals, including zero speed, phase and wedge. These equations imply (1)
without any optical ray evaluation. A changed/missing identity yields
an unresolved adapter result.

For the default terminal prism, `h3,a3,p3` have indices `2,5,8`.
The auxiliary amplitude square is named `a2_2`, and sample ports are
`U_2_k,W_2_k`. The adapter also accepts physical indices zero and one.
This selects a constraint block; it never sorts or permutes prisms.
In general the physical coordinate indices are `i,3+i,6+i`.

## 2. Whole-cell rectangle, radius and sector construction

The input is one finite exact-rational interval for every graph variable,
contained in the graph's declared rational outer bounds. A sound
contractor output box can be passed directly. The caller must establish
that this cell contains every candidate it intends to exclude; the
adapter does not authenticate bound provenance or make midpoint bounds
valid across a larger cell.

Every compatible graph point satisfies its supplied intervals for
`U_i_k,W_i_k`, so these pairs are already outward rotor rectangles.
No other physical coordinate needs to be fixed. Set

    r2 = min(upper(a2_i), max(lower(a_i)^2, upper(a_i)^2)).

The amplitude-square identity proves `||z||^2=a_i^2<=r2` for the common
initial rotor `z=(U_i_0,W_i_0)`. Using a disk drops a possible lower
amplitude bound; this is a sound outer relaxation for exclusion.

For phase bounds `[plo,phi]` inside `(-1,1)`, define the exact rationals

    tlo=2*plo/(1-plo^2),  thi=2*phi/(1-phi^2).

The half-angle chart has positive cosine, and the displayed function
is strictly increasing there. On wedge sign branch `epsilon` every
compatible initial rotor satisfies

    epsilon*(-thi,1) dot z <= 0,
    epsilon*(tlo,-1) dot z <= 0,
    (-epsilon,0) dot z <= 0.                         (2)

The last sign row is explicit: unlike a positive-width symmetric sector,
a zero-width phase sector alone would not imply the amplitude sign.
Both branches are retained whenever the wedge interval contains zero.
A strictly positive or strictly negative interval selects its matching
branch. At zero amplitude the origin satisfies both sectors, leaving
the speed and phase fiber unresolved.

Each sample rectangle adds four rows. If `U in [ul,uu]` and
`W in [wl,wu]`, the rows are

    (k,1,0,uu), (k,-1,0,-ul),
    (k,0,1,wu), (k,0,-1,-wl).

Here `(k,c,s,b)` means `Rot(-k*omega)(c,s) dot z<=b`, exactly the
root certificate kernel's convention. All sample indices are preserved.
The 200-sample graph gives 803 rows per retained sign: three sector/sign
rows and 800 rectangle rows.

An accepted whole-speed exclusion for **every retained sign branch**
rejects the source graph cell. One excluded branch is insufficient.
A failed or absent certificate remains unresolved. The original graph
and all its constraints remain in force; these rows are necessary outer
conditions, not a replacement optical model.

## 3. Scope checks: time, native priors, and physical branches

The adapter recognizes the `ReducedTransferGraph` encoding, checks
`dt=1/20`, and binds the eighteen physical names in their original order.
The speed interval passed to the root kernel is the graph's `h_i` interval
itself, since `omega_i=2*pi*dt*N_i` on the native non-pole branch.
It is not a speed interval in cycles per time unit.

The graph's exact sampling contract is `t_k=k/20`; it does not silently
claim equality with binary `np.arange` timestamps. A smaller symbolic
graph is a shorter prefix of that same grid, not a new `10/n_samples`
time step. Existing timestamp/discrepancy obligations for real records
remain unchanged.

The reduced builder uses the **native stored-binary glass endpoints**:
`Fraction(float(LO[i]))` and `Fraction(float(HI[i]))` for indices 9--11.
They are not the exact decimals `13/10` and `9/5`. The latter belong to
the separate generic `algebraic_graph.build_graph` contract. The adapter
verifies both the reduced graph's bound map and its declared glass priors
against the native values; a substituted decimal prior is refused.

Other rational angular bounds in the reduced graph are outer caps:
`|h_i|<=2/3`, `|a_i|<=1/3`, `|p_i|<=1/6`. For example the last cap
gives the outer phase-tangent sector `[-12/35,12/35]`. These rational
caps contain the corresponding native angular domain; they do not
replace its exact endpoints with narrower priors. The adapter makes no
new native-prior claim beyond the supplied graph's established outer
embedding, and does not change any bound.

Likewise, reduced-graph strict optical guards have already been relaxed
to closed guards. The rotor port identities are valid throughout that
outer graph, so exclusion remains necessary-condition reasoning. A
surviving port or graph box proves neither strict physical transmission
nor physical existence. All eighteen coordinates and continuous unknown
glass remain present. No small-wedge restriction is introduced.

## 4. Linear feedback from selected rotor supports

For a rectangle row, its left side is exactly a signed graph variable:

    Rot(-k*omega)(1,0) dot z = U_i_k,
    Rot(-k*omega)(0,1) dot z = W_i_k.

Therefore the row RHS can be retained symbolically as `+U,-U,+W,-W`,
rather than replaced permanently by a box endpoint. Sector/sign rows
have RHS zero. With nonnegative selected weights, the root module proves
`Gamma>=sqrt(r2)*||sum lambda_j*n_j(h)||` uniformly over the source
speed interval. Every compatible graph point then satisfies

    sum lambda_j*rhs_j(graph_variables)+Gamma >= 0.   (3)

`make_reduced_rotor_cut` returns exactly this linear `Constraint`, its
source cell and variable-name binding, and the reconstructed norm proof.
The shared dependence is explicit in the variable indices. This feeds a
necessary cut back into the graph network without identifying upstream
hardware or deriving another optical inverse.

A positive weight on **any sector/sign row** makes (3) local to that
wedge-sign branch. A cut using only rectangle rows is sign-independent.
All cuts remain local to the speed/radius/phase cell used to construct
them; changing those bounds can invalidate `Gamma` or a sector row.

To attach a cut, `rotor_cut_constraint_for_cell(graph,target_box,cut)`:

1. binds exact graph names, sample count and sampling step;
2. reconstructs the rotor identities, rows, norm bound and polynomial
   from the source cell and selected weights, ignoring any reported
   polynomial or proof field;
3. checks containment of every target interval in the source cell;
4. checks a nonnegative/nonpositive wedge interval if a sign is required.

It returns the reconstructed constraint only after those checks, and
otherwise returns `None`, meaning unresolved. This conservative all-cell
scope check includes every coordinate that established the radius and
phase bounds. A caller must discard the local constraint if it later
broadens the cell. Matching rotor identities suffice for this necessary
cut; this does not certify unrelated optical equations as a complete
physical-model equivalence proof.

## 5. Controls and remaining limit

The source-bound report is
`experiments/results/universal_attack_2026_09_27/reduced_rotor_ports_control.json`.
It covers all three physical prism selections, native binary glass
endpoints, exact time/index mapping, missing or malformed ports,
changed recurrence coefficients, changed phase chart, and physical-order
mutation. Twenty-seven exact rational assignments to the rotor subgraph
cover both signs, zero speed, zero phase and zero amplitude. These are
synthetic polynomial-port checks, not evaluated optical states.

An inconsistent pair of synthetic rotor rectangles is rejected over
the entire half-tangent interval `[-1/1000,1/1000]` for both wedge signs.
The zero rotor remains unresolved across the full broad speed and phase
cell. The full 200-sample graph is constructed and all ports retained.

The feedback control selects `+U_2_0` and `-U_2_1` and obtains
`U_2_0-U_2_1+Gamma>=0`, with exact positive `Gamma<1/1000` on its
declared source cell. Speed, phase, wedge and amplitude-square scope
widening is refused; sector cuts require their sign; corrupted reported
cut coefficients are ignored and the correct cut is rebuilt. No
contractor is executed on the actual optical graph.

This establishes a direct and sound interface in both directions.
The remaining issue is quantitative: broad graph intervals may supply
very weak rotor rectangles, and a valid feedback cut may produce little
hardware contraction. No observed full18 compatible set has been
contracted here, and no recovered fifteen-degree optical case follows.
