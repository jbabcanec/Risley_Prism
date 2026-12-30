> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_SPARSITY.md)

# A bounded-width polynomial graph for the full eighteen-parameter inverse

September 16, 2026. Symbolic graph construction and exact combinatorial counts.
No optical model, recovery algorithm, or SDP optimizer was evaluated. This note
refines [ALGEBRAIC_INVERSE_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_INVERSE_THEORY.md); all eighteen
physical parameters remain unknown throughout.

## Result and practical consequence

For m samples, the existing polynomial optical lift has an explicit tree
decomposition with **maximum bag size 49, independent of m**. It uses 14m bags
and 28+120m variables. A quadratic rotor lift, together with one local variable
for each nongrazing denominator, gives maximum bag size **62** while making the
regularized formulation entirely quadratic. Its first moment relaxation has
largest matrix dimension **63**.

This is a concrete structural improvement over one dense moment matrix in every
sample's variables. It is not a low-order exactness or runtime theorem. The
quadratic first relaxation is structurally plausible to investigate; if it needs
order two, the largest matrix grows to 2,016. At order three it is 43,680.

## 1. Precisely which variables are shared

Let G contain the eighteen transformed physical coordinates from the algebraic
note, together with:

- three positive normal lengths R_i, with R_i^2=1+a_i^2;
- three entry index ratios rho_i, with rho_i n_i=1;
- four initial beam-direction components X_x,Z_x,X_y,Z_y, fixed uniquely by
  X_r=b_r Z_r, X_r^2+Z_r^2=1, Z_r>0.

Thus **|G|=28**. Exit index ratios are the existing n_i, not new variables.
Surface base heights are affine expressions in G and fixed source distance and
thickness. Initial positions are expressions in G. These ten shared auxiliaries
are determined by the unknown physical parameters; none supplies calibration.

The graph uses exact rational glass priors `13/10 <= n_i <= 9/5`. Those intended
decimal endpoints are not identical as real numbers to the literal binary64
`1.3` and `1.8` entries in the numerical model's LO/HI arrays. The equivalence
statements here use the graph's declared exact priors. To match the binary64
parameter box literally, use its stored endpoints as exact dyadic rationals;
the graph sparsity argument is unchanged, but that endpoint convention must be
stated rather than silently identified with the decimal-rational box.

For each sample k define the six rotor variables

`R_k={U_1k,W_1k,U_2k,W_2k,U_3k,W_3k}`.

Here R_k denotes a set of rotor coordinates, not the scalar normal length R_i.
For each axis r and prism i define the three local face variables
`F_kri={Q_kri,s_kri,c_kri}`. The two axes have separate face variables, as required
by the reduced model. Their relations use only G and R_k.

For interface j=0,...,5, its incoming ray state is
`S_krj={X_krj,Z_krj,P_krj,H_krj}`. The j=0 state consists entirely of variables
or expressions already in G. Introduce eight interface variables

`L_krj={w_krj,v_krj,chi_krj,X_kr,j+1,Z_kr,j+1,P_kr,j+1,H_kr,j+1,lambda_krj}`.

They contain the next incoming state S_kr,j+1. Consequently the total variable
count is `28 + (6+18+96)m = 28+120m`; shared variables are counted once.

## 2. An explicit junction tree

For m>=2 create:

- one root bag G;
- a time-chain bag `T_k=G union R_k union R_k+1` for k=0,...,m-2, of size 40;
- a sample anchor `A_k=G union R_k`, of size 34;
- for each axis and interface, an optical bag
  `O_krj=G union R_k union F_kr,i(j) union S_krj union L_krj`,
  where `i(j)=floor(j/2)+1`.

The maximum optical size is `28+6+3+4+8=49`. For the first interface, its
incoming state is already represented in G, so that bag has size at most 45.

Connect G to T_0 and the T_k in order. Attach A_0 to T_0; attach A_k to T_k-1
for k>=1. From each A_k grow two separate six-bag paths
`O_kr0 -- O_kr1 -- ... -- O_kr5`, one per axis. For m=1, omit the time chain
and connect A_0 directly to G. There are exactly 14m bags in either case.

**Constraint coverage.** Physical priors and shared-auxiliary equations fit in
G. Rotor initialization fits in A_0; each rotor recurrence fits in T_k. A prism's
face definitions fit in its entry optical bag. At a flat entry, refraction uses
s=0,c=1, and propagation uses that prism's tilted exit face. At its exit,
refraction uses the same face and propagation is to the next flat entry, or the
workpiece. Thus one prism face, not two unrelated faces, suffices for each bag.
Snell equations, position updates and the signed nongrazing denominator fit in
O_krj. Observation inequalities fit in the final optical bag. No constraint
couples the two axes except through G and R_k.

**Running intersection proof.** Every shared variable in G occurs everywhere.
A rotor coordinate at k occurs in the adjacent time bags, its anchor, and the
two optical paths attached there; these nodes form a connected subtree. A face
variable occurs in the two consecutive entry/exit bags of its prism. An outgoing
ray state occurs in its interface bag and the following one. The remaining
variables occur in a single bag. Therefore the bags containing any variable are
connected. Rooting this tree and listing parents before children gives the usual
running-intersection ordering. Making each bag a clique gives a chordal
supergraph of the constraint graph with width at most 48.

This proof does not depend on distinct speeds, nonzero wedges, the observed
values, or m. It applies to the adjacent-step ideal-grid lift; an unrelated
repeated-squaring graph for arbitrary rational timestamps needs its own analysis.

### The optimized construction versus the implemented graph

The counts above describe a symbolically economical construction, not a claim
that every existing assignment variable has already been removed from
[algebraic_graph.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/algebraic_graph.py). That implementation
also stores two shared `entry_P` variables and two `beam_norm` variables, and
already has one denominator variable per interface. Keep the `entry_P` variables
in G: its baseline size becomes 30. Each beam normalization variable can live in
its own leaf `G union {beam_norm_r}`, since its normalization and initial
direction equations use only that variable and G. The nine local variables per
interface give maximum bag size 52, not 49. There are 14m+2 bags and
`32+132m` variables.

With the quadratic rotor lift, this implemented graph has hub size 42, time
bags 54, anchors 48, normalization leaves 43, and optical bags at most **64**.
Its first-order moment block is therefore **65**, not 63. The graph's existing
local denominator variables already support the quadratic regularized guards;
no further variable is needed. It has `44+132m` variables.

A read-only structural check built each version for three symbolic samples,
without observations or parameter values. All 624 baseline and 636 quadratic
equations/guards were covered by the bags, all variables satisfied running
intersection, and the 44-node graph had 43 tree edges. The maximum bag sizes
were 52 and 64, and polynomial degrees were three and two. This checked graph
construction and integer supports only; it did not evaluate the forward map or
run a numerical certificate. The general proof above covers arbitrary m.

## 3. A fully quadratic option

The optical equations above have degree at most two. The original half-angle
initialization and rotor recurrences have degree three. Add four shared
auxiliaries per prism:

`H2_i=h_i^2`, `P2_i=p_i^2`, `C_i`, `D_i`, with

`C_i(1+H2_i)=1-H2_i`, `D_i(1+H2_i)=2h_i`.

Then write

`(1+P2_i)U_i0=a_i(1-P2_i)`,
`(1+P2_i)W_i0=2a_i p_i`,
`U_i,k+1=C_i U_ik-D_i W_ik`,
`W_i,k+1=D_i U_ik+C_i W_ik`.

Every equation is quadratic, and the positive cleared factors make this lift
equivalent to the original rotation graph. The shared set grows from 28 to 40.
The time bags have size 52, anchors 46, and raw optical bags at most 61.

There is an essential branch detail. A nonzero denominator
`d=Q Z_out-V X_out != 0` is not a basic closed SOS constraint. On a declared
regular subdomain, retaining both signs through `d^2>=delta^2` would be quartic
and would still force moment order at least two. Instead add one **local**
variable z_krj and impose

`z_krj=Q Z_out-V X_out`, `z_krj^2>=delta^2`.

These are quadratic. The maximal bag size becomes **62**, with first-order
moment matrix dimension 63. There is no denominator-sign enumeration. A size-62
moment matrix would suffice only if the raw bag of 61 variables had a known
signed guard `+/-d>=delta`, or if nongrazing were omitted as an outer relaxation.
Dropping it does not preserve the convergence claim for the physical domain.

The fully quadratic, both-sign construction has `40+132m` variables and the same
14m-bag tree. Adding a local denominator variable does not change any separator.

## 4. Compactness and the sparse-SOS convergence conditions

**Updated scope.** GLOBAL_OPTICAL_MARGINS.md subsequently proved uniform forward
and propagation-denominator bounds, and finite Cartesian auxiliary bounds, on
the complete present prior. Those bounds can replace imposed margins of those
types below. No uniform positive exit Snell-root margin is proved; admitting
chi=0 gives a closed outer model, and is not a strict-branch existence proof.
The original conditional regular-domain construction is retained for reference.

The exact physical lift has strict positive-root and forward-direction guards
and a nonzero intersection guard. Sparse moment/SOS convergence cannot be
claimed directly for this open domain. Its Cartesian auxiliaries are now proved
bounded on this prior; strict TIR boundaries remain a separate issue.

Some strict auxiliary guards nevertheless have **equivalent closed replacements**
on the declared priors. From `R_i^2=1+a_i^2` and `R_i>0`, use `R_i>=1`.
Similarly, `Q^2=1+secondary^2` and `Q>0` are equivalent to the same equation
with `Q>=1`. In the implemented graph, `beam_norm^2=1+b_r^2` and its positive
guard can be replaced by `beam_norm>=1`. Initial direction normalization gives
`Z_r=1/sqrt(1+b_r^2)` on the positive branch. With
`|b_r|<=b_bar=tan(5pi/36)`, replace its strict guard by
`Z_r>=1/sqrt(1+b_bar^2)`. The bound is exact algebraic and positive. In the
economical formulation the same conclusion follows from `X_r=b_r Z_r` and
`X_r^2+Z_r^2=1`. These replacements choose exactly the original positive roots
and remove no admissible physical parameters. Entry inverse indices need no
extra strict guard: `rho_i n_i=1` and the positive glass prior force the unique
positive inverse and its closed bounds.

For a **declared regular subproblem**, require `chi>=gamma_chi>0`,
`Z_out>=gamma_Z>0`, and `|d|>=delta>0`. These restrict the domain; they cannot be
silently selected from known simulation truth or imposed on every compatible
system. No positivity condition on the signed path length lambda is added.
Unlike the preceding auxiliary replacements, these three positive margins are
not consequences of the physical prior box. Every original strict guard must
either be replaced by an equivalent closed condition as above or be accounted
for by these explicitly declared regular-domain restrictions before applying
the compact basic-closed sparse-SOS theorem.

Explicit auxiliary bounds are available on this restricted domain. Put

`a_bar=tan(pi/10)`, `q_bar=sqrt(1+a_bar^2)`,
`b_bar=tan(5pi/36)`, `H_bar=6+3*3+2*15+200=245`,
`B_0=max(6,5+6*b_bar)`.

The rotor components are bounded by a_bar, face Q by q_bar, and unit direction
components by one. Face sine/cosine, w, v, and chi have magnitude at most one;
these follow from their normalization and Snell equations and can also be added
as redundant constraints. The shared inverse indices and quadratic rotor
auxiliaries are bounded directly by their physical priors.

If both current position coordinates have magnitude at most B_j, the
intersection identity gives

`|lambda_j| <= [q_bar*(H_bar+B_j)+a_bar*B_j]/delta = Lambda_j`,
`B_j+1 = B_j+Lambda_j`.

Only six interface updates occur on each axis. These bounds are finite and
independent of m. For the denominator auxiliary,
`|z_krj|<=q_bar+a_bar`. They can be very large when delta is small; finiteness
is not good scaling. The estimates bound positions as well as directions, which
the subsequently proved optical-margin argument also supplies on the full prior.

Add a redundant ball inequality on **each bag**, using the sum of its proven
squared variable bounds. This provides the local Archimedean certificates
without increasing bag size. Equalities can be represented by local ideal
constraints, or by both signs as inequalities. Coordinate objectives in the
transformed physical variables lie in G; monotonic inverse coordinate maps
convert certified coordinate intervals back into all eighteen native units.

Lasserre's sparse convergence theorem requires a compact basic closed domain,
bag-supported constraints, an objective decomposable across bags, the running
intersection property, and suitable local ball/Archimedean constraints. The
construction above supplies these ingredients on the declared regular
subproblem. Local moments on overlapping bags must agree through the required
degree. A collection of independently feasible local SDPs is insufficient.
The conclusion is convergence of global bounds as relaxation order increases,
not guaranteed first-order exactness or finite exact boundary decisions.
[Primary paper, condition (1.3) and sparse hierarchy](https://optimization-online.org/wp-content/uploads/2006/04/1367.pdf)

## 5. Concrete matrix-size arithmetic

For s variables and relaxation order r, a dense moment block uses
`choose(s+r,r)` monomials, with `choose(s+2r,2r)` moments before overlap sharing.
The number of packed symmetric matrix entries is `b(b+1)/2` for block dimension b.

- Original maximum bag: s=49, legal r=2; b=1,275, packed entries 813,450,
  and at most 292,825 moments through degree four per bag.
- Fully quadratic maximum bag: s=62, r=1; b=63 and 2,016 packed entries.
- At its next order, s=62,r=2 gives b=2,016 and 2,033,136 packed entries.
- At s=62,r=3, b=43,680 and 953,993,040 packed entries.

For m=1,600 there are 19,200 optical bags. Padding each to the maximum size
and storing one independent dense packed matrix per bag would give:

- original r=2 optical blocks: 15,618,240,000 scalars, or 124,945,920,000 bytes
  at eight bytes per scalar, about **125 GB**;
- quadratic r=1 optical blocks: 38,707,200 scalars, or 309,657,600 bytes,
  about **310 MB**.

Including the quadratic time, anchor and root bags gives 342,408,240 bytes
under the same artificial storage convention. This is a **raw block-size
comparison**, not measured RAM, an implementation lower bound, or an SDP runtime
estimate. Actual solvers need additional localizing constraints, coefficient
data, overlap equalities and linear-system workspace; they may also exploit
substantial sharing and sparsity. Counts grow linearly with m at fixed r, but
that statement does not prove linearly growing runtime. Weak amplitude and
near-boundary conditioning can require higher order or precision.

The lift trades more variables for lower degree. Its advantage depends on a
low-order relaxation being informative. At order two, its maximum block is
already larger than the original order-two block. No saved result establishes
low-order exactness for this formulation.

For the implemented, unoptimized quadratic graph, the corresponding optical
block dimension 65 has 2,145 packed entries. At 1,600 samples its padded optical
blocks use 41,184,000 scalars, or 329,472,000 bytes under this convention. Its
extra assignment variables therefore modestly increase this first-order count;
they do not destroy the sample-count-independent bag bound.

## 6. Accuracy witnesses and next mathematical check

A two-system ambiguity question need not double the maximum bag. Take two copies
of the junction tree and connect their G roots through a bridge containing just
the two transformed coordinates whose separation is being tested. Process the
eighteen possible coordinate violations separately. The native angular
comparison is quartic, but adding a bridge product variable z=x*x' makes its
tangent-difference inequality quadratic. This three-variable bridge preserves
running intersection and the largest bag size; the block count approximately
doubles. All eighteen parameters remain unknown in each copy.

The concrete next check is whether the first quadratic relaxation yields useful
global bounds, or whether its unconstrained higher moments make it too weak.
That is an implementation/performance question still open here. Any extracted
candidate must pass the complete original observation and physical checks;
floating-point SDP feasibility alone is not a certificate. A rigorously verified
dual polynomial identity can establish a lower bound independently of a
candidate. Exact boundary decisions remain covered only by the broader real
algebraic decision theorem, not by this sparse convergence argument.
