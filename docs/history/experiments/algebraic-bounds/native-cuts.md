> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/native_cuts_README.md)

# Actual native-parameter exclusions from the zero-time observation

These cuts apply to the frozen independent-axis200-sample record, ideal k/20
clock, original broad18-parameter prior and exact stored pointwise allowance.
No generating parameters, candidate, fitted values or optical evaluations are
used. They prove quantitative physical-parameter restrictions. They do not
prove global recovery or a full native1/1000 enclosure.

## Signed cones

`native_signed_cone.py` applies the existing September17 signed-cone theorem
to the actual zero-time record. This is a new executed record-specific
restriction, not a new claim to have discovered that theorem.

At t=0, every X projected face sine has the sign of its native wedge because
phase offsets lie in[-18,18]degrees. In a common-sign cone, the gain of every
prism lies in[0,1], and the affine source contribution is bounded below by-5
after reflection. The direction increment is at least(n-1)s. Consequently,
with sigma the common sign and M=sigma*observed_X0+eta,

    V=sigma[sin(beam_x)+sum_i(n_i-1)sin(ax_i)cos(ay_i)]
      <=(M+5)/sqrt(2500+(M+5)^2).

Exact concavity bounds on the native angle intervals give

    V >= |beam_x|/60 + (|ax1|+|ax2|+|ax3|)/205.

For this record, the last expression is necessarily at most1/5 in the
positive cone and3/1000 in the negative cone. These rational caps are
conservative; their direction is checked by exact positive square slacks.

The zero-time Y coordinate is greater than5 even after subtracting eta.
Therefore the entire region

    beam_y<=0, ax_i*ay_i<=0 for all three prisms

is impossible. In this region every Y direction and slope is nonpositive,
the gains are in[0,1], and the exact affine formula would give Y0<=5.
The signed factors refer to native degrees on their original ranges; no
unexamined rotation or prism-order equivalence is used.

The exact union of these simplexes and the Y sign cone occupies
16.994386484360223% of the original native-prior geometric volume. It is not
a probability or a fraction of physically admissible hardware. The executed
closed rectangular cover removes15.156248317358399%, with287 tree nodes and
128 retained cells. All complementary sign regions are accounted for.

The signs include equality boundaries. Splits at zero use overlapping closed
children, whose interiors are disjoint. Returned rectangular contractions
retain the diagonal portion of each necessary linear inequality; this is why
the closed-cover exclusion is smaller than the exact simplex volume.

## Stronger Y-amplitude beam/wedge tradeoff

`amplitude_tradeoff.py` uses the actual magnitude Y0≈54.137, not only its
sign. At t=0 the Y projected face sine obeys

    |s_i|<=sin18*sin|ax_i|.

The exact normal-gap identity implies
0<=D_i-E_i<=sqrt(n_i^2-1)<3/2. With sin18<31/100 and pi<22/7,

    |u_i-u_(i-1)| <= |ax_i|/120

in native degrees. Thus every prefix horizontal component, including the
incoming beam, is at most

    z=sin(beam_y)+sum_i|ax_i|/120.

If z<=1/7, every air slope is at most h=1/sqrt48 and every glass slope is at
most hg=10/sqrt8181. Negative slopes are harmless in these positive upper
bounds. The existing independently verified all-prism gain bound G=11/8
and the exact affine propagation formula give

    Y0 <= 5G^3 + [6G^3+15(G^2+G)+200]h
          +3(G^3+G^2+G)hg.

Exact interval arithmetic puts this upper bound more than1.004 below the
actual observed lower band. Therefore z>1/7 is necessary. This uses no
assumption about individual internal travel distances or physicality at
unobserved times.

For negative native beam angles, concavity gives sin(beta)<=beta/60.
For nonnegative angles, sin(beta)<=11beta/630. The resulting necessary
piecewise linear inequality is

    B(beam_y)+sum_i|ax_i|/120>1/7,
    B(beta)=beta/60 if beta<=0, otherwise11beta/630.

It gives a strict global restriction on an original physical coordinate:

    beam_y>−129/7 degrees (approximately−18.4285714 degrees),

improving the original lower bound of−25degrees. The returned interval uses
the safe closed lower endpoint−129/7; retaining its impossible boundary
does not discard a compatible point.

The exact excluded native-prior volume of this piecewise linear region is
28605751/71309700, or40.11481046758015%. It was computed twice, by the
positive-part simplex formula and independent exact integration of the
three-uniform-sum density. The executable rectangular partitions remove:

| Native wedge partition | Closed cells | Certified excluded volume |
|---|---:|---:|
| Four equal signed intervals per wedge |64|373/1400 =26.642857142857142%|
| Eight equal signed intervals per wedge |512|94027/281600 =33.39026988636363%|

These cuts overlap each other and the earlier signed-cone exclusions.
Their percentages must not be added. Apply them to an existing complete
frontier, retain every contracted cell, and compute the resulting partition
volume, or use an exact intersection calculation.

## Executable contracts and replay

Both constructors validate their source-bound certificate against the actual
record before creating a pure exact interval contractor:

    SignedConeContractor(record, optional_certificate)
    AmplitudeTradeoffContractor(record, optional_certificate)

Each `.contract(cell)` accepts18 native rational interval pairs within the
original prior and returns `before`, `after`, `status`, a certificate binding
and the exact cut information. An excluded cell has `after=None`.

The signed-cone contractor also supplies `.split_coordinate(cell)` and
`.partition(cell,max_nodes=...)`. A spent budget retains the current frontier.
Its `.verify_partition(report)` replays every contraction and closed split;
the caller must separately compare `report.root` with the intended input
cell. The saved full-prior control makes that comparison explicitly.

The amplitude contractor supplies
`.partition_wedges(cell,parts=...,max_cells=...)` and
`.verify_partition(report,expected_cell=...)`. The expected root is mandatory
for this verifier. The method does not silently omit zero-crossing wedge
branches; when necessary it reports unresolved absolute-value requirements.

`check_native_signed_cone.py` passes17 controls, including11 tamper controls.
`check_amplitude_tradeoff.py` passes18 controls, including9 tamper controls,
and independently checks the exact volume integral. Both serialized and
in-memory partitions replay. Mathematical audits of the signed-cone and
amplitude derivations were supplied by the independent completion agent.

The proof specialization deliberately fails closed if its simple numerical
caps are not justified by a different record. It is not advertised as an
arbitrary-data inverse solver. All source and record hashes are retained in
the corresponding certificates and `native_cuts_MANIFEST.json`.

No paper, imported research source, frozen solver file or earlier evidence
artifact was edited. No background computation remains from these tests.
