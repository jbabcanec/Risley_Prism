> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SELECTED_GEOMETRY_EDGES_V25_2026_09_27.md)

# Two source-bound geometry edges give a low-degree affine floor gate

The v24 weighted Schur identity reduces the four affine coordinates to
two geometry coordinates after candidate-dependent source elimination.
This v25 carrier compiles a selected pair of its degree-four edge minors
from the original coefficients. It supplies a conditional Gram floor
without constructing the degree-twelve determinant of the v24 moment
polynomial. It is not a blind nonlinear identifiability theorem.

Let a selected scaled row be (D,J,Kx,0) on x or (D,J,0,Ky) on y;
positive, fixed column scales are allowed. Let both axis weights be
positive and sum to one. The original sample count and row keys are
retained, although rank alone uses no observations and no noise budget.
Write G=A^T W A and S_a=sum_(i in a) w_a K_i^2. For an edge e=(i,j)
within one axis put

    v_e=K_i (D_j,J_j)-K_j (D_i,J_i).

For two distinct undirected edges e,f define Omega=det(v_e,v_f).
The v24 identity, including its same-axis edge terms, gives

    det G = S_x S_y det H,
    det H >= (w_a^2/S_a)(w_b^2/S_b) Omega^2.

Every term retained here is nonnegative. The source masses are required
strictly positive; zero masses, zero geometry minors and missing axes
remain unresolved branches rather than being divided away.

If the edges lie on different axes, their denominators cancel exactly:

    det G >= w_x^2 w_y^2 Omega^2.

If both lie on axis a, the bound is instead

    det G >= (S_(1-a)/S_a) w_a^4 Omega^2.

The compiler accepts rational proposals 0<s_a<=S_a<=u_a, an orientation
sigma in {-1,1}, sigma*Omega>=omega>0, and tr G<=T>0. It constructs
six polynomial guards: two lower masses, two upper masses, the oriented
minor and the trace. All six must be nonnegative throughout the complete
original coefficient domain. The determinant proposal is

    delta=w_x^2 w_y^2 omega^2                    (different axes),
    delta=(s_(1-a)/u_a) w_a^4 omega^2           (same axis).

For the four positive eigenvalues, the product of the three other than
the smallest is at most (T/3)^3 by arithmetic-geometric mean. Therefore

    G >= gamma I,       gamma=27 delta/T^3.

This is a sufficient and potentially conservative floor. Edge orientation
can require subdivision or multiple proposals. Strictly positive rank
does not imply that a particular proposed orientation or numerical floor
can be verified. A failed gate never excludes a physically admissible
candidate. The meaning of gamma follows the chosen column scales; it is
not silently transferred to another parameter normalization.

The original source agreement scope remains an obligation. Universal
clipped extension compilation binds the original equation source and its
transmitted-region agreement. Data-dependent extensions additionally keep
their root-margin/data-cap premises unverified. Source authentication and
a compiled guard are not evidence that the guard holds on optical inputs.

The generic enclosure interface preserves the entire original DAG prefix,
including unused root and reciprocal domains. Optional exact polynomial
collection treats roots and other nonpolynomial nodes as source atoms.
Collection limits cause a transactional fallback to the full grouped DAG;
valid original and collected interval enclosures are intersected. All six
guards are checked together. A fresh reconstruction binds the source,
clock, selected rows, edge orientations, proposals and resource settings.

Controls evaluate only explicitly unrelated rational expression families.
Optical controls construct and reconstruct the symbolic source while its
numeric, witness, observation and rotor evaluation entry points are
blocked. No numerical optical wrapper is implemented. No optical data,
including zero observations, are instantiated. Full eighteen-coordinate
recovery, useful global confinement and actual optical validation remain
open. The physical controlled-return theorems and phase-free clock
conditions are separate v25 proofs; this carrier assumes neither their
premises nor the availability of their row pairs.
