> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_COFACTOR_COMPILER_2026_09_27.md)

# Source-bound correlated cofactor programs

September 27, 2026. This implements the selected-circuit route already proved
in `REGULAR_COUPLED_EXCLUSION_2026_09_17.md`. That note credits Rockafellar's
elementary-vector theorem for completeness. Neither circuit completeness nor
four-variable affine elimination is new here. The contribution is a source
compiler that keeps selected cofactor expressions coupled to the same
fourteen nonlinear coordinates and binds the resulting scalar exclusion to
the actual optical source and caller's deterministic data contract.

Compilation on actual optical graphs remains symbolic. Targets and allowances
are formal input names, with no numerical optical record instantiated. The
numerical enclosure/replay APIs are implemented for subsequent use but are
not executed in this work. All numerical controls use abstract nonoptical
expressions and coefficient systems. No optical recovery is claimed.

## Bands, priors and one selected circuit

For each caller-ordered output row i, the previously verified extension is

    F_i(q,z) = beta_i(q) + A_i(q) z,
    z = (distance,gap,source_x,source_y)
      in [50,200] x [2,15] x [-5,5] x [-5,5].

At profile threshold t>=0, the optical band is

    |A_i z - (y_i-beta_i)| <= eta_i+t.

Append four identity rows with band centers (125,17/2,0,0) and radii
(75,13/2,5,5). The threshold is added only to optical allowances, never to
these native-prior radii. This retains the complete shared native affine
fiber and all observation-rank deficiencies.

Let I be an ordered selection of five distinct augmented row indices. Write
B_I for its five-by-four matrix, b_I for its band centers and e_I for its
radii. In zero-based row numbering define

    v_r = (-1)^r det(B_I with row r omitted),
    C = sum_r v_r b_r,
    E = sum_r e_r |v_r|.

The exact identity v^T B_I=0 implies |C|<=E for every compatible z. Thus a
strictly positive lower bound for either C-E or -C-E on a whole q-cell
excludes the entire native affine fiber over that cell. No determinant,
gain or cofactor norm is divided out. Identically zero cofactors yield the
vacuous test 0<=0, and equality never supplies exclusion.

The four prior rows are essential. Testing an arbitrary small collection of
optical-only supports cannot inherit the complete identity-augmented family
theorem. One selected support supplies a sufficient exclusion only. If both
signed tests fail, retain the cell; that failure is neither a physical fit
nor a completeness or convergence certificate.

## Preserve algebra before taking intervals

The generic `cofactor_expression_2026_09_27.py` compiler collects exact
polynomial terms for the determinant/cofactor expressions before interval
evaluation. Source additions, negations, products and squares can be
expanded exactly. Nonpolynomial source nodes, such as reciprocal, square
root and min/max, remain shared atoms. Bounded source expansion may retain
a larger existing subexpression as an atom. Neither a quotient identity
nor a square-root branch identity is assumed.

Collection can therefore retain cancellations that independently enclosed
coefficient boxes discard. It does not preserve every functional relation
between distinct atoms. Capping work or term growth must return an explicit
unresolved result or a sound, explicitly declared atomization; no missing
terms may be dropped. The source program is retained as a prefix so an
algebraic cancellation cannot erase its domain obligations.

A concrete optical identity illustrates the distinction. For five optical
rows, beta_i=6*b_axis*K_i+3*H_i and the source columns of v^T A=0 imply

    C = sum_i v_i*y_i - 3*sum_i v_i*H_i.

The direct incident-beam offset terms cancel. The transfer coefficients
still depend on the beam, so this does not remove beam coordinates from the
inverse. If native source-prior rows are selected, their cofactor weights
instead leave the corresponding terms 6*b_axis*v_prior. Dropping the beam
offset in that case would be incorrect. The generic complete expression,
rather than an optical-only simplification applied to every support, is the
source of truth.

The earlier September 17 abstract family already has a region where one
parameter-dependent cofactor excludes although a fixed output hyperplane
cannot. Reproducing that separation with the new arithmetic is an executable
composition result, not a new optical example or a new circuit theorem.
The cofactor family is not stronger than exact affine feasibility at one
fixed q. Its purpose is to preserve shared dependence across a q-region.

## Actual source and formal observation binding

`optical_cofactor_2026_09_27.py` first reconstructs the actual clipped-extension
source. The original native priors, exact rational sample clock, fourteen
input bounds, physical prism order, output indices, row order and extension
mode remain bound. The four affine variables stay in their complete native
box even if the supplied source has narrower affine bounds or extra coupled
constraints. Excluding the outer fiber excludes that restricted source;
a positive physical existence conclusion does not follow from surviving it.

Each declared optical row gets two new formal inputs, its target and its
base deterministic allowance. No values are assigned to these during optical
source controls. The compiled declaration binds support indices to actual
sample/axis rows or to one of the four native-prior rows. Sparse row order is
caller-owned. A circuit built for one order cannot be silently applied after
reordering observations or their prior-row offset.

The complete compiler replay reconstructs the source, coefficient program,
cofactor normalization and declaration against the caller's graph, support,
row selection, extension radius and profile threshold. A matching hash alone
does not authorize use of a different program.

The numerical entry point additionally checks the actual fourteen-coordinate
input box against the declared source bounds. It assigns the formal data
inputs exact caller-owned target values and nonnegative allowances. In data
mode, it enforces

    max_i (|y_i|+eta_i+t) <= R < 165063/3125

on the selected optical rows, in the original coordinate frame. Prior rows
do not enter this cap. The same t appears in the circuit bands and amplitude
premise; increasing it requires a fresh cap check. Storage error, a valid
noise bound and any RMS conversion remain caller obligations.

For a hypothetical compatible physical point, that cap supplies the
data-required root-margin agreement premise. The extension circuit's strict
exclusion then contradicts compatibility. In universal mode, agreement on
transmitted source points supplies the implication without a data cap.
Clipped diagnostic roots are never used to certify original physical roots.

Whole-cell arithmetic encloses the scalar surplus directly. No additional
coefficient-radius or global spatial-modulus charge is needed. Replay binds
actual data, input box, arithmetic settings and complete computed bounds.
An unresolved domain or resource result supplies no exclusion.

## Remaining obligations

Selected cofactor programs can still have severe interval dependency or be
identically uninformative. The identity-augmented family is finite but far
too large to regard exhaustive enumeration as a practical solution. Exact
support proposals, fair fallback, stronger local cuts and a coverage/progress
driver remain relevant. Pointwise circuit completeness supplies no uniform
strict gap and no useful global runtime.

The numerical optical paths have not been exercised. No optical cell width,
physical reconstruction, native-angle membership, new inverse angle range
or full18 solution follows from the symbolic compiler and generic controls.
The broad conditional five-degree result and open general seven/fifteen-degree
targets remain unchanged.
