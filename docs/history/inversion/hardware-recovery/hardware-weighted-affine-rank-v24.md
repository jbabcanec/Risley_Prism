> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md)

# Hardware-dependent source elimination and a two-coordinate rank test

New v24 work, September 27, 2026. Frozen v1-v23 are unchanged. This note
uses original-source identities, exact scalar envelopes, unrelated rational
controls and symbolic source compilation only. No optical or rotor state,
observation, derivative or expression is numerically evaluated.

The useful reduction is to a two-by-two distance/gap Schur matrix after
eliminating the two **actual candidate-dependent source columns**. Its
determinant is a sum of squared minors of gain-weighted row differences.
This supplies a conditional whole-region curvature target, not a test of
rank at one center. Exact rank-zero branches and native source bounds are
retained. A one-active-prism identity exhibits a genuine affine null
direction, including nonnormal beams; no full-prior positive floor exists.

## 1. Prior work, source and coordinates

`RAY_TRANSFER_ELIMINATION.md` already proves the four-affine decomposition.
The earlier complete affine/cofactor eliminations and v23 RMS Gram program
already preserve common hardware. V23's fixed-source-projection theorem
specifically allows moving hardware-dependent projections. This note does
not claim a new Schur-complement theorem or a new full inverse algorithm.
It makes the physical source-block structure explicit and gives a compact
polynomial source target and bounded-source face reduction.

For fixed fourteen nonlinear coordinates q, each selected original row is

    F_i=beta_i+D_i*d+J_i*g+K_i*p_axis(i),
    D_i=T3_i, J_i=M3_i*(M2_i*T1_i+T2_i),
    K_i=M3_i*M2_i*M1_i.                              (1)

The other source column is identically zero. All rows and both axes share
the same unknown q and z=(d,g,p_x,p_y), with the full native affine box
[50,200]×[2,15]×[-5,5]². Source restrictions may be narrower; an outer
native-box exclusion remains valid, while a surviving profile is not a
physical witness. Original transmitted branch/prior obligations remain.

Use nonnegative axis weights lambda_x+lambda_y=1 and w_i=lambda_axis(i).
These are the original weighted RMS objective weights, not independent
pairwise noise budgets. N is the original sample count even for sparse
rows. For compatible data the weighted residual sum is at most

    B=N*(lambda_x*eta_x²+lambda_y*eta_y²).             (2)

The algebra below also permits fixed nonnegative column scales. Zero scales
retain fixed-coordinate/rank-degenerate branches. Unscaled formulas use
x_i=(D_i,J_i) and k_i=K_i. After scaling use the correspondingly scaled
two-vector and source coefficient; no inverse of a scale is taken.

## 2. Exact moving projection without dividing by individual gains

For each axis a define

    S_a=sum_(i in a) w_i*k_i²,
    m_a=sum_(i in a) w_i*k_i*x_i,
    R_a=sum_(i in a) w_i*x_i*x_i^T.

If S_a>0 its distance/gap Schur contribution is

    H_a=R_a-m_a*m_a^T/S_a.

If S_a=0, nonnegative weights imply w_i*k_i=0 in that axis. Its source
column and cross moments vanish in the weighted design, and define H_a=R_a
without division. Put H=H_x+H_y. The complete weighted four-column Gram is

    G=[[R_x+R_y, m_x, m_y],
       [m_x^T, S_x, 0], [m_y^T, 0, S_y]].

Block square completion gives, including zero masses,

    rank G = number of positive S_a + rank H.        (3)

Thus full four-column rank requires both positive masses and H positive
definite. A zero axis weight cannot prove all four coordinates identifiable.
No critical gain, empty axis, zero wedge or repeated row is discarded.

For S_a>0, weighted Lagrange's identity gives the more informative form

    v_ij=k_i*x_j-k_j*x_i,
    H_a=(1/S_a)*sum_(i<j in a) w_i*w_j*v_ij*v_ij^T.  (4)

This requires no division by any k_i. Some individual gains may be zero.
Only when S_a=0 is the separate R_a branch needed. If both masses are
positive, collect all same-axis edges e, with
rho_e=w_i*w_j/S_axis(e). Then

    H=sum_e rho_e*v_e*v_e^T,
    det H=sum_(e<f) rho_e*rho_f*det(v_e,v_f)².        (5)

Edges with zero weight or zero vector contribute zero. Full rank holds
exactly when the positive-weight edge vectors span two dimensions. The
two required nonparallel edges may come from different axes. A triangle
of rows in one axis is not necessary. In particular two rows per axis
can suffice. These are hardware-dependent coefficients, not additional
observed ray directions or fixed source-cancelling weights.

At strictly transmitted points K>0. Dividing only for interpretation,

    D/K=T3/(M1*M2*M3),
    J/K=T1/M1+T2/(M1*M2).                            (6)

Thus (4) measures differences of the actual normalized longitudinal
geometry responses, multiplied by K_i*K_j. Glass and beam dependence has
not disappeared. No monotonicity or nonparallelism of these two features
is inferred merely from positive optical gains.

## 3. Quantitative conditional floor and division-free source target

Suppose throughout one declared nonlinear region both source masses have
positive lower bounds, tr(H)<=tbar, and two selected edges satisfy

    rho_e>=r_e>0, rho_f>=r_f>0,
    |det(v_e,v_f)|>=omega>0.

Then det H>=r_e*r_f*omega² and

    H >= h I, h=r_e*r_f*omega²/tbar.                 (7)

The bound uses lambda_min(H)=det(H)/lambda_max(H)>=det(H)/tr(H).
Positive tbar is required. If s<=min(S_x,S_y) and
||[m_x^T/S_x; m_y^T/S_y]||_2<=e, square completion further gives

    G >= min(h,s)/(1+e)² * I.                       (8)

Indeed the inverse of the block unit-triangular change of variables has
operator norm at most1+e. An entrywise absolute sum bounds e if convenient.
The module's exact generic floor uses det(H)/tr(H) and that safe sum.
This is a conditional analytic floor; no positive optical instance has
been evaluated or certified here.

On native fifteen-degree rows with all three exit-root squares at least
1/2, frozen v22 proves 1/M_i<3/2. Consequently K_i>8/27. For an axis with
n_a selected rows and positive lambda_a, the unscaled mass obeys
S_a>lambda_a*n_a*64/729. Source-column scaling multiplies this by its
square. This supplies only the source-block floor, not det H. General
strict transmission has no comparable uniform floor at critical closure.

For symbolic compilation avoid all added division. Set

    E_a=S_a*R_a-m_a*m_a^T,
    Q=S_y*E_x+S_x*E_y.

When S_x*S_y>0,

    Q=S_x*S_y*H,
    det G=det(Q)/(S_x*S_y).                          (9)

Q is positive semidefinite by construction; hence the three strict
whole-region inequalities S_x>0,S_y>0,det Q>0 suffice for full affine rank.
If det Q>=Dlow>0, tr Q<=Tupper, and S_x*S_y<=Pupper with positive bounds,
then H>=Dlow/(Tupper*Pupper) I. These are the quantities to enclose as
shared source expressions, not independently chosen coefficient intervals.
The compiler appends S_x,S_y,the three Q entries,det Q and source moments
in linear work in row count. It does not expand all edge pairs. Equation(5)
can supply selected-minor certificates or explain a vanishing determinant.

Source compilation alone proves none of these strict inequalities. Actual
whole-cell enclosure, physical agreement and a useful separation size are
still required. Positivity at a center, or at all corners of an arbitrary
nonlinear q-box, is insufficient.

## 4. Exact bounded-source profile and its at most nine faces

Let b_i=y_i-beta_i and u=(d,g). For S_a>0 put

    t_a(u)=sum_(i in a) w_i*k_i*(b_i-x_i.u),
    p_a^*(u)=clip(t_a(u)/S_a, L_a,U_a).               (10)

The squared residual is a convex scalar quadratic in each independent
source coordinate, so these are exact minimizers over its native interval.
If S_a=0 the weighted objective is independent of that source; every
native source value minimizes it. This case is marked unidentified, not
assigned a recovered value. A deterministic endpoint may represent it.

The two sources have three closed face regions each:
t_a<=S_a L_a, S_a L_a<=t_a<=S_a U_a, and t_a>=S_a U_a.
These are affine half-planes in the same (d,g). Their intersections with
the native geometry rectangle produce at most nine quadratic pieces.
Faces overlap harmlessly at equality; a zero-width source interval is
retained. No independent choice of source per row is introduced.

On a piece let A be the sources fixed at a lower/upper endpoint. The
quadratic coefficient matrix in u is

    H_face=H+sum_(a in A) m_a*m_a^T/S_a.             (11)

Its Hessian is 2H_face. A source bound can therefore restore two-dimensional
curvature on a face even when the unbounded-source H is singular. This
does not restore rank of the original four-column design or prove unique
global reconstruction. The exact two-coordinate box/face minimization is
a future solver option; this module only implements the exact partial
source minimization at an unrelated generic u and the rank quantities.

For a fixed q, minimizing this profile over u exactly equals the original
four-coordinate weighted box minimum. The original separate-axis RMS
contract is recovered through the v23 nonnegative axis-weight separation
family, not by requiring both per-axis errors at a single weighted optimum
or by splitting (2) among edges. Sparse rows still charge the original N.

## 5. Native rank obstructions, including nonnormal beam

There is no uniform full-native positive floor. All-flat or stationary
rotors produce time-constant rows on each axis, so the stacked four-column
matrix has rank at most two. These native branches remain admissible.
The latter includes three nonzero sufficiently small wedges; seven-degree
branch safety supplies such native transmitted systems analytically, without
an evaluated physical state.

A sharper exact classification follows when only prism j has a nonzero
wedge. A flat prism has M=1 and preserves the direction, for arbitrary
native index. Before prism j the slope is the beam slope t0; afterwards
it is T3. Substituting in the shared-gap recurrence in (1) gives

    J=(3-j)*T3+(j-1)*t0*K.                          (12)

Therefore, across BOTH axes, the gap column equals (3-j) times the distance
column plus (j-1) times t0x times the X-source column and t0y times the
Y-source column. The full original coefficient matrix has rank at most
three for every finite clock, phase and speed on this stratum, with no
normal-beam assumption. The exact affine null direction is

    (delta d,delta g,delta p_x,delta p_y)
       =h*(-(3-j),1,-(j-1)*t0x,-(j-1)*t0y).         (13)

At interior affine hardware/source points sufficiently small signed h
stays within the native priors and preserves every output exactly, while
all nonlinear coordinates are fixed. Directions/transmission are unchanged.
Thus this is an original-physics ambiguity on an explicitly allowed
zero-wedge stratum, not an ambiguity inferred from a relaxed gain model.
It does not describe all-active moving systems or obstruct conditional
full rank there. The earlier zero-wedge impossibility and exact-affinity
work are precedents; (12) is the explicit arbitrary-beam column relation
used by this rank test. No unseen derivative or frozen slice is supplied
as data.

In (6), (12) makes normalized gap and distance features collinear after
axis-specific source removal: J/K=(3-j)D/K+(j-1)t0. Every edge lies on
the same line. The Gram test consequently retains the null branch exactly.

## 6. Source interface and verified execution boundary

`hardware_weighted_affine_rank_v24_2026_09_27.py` provides exact generic
reduction/replay and clipped-source partial profiling, and a symbolic
compiler/replay for the actual frozen extension coefficient source.
It validates typed original row keys, weights, scales, structural zero
cross-axis source columns, the source clock, native priors, restrictions,
row bindings and the entire original expression/domain prefix. All fourteen
nonlinear inputs and the full four-affine native box remain recorded.
Its only appended operations are polynomial. Zero masses, zero scales and
rank degeneracies do not trigger a division or false positive rank claim.

The universal extension agrees on its saved transmitted scope. The data
extension retains its required original-root-margin premise; source replay
does not prove a data cap or physical admissibility. There is deliberately
no numerical optical wrapper in the new module. No observation is created
or assigned, including zero. Generic numerical examples are unrelated
rational matrices and are explicitly not optical cases.

Fresh replay compares both structure and a canonical digest, including
typed metadata. A Boolean/int alias, changed row order, altered native
source declaration, lost domain node or forged rank flag must be refused.
The tests also include rank0/1/2 source-Schur cases, zero weights and gains,
duplicate rows, bounded-source face curvature, and dense exact checks of
the pair sum and full Gram floor. The optical checks only compile and
inspect source graphs with all numerical entry points patched to fail.

## 7. Primary reference and the remaining obligation

Boyd and Vandenberghe, *Convex Optimization* (2004), Appendix A.5.5,
printed pp.650-651, proves block determinant, quadratic partial minimization
and positive-definiteness equivalences, including the singular-block range
condition. Author-hosted source:
https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf .
The previously retained text was read specifically at those pages; the
new excerpt/index records that limited read scope. No whole-book read or
new download is claimed. Here the diagonal source block makes its zero
mass range condition automatic: nonnegative squared sums force the
corresponding cross moments to zero. The edge-minor form follows directly
from weighted Lagrange/Cauchy-Binet identities proved by the controls.

The next useful optical obligation is a source-bound lower enclosure of
two nonparallel gain-weighted edge minors, or of det Q itself, over a
candidate nonlinear region. This could provide curvature for v24's
separate whole-cell dual/active-face certificates. It remains unknown
whether such bounds are useful over enough of the native full18 search.
Rank alone neither confines q nor proves an observation gap. No blind
full18 recovery, optical exclusion, practical runtime or T5 closure is
claimed by this work.
