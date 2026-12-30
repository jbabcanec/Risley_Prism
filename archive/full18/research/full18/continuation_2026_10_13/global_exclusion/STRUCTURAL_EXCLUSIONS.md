# Sound exterior deductions and coupled geometry elimination

This continuation uses the same coupled-vector record `Y=F(theta0)`, the
original prior, and the same hard allowance `eta=1/100000000`. The deductions
in this note require no parameter fit and do not replace the successful
local proof's domain.

## Exact boundary and shell separation

Write `f(x)=F(theta0+x/1000)`, `B=[-1,1]^18`, and
`Phi_0(x)=x+C[f(0)-f(x)]`. The saved certificate gives an entrywise
nonnegative matrix `K` bounding `|D Phi_0|` on B, with a verified positive
weight vector proving spectral radius less than one. Set
`L_a=sum_m |C_am|`. Its saved positive supersolution satisfies

    eta L + K e <= e.

For ANY x in B, not merely compatible x, let `r=f(x)-f(0)`. Since
`Phi_0(0)=0` and B is convex,

    |x| <= |Phi_0(x)|+|C r| <= K|x|+L ||r||_infinity.

The nonnegative Neumann inverse of `I-K` gives

    |x| <= (e/eta) ||r||_infinity,
    ||r||_infinity >= eta max_i (|x_i|/e_i).

The executable `boundary_certificate.py` replays all source hashes and the
required inequalities using exact rational arithmetic. It establishes:

- on the entire boundary of the original box, residual at least
  `0.00000007536899091950`, rounded downward;
- on the closed shell `1/2 <= ||x||_infinity <= 1`, residual at least
  `0.00000003768449545975`, rounded downward;
- on `x in B` with at least one `|x_i| >= 2e_i`, residual at least `2 eta`.

Each exceeds the unchanged noise allowance. These are deductions inside the
already certified domain, not new certificates obtained by reducing it.
Every connected component of the eta-compatible set that meets B is trapped
inside its interior. Disconnected compatible components outside B remain
possible; physical-domain connectedness would not remove that possibility.

## Excluding all distant geometry over the local optical cylinder

Split normalized coordinates into fourteen optical coordinates `x_o` and
four geometry coordinates `x_g=(b_x,b_y,g,d)`. The exact optical recurrence
is affine in these four shared geometry variables. Optical denominators
depend only on `x_o`, not on source positions, gap, or screen distance.
Consequently, for every fixed optical point in the saved optical box,

    Phi_g(x_o,x_g) = Phi_g(x_o,0) + D_g Phi_g(x_o) x_g

holds for arbitrary real geometry in the algebraic optical extension.
Nonphysical traversal points in that extension are not claimed physical;
using the extension only strengthens this necessary-condition argument.

The saved unweighted self-map rows give `|Phi_g(x_o,0)| <= s_g`, uniformly
over the same observation error. The derivative's geometry block is
independent of `x_g`, so the saved `K_gg` bounds it even outside the local
geometry box. Any compatible system satisfies

    |x_g| <= s_g + K_gg |x_g|.

The principal submatrix inherits a verified weighted contraction. Exact
rational solution of `(I-K_gg)v=s_g` gives normalized upper bounds

| Geometry coordinate | Upper bound, decimal display |
| --- | ---: |
| b_x | 0.15529138905741785 |
| b_y | 0.00893062251170667 |
| g | 0.21949487594938774 |
| d | 0.35614290879604077 |

All are strictly below one, as checked on their exact rational values by
`cylinder_certificate.py`. Thus every compatible physical system whose
fourteen optical coordinates lie in the saved optical box has ALL geometry
inside the original full18 box, even when its geometry was initially allowed
anywhere in the original prior. The stronger saved componentwise uncertainty
then applies. This excludes a genuine exterior cylinder portion without any
new optical evaluation. It leaves systems with exterior optical coordinates
unresolved.

## A coupled replacement for scalar source elimination

The imported `geometry_circuits.md` starts from independent scalar source
relations `F_k=A_k p+B_k+C_k g+E_k d`, one per observed axis, with `A_k>0`.
That premise must NOT be substituted for coupled vector source transport:
each observed coordinate generally depends on both source coordinates. The
four-variable affine LP in `profiled_box_exclusion.md` and `joint_lp.py`
correctly preserves that coupling.

There is a valid vector analogue using one shared anchor error. At fixed
optics write the two-component observation as

    F_k = A_k b + u_k g + v_k d + c_k,

where `A_k` is a two-by-two matrix and `b=(b_x,b_y)`. For one prism, let
`u` be its exit-plane slope, `v` its internal ray slope, and `w` its outgoing
air-ray slope. Its source transfer matrix is

    T = (I-w u^T)(I-v u^T)^(-1),
    det T = (1-u^T w)/(1-u^T v) > 0

on the strict physical branch. Both factors are positive normal/axial
ratios. The total source matrix is a product of these transfers, so every
anchor sample has `D=det A_s>0`. This is a pointwise strict fact, not a uniform
lower bound over critical-boundary boxes.

Put `J=adj(A_s)` and retain ONE common two-vector `e_s` with each coordinate
in `[-eta,eta]`. Compatibility at the anchor gives

    b = J(y_s+e_s-u_s g-v_s d-c_s)/D.

For every sample define

    W_k = A_k J,
    U_k = D u_k-W_k u_s,
    V_k = D v_k-W_k v_s,
    z_k = D(y_k-c_k)-W_k(y_s-c_s).

All observation constraints are exactly equivalent, at fixed physical
optics, to the affine slabs

    |z_k-U_k g-V_k d-W_k e_s| <= D eta

componentwise, plus `|e_s|<=eta`. The source prior is exactly

    -5D <= J(y_s+e_s-u_s g-v_s d-c_s) <= 5D.

The original gap/distance bounds remain. Every affine traversal inequality
can be substituted and multiplied by the positive D, retaining its strict
direction. Thus the complete conditional geometry problem is an LP with four
variables `(g,d,e_sx,e_sy)` and mixed strict/weak rows. No separate anchor
error is introduced per sample. No division by a possibly tiny determinant
appears in the resulting rows.

For bounded optical regions these pointwise identities yield necessary LP
relaxations only after ALL coefficient uncertainties have been paid for.
For a row `a(x)^T z+c(x)<=0`, choose certified midpoint/radius enclosures;
if `|z_j|<=M_j`, every feasible point satisfies

    a_mid^T z+c_mid - radius(c) - sum_j radius(a_j) M_j <= 0.

The shared anchor error variables have `M_j=eta`, whereas direct source
variables have `M_j=5`. This may reduce some support penalties, but other
coefficient variations remain. No measured improvement or full-prior
localization is claimed.

## Sparse certificates and the remaining global obstacle

For any finite set of valid lowered affine violations
`ell_i(z)=a_i^T z+b_i`, choose nonnegative rational weights summing to one.
Over a box `z=z_c+[-R,R]`, the exact lower bound on their weighted sum is

    sum_i lambda_i b_i + A^T z_c - sum_j |A_j| R_j,
    A=sum_i lambda_i a_i.

A strictly positive bound excludes the entire region. Equality also excludes
when a genuinely strict row has positive weight. A weak zero bound does not
exclude. This supports small replayable witnesses without claiming floating
stationarity residuals are zero. Four-dimensional weak LP infeasibility has
a certificate supported by at most five total inequalities; when geometry
box support is implicit, five explicit sampled rows need not be five total
rows. The existing engine preserves that distinction.

A natural interval enclosure of the full rectangular native optical prior
can cross zero optical divisors and critical radicands. The admissible weak
optical subset nevertheless retains the intrinsic positive axial and incoming
normal denominator margins proved in `theory/global_boundary_continuation.md`.
The outgoing critical normal can still vanish, and the full source-transport
determinant can approach zero. Strict positivity at one candidate does not
exclude those critical branches. The affine anchor formulation still needs
those branch conditions and a positive anchor determinant; on broad boxes
its coefficient enclosures may be too loose. The sagittal lift also
retains nonlinear unknown optics, shared upstream geometry, all branch
conditions, and the original record constraints. Neither representation
alone supplies a practical finite global cover.

Sound global completion still requires exclusion or certified enclosure of
every region outside the surviving local optical box, including critical
limits and disconnected components. The boundary and cylinder results above
reduce that obligation; they do not discharge it.
