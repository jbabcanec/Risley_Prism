> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md)

# Source-normalized residuals with a fixed moment metric

This is an exact mathematical follow-up to the v9 source-covariance route.
No optical point, record, coefficient expression, derivative enclosure or
contractor is evaluated. The controls use free identities and explicitly
nonoptical rational examples. Frozen v1-v9 files are unchanged.

The useful new statement is a regional, data-dependent derivative and noise
criterion. Normalizing by the original affine source gain removes every
source-estimator derivative from the wedge moments, including at clipping
transitions. A fixed unweighted design covariance replaces the variable
atan weights. A remaining error is proportional to the source-normalized
residual and to a logarithmic gain derivative. It must be bounded on the
entire convex region, not only at compatible points.

## 1. Prior results and the exact source readout

`OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md` already proves source positivity,
the exact intersection of per-row source intervals, the two-dimensional
geometry polygon, and the deterministic minimax residual. Its equations
(4)-(9), and the zero-gain extension in `ATTACK_GLOBAL_EXCLUSION_2026_09_17.md`,
already contain pairwise source cancellation. The later output geometry
bridge and cofactor programs preserve those cancellations in shared graphs.
None of those projection or completeness results is claimed as new here.
`source_first_contraction.py` also already analyzes source clipping and
feedback for a different fitted-feature map.

First fix the supplied outer hardware and all rotor coordinates, as in the
conditional inner inverse. Let d>0 be fixed, let u_k be the fixed three-vector
of X rotor cosines, and set v_j=c_j*sin(ax_j) with fixed c_j>0. On the original
branch write

    F_k(v,p)=B_k(v)+p*G_k(v),       G_k>0.

For exact stored data Y and deterministic error allowances define

    r_k(v;Y)=(Y_k-B_k(v))/(d*G_k(v)),
    z_hat(v;Y)=clip(<r>, [p_L/d,p_U/d]),
    u_bar=<u>,   u_tilde=u-u_bar,
    Psi(v;Y)=-<u_tilde*r>.                              (1)

Angle brackets mean the exact finite sample average. The source estimator
is an explicit formula; there is no scalar inverse or bisection. Noise-free
compatibility implies every r_k=p/d, hence Psi=0 and z_hat=p/d. For noisy
data, z_hat is only a diagnostic estimator and is never a replacement for
the full compatible source interval. Clipping remains at the original
native endpoints, and an endpoint estimate does not imply a record fit.

Crucially Psi=-<u_tilde*(r-z)> for ANY scalar z, since <u_tilde>=0. Thus every
derivative of z(v) cancels identically. No source-clipping branch parameter
or derivative of an implicit inverse enters the following identity.

## 2. Exact derivative identity before independent bounds

For any retained z, put

    kappa_kj(v,z)=F_{s_j,k}(v,d*z)/(d*c_j*G_k(v)),
    l_k=grad_v log(G_k),        rho_k=r_k-z.

As s_j=u_kj*v_j/c_j, direct differentiation of the quotient in (1) gives

    D_j Psi_i
      = <u_tilde_i*u_j*kappa_j(v,z)>
        + <u_tilde_i*rho*l_j>.                          (2)

Use z=z_hat for the quantitative bounds below. The identity does not
differentiate z_hat: both terms on its right depend on z, but that dependence
cancels exactly. It is valid at source-clipping transitions as well as away
from them. The map Psi itself is smooth wherever the original B,G are smooth
and G>0, regardless of clipping.

Let H=<u_tilde*u_tilde^T>=<u_tilde*u^T>. If kappa=1 and rho=0, (2) is exactly
H. More generally it is H plus a ratio-error term and a residual-times-gain
term. The atan denominator and the variable slope S=G/(1+(beta+zG)^2) never
appear. Nevertheless separately enclosing those last two terms can still
lose their mutual cancellation; the example below demonstrates this.

## 3. A finite-data whole-region criterion

Let V be a convex compact wedge rectangle. All supplied hardware and rotors
are held fixed. Assume the original branch is smooth on V and G>=G_min>0
for every sample and native source. For the fixed record Y, require certified
bounds on ALL v in V:

    H >= g*I,           <u_j^2> <= h,
    |kappa_kj(v,z_hat)-1| <= a_j,
    |rho_k(v,z_hat)| <= epsilon,
    <||l_k(v)||^2> <= ell^2.                            (3)

The actual separated-rotor design permits g=gamma/2=9/25 and h=211/400.
Define

    b=sqrt(h*sum_j a_j^2)+epsilon*ell.

If b<sqrt(g), then (2) proves the explicit uniform bounds

    sym(D Psi) >= m*I,  m=g-sqrt(g)*b>0,
    ||D Psi|| <= L,     L=3h+sqrt(3h)*b.                (4)

For a design with w wedge coordinates, replace 3h by w*h. To prove (4), for
a direction x set A=x^T H x. Centered Cauchy-Schwarz bounds the ratio-error
quadratic form by sqrt(A)*sqrt(h*sum a_j^2)*||x||, and the last term of (2)
by sqrt(A)*epsilon*ell*||x||. Since A>=g||x||^2, the lower bound follows.
The operator upper bound follows from ||H||<=3h and the same two bilinear
Cauchy inequalities. A sharper implementation can bound
<rho^2*||l||^2> directly in place of epsilon^2*ell^2.

This criterion has NO S_max/S_min factor. It does not say source-gain
variation is harmless: G_min controls data normalization, log(G) derivatives
and the regional residual still need valid bounds. In particular, small
noise at compatible points does not by itself give epsilon over the entire
convex hull between them. Verifying (3) only on a disconnected compatible
set would not establish global strong monotonicity. No such optical bounds
are evaluated or certified by this note.

Given (4), the established projected step

    v_next=Proj_V[v-alpha*Psi(v;Y)]

contracts with squared factor at most 1-2alpha*m+alpha^2*L^2 for
0<alpha<2m/L^2. Its unique variational-inequality point need not satisfy
Psi=0 or fit any record. Original physical and full-record acceptance remain
separate. This uses the existing strong-monotone operator theorem, not a new
iteration principle.

## 4. Deterministic noise and source endpoints

Suppose a physical point (v_star,p_star) in this same supplied fiber obeys
per-axis RMS coordinate error <=eta, or the stronger per-coordinate bound
<=eta. Compatibility implies r-p_star/d=e/(dG), so

    ||Psi(v_star;Y)|| <= sqrt(3h)*eta/(d*G_min).         (5)

The matrix bound behind (5) is ||<u_tilde*f>||<=sqrt(||H||)*RMS(f).
No probabilistic assumption is used. If (4) holds for the OBSERVED map on
the whole V, its projected fixed point v_hat therefore obeys

    ||v_hat-v_star|| <= sqrt(3h)*eta/(d*G_min*m).        (6)

The same reasoning bounds the diameter of all eta-compatible wedge points
by twice the right-hand side. This comparison needs neither an exact noisy
feature root nor physical feasibility of the projected fixed point.

At fixed wedges, the clipped normalized mean source estimate obeys

    |p_hat-p_star| <= min(p_U-p_L, eta/G_min).          (7)

For heterogeneous row errors an exact sup bound is <eta_k/G_k>, and an RMS
bound uses sqrt(<G_k^(-2)>). With the seven-degree all-domain gain floor
G_min=(16/145)^3, the simple physical source-noise factor in (7) is
145^3/16^3=3048625/4096, versus the conservative 2^21 factor for the v9 atan
raw-mean inverse. The sharper rational v9 floor contains exactly the extra
factor 1+41^2=1682. This is a quantitative specialization of the old affine
source formula, not a new source-feasibility theorem.

For movement in v, (2)'s quotient identity also gives a clipped source
Lipschitz bound

    ||D z_hat|| <= ||u_bar||+b = L_z

almost everywhere, and globally by clipping a smooth bounded-gradient
mean. Thus physical source error after wedge movement is bounded by
eta/G_min+d*L_z*||v_hat-v_star||, capped by native width when both estimates
are in the native interval. Independent numerical error in normalized data
or moments must be added explicitly; the theorem assumes exact Y and valid
deterministic physical error allowances. Rotor, glass or geometry mismatch
cannot be silently treated as zero in this fixed-fiber statement.

## 5. An exact nonlinear family distinguishing the criteria

This example is deliberately nonoptical, with TWO wedge coordinates. Take
the four sign rows u=(+/-1/2,+/-1/2), V=[-1/4,1/4]^2, t_k=u_k.v, and positive
opposite-pair gains a_k equal to 1/64 on the equal-sign pair and 1 on the
opposite-sign pair. Set

    G_k=a_k*(1+t_k^2)^2,   B_k=d*G_k*t_k,   Y_k=0.

Use any fixed d>0 and a symmetric native-shaped source interval containing
zero. Exactly r=-t, <r>=0, z_hat=0 and Psi=(1/4)*v on ALL V. For the atan
map, opposite rows also give a raw-mean source solution z=0, so both routes
use the same source in this example.

The relative slopes satisfy |kappa_j-1|<=4/17, epsilon<=1/4, and
ell<=8sqrt(2)/17. Therefore b<=4sqrt(2)/17<3/8, g=h=1/4, and (4) proves
m>1/16 (the exact value is 1/4). On the other hand, at v=0 the atan source
slopes have ratio 64. Their required independent ratio-window test has
eta_window^2 >= 64*2*(4/17)^2=2048/289>7 and cannot pass. This is a strict
improvement of these two sufficient WINDOW criteria for one nonlinear
family, not dominance over the exact v9 covariance criterion: that exact
criterion may also succeed by retaining its own correlations.

In (2), the two error terms cancel identically for this family. The source-
normalized quotient therefore provides a useful collection target before
independent derivative windows. This is not a canonical-prism realization,
a native 200-time rotor design or a seven-degree inversion certificate.

## 6. What transfers to a full18 regional exclusion

When all nonlinear hardware and rotors remain unknown, the fixed inner
design above must NOT be frozen. In particular derivatives of u(q), its
centering and any changing geometry scaling would otherwise be omitted.
Instead keep the original exact affine row

    F_r=beta_r(q)+T_r(q)*d+J_r(q)*g+K_r(q)*p_axis.

On a regional box with verified K_r>0, define the source estimate

    R_r=(Y_r-beta_r-T_r*d-J_r*g)/K_r.

Every compatible point satisfies |R_r-p_axis|<=eta_r/K_r. For ANY fixed
weights lambda summing to zero within one axis,

    |sum_r lambda_r R_r| <= sum_r |lambda_r|*eta_r/K_r. (8)

The left side remains affine in the SAME unknown d,g; both sources remain
their complete native interval intersections. Convex averages alpha>=0,
sum alpha=1 also give necessary native endpoint bands for sum alpha_r R_r,
widened by sum alpha_r eta_r/K_r. More strongly, retain the old exact per-row
intersection and pair inequalities. Sources on different axes cannot be
canceled with one common constant.

Equation (8) is a positive row rescaling/combination of the old projection,
not a stronger exact feasible-set characterization. A normalized five-row
cofactor inequality is likewise the original one multiplied by a positive
product of reciprocal gains; it is not a new circuit theorem. Its potential
value is a sharper expression/derivative organization before regional
enclosure. Positive gain floors, original source fingerprints, exact row
order, observation frame, native priors and extra source restrictions must
be bound when a future compiler uses it. At zero gains or outside the
regular region, retain the original division-free affine/cofactor fallback.

No normalized optical compiler or controller is implemented here. Useful
actual whole-region bounds in (3), full18 confinement and physical recovery
remain open. The accompanying controls verify the new derivative, criterion
constants, deterministic norm identities and generic cancellation only.
