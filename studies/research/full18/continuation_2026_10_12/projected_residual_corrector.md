# Freeze the observation projection, then correct the exact optical residual

Date: October 12, 2026. Mathematical derivation, followed by the separate
[passing fixed-box certificate](curvature_certificate/README.md).

## Result and scope

The local iteration does not have to evaluate the algebraic reversion away
from its center. Its first-order observation projection can be frozen, giving
an exact-forward chord map with the same center derivative and first-order
noise response as the existing automatically preconditioned algebraic
corrector at a compatible center. The resulting local certificate needs
only the exact optical map and its projected curvature. It does not need
off-image lag, polynomial-root, confluent-fit, or bivariate inverse domains.

This bypasses the particular lag-domain obstruction recorded in revision 13.
The derivation alone does not prove that the replacement curvature bound
passes; the subsequent interval computation now does, using integrated
Taylor bounds and weighted contraction on the unchanged box. Neither result
finds a candidate from unknown observations, excludes remote branches, or
makes the complete global inverse computationally practical. It is a specialized use
of the established frozen Newton/chord and validated inverse constructions,
not a new general inverse-function theorem.

The existing exact finite inverse, the native uncertainty decision, and their
global completeness are unchanged. The following concerns the coupled
full-vector model only.

## 1. Why the algebraic residual factors through the optical residual

Let F: Theta -> R^400 be the exact 200-sample coupled optical record, and
F1,F2 its degree-one and degree-two wedge Taylor records. Define

    U(theta) = (F1(theta), F2(theta)),
    E r = (r,r),
    R_i = F-F_i.

On a regular, fixed sign/label/alias/root chart, the algebraic reversion A
obeys A(U(theta))=theta. Its original corrected map is

    T_y(theta) = A(y-R1(theta), y-R2(theta)).

Write r=y-F(theta). The two inputs are exactly U(theta)+E r. Whenever the
segment U(theta)+t E r, 0<=t<=1, stays in this C^1 chart, the fundamental
theorem of calculus gives

    T_y(theta)-theta = B(theta,r) r,
    B(theta,r) = integral_0^1 DA(U(theta)+t E r) E dt.       (1)

This is an identity, not a Taylor truncation. The segment hypothesis is
needed to derive (1). It will not be a domain hypothesis for the new map.

At a compatible center y0=F(theta0), put

    B0 = DA(U(theta0)) E = A_s(U(theta0))+A_w(U(theta0)).

Differentiating A(U(theta))=theta also gives

    A_s DF1 + A_w DF2 = I18,
    D_theta T_y(theta0) = I18-B0 DF(theta0).              (2)

Thus the derivative of the old corrector is determined by a particular
18-by-400 projection of the exact optical Jacobian. The size of that
derivative does not by itself measure loss of optical identifiability.

## 2. The new exact-forward map

Fix a candidate theta0 and an invertible native scale S. Write

    x = S^-1(theta-theta0),
    f(x) = F(theta0+Sx),
    J0 = Df(0) = DF(theta0) S.

Choose a fixed 18-by-400 matrix C with

    C J0 = I18.                                         (3)

The proposed map, with the same original real-coordinate measurement
perturbation h, is simply

    Phi_h(x) = x + C [y+h-f(x)].                         (4)

It has the identities

    D_x Phi_h(0) = 0,
    D_h Phi_h(x) = C,
    D_x D_h Phi_h = 0,
    D_h^2 Phi_h = 0,
    D_x^2 Phi_h(x) = -C D^2 f(x).                       (5)

The zero center derivative holds for every nominal y, including an
imperfectly fitted candidate. It follows from (3), independently of the
center residual. Every compatible system f(x)=y+h is a fixed point.
A fixed point establishes only C[f(x)-y-h]=0; all 400 original residuals
must still be checked to establish full compatibility.

Each iteration uses one exact optical forward evaluation and multiplication
by a fixed 18-by-400 matrix. It requires no polynomial or bivariate root
solve, wedge-Taylor evaluation, or off-image inverse evaluation. For a
fixed prism and parameter count, this uses a number of arithmetic/analytic
primitive operations proportional to the sample count. This is an
operation-count observation, not a measured runtime or bit-complexity bound.

### Exact comparison with the existing automatic chord

At the compatible center of Section 1, define

    Bhat0 = S^-1 B0,
    Q0 = I18-Bhat0 J0,
    P = (I18-Q0)^-1 = (Bhat0 J0)^-1.

If this inverse is certified, choose

    C = P Bhat0.                                        (6)

Then (3) follows exactly. The old scaled, preconditioned algebraic chord
and (4) have the same center value, the same zero state derivative, and
the same record derivative C. Their fixed-point first-order noise
sensitivities at the compatible center are consequently also equal to C.
Their higher derivatives and their off-center fixed points can differ.
No equality of their full nonlinear maps or spurious projected roots is
claimed.

The saved center certificate in revision 13 establishes existence of the
inverse in (6) at its specified witness. It does not already provide a
new useful curvature or noise norm for (4). Away from a compatible center,
the identity linking the old Q0 to (6) must not be assumed; construct C
directly from J0 instead.

## 3. Constructing C without any algebraic reversion

Any full-column-rank J0 admits (3). One can propose C0 by QR/SVD, select
a nonsingular 18-row submatrix, or solve linear programs for its rows.
These are finite linear-algebra tasks at a candidate, not an eighteen-
parameter nonlinear recovery solve.

For a numerical proposal C0, certify an outward bound

    ||I18-C0 J0||_infinity <= e < 1.

Then C0 J0 is invertible and the exact frozen matrix

    C = (C0 J0)^-1 C0                                  (7)

satisfies (3), with

    ||C||_infinity <= ||C0||_infinity/(1-e).

The inverse in (7) must be enclosed or represented exactly. A finite
numerical approximation is not silently assigned zero center defect.

For real independent observation errors, a useful proposal is the
rowwise linear program

    minimize sum_k |c_(a,k)|
    subject to c_a J0 = e_a^T.                         (8)

With exact coefficients these independent row problems minimize each
output's linear worst-case noise amplification, and their maximum
minimizes the matrix infinity norm among exact left inverses. A floating
LP solution is only a proposal and needs the verification/correction in
(7). That correction need not preserve exact LP optimality. Minimizing
noise alone need not minimize projected nonlinear curvature; both must
be checked. No statistical noise model is used.

All choices are frozen for the complete state box and measurement family.
Recomputing the projection at every point would define a different map
and require its additional derivatives.

## 4. A simpler finite radius/noise certificate

Assume f is C^2 on the convex closed box ||x||_infinity<=rbar and that this
box satisfies every original prior, transmission, and traversal guard.
Fix C satisfying (3). Certify

    Y >= ||C[y-f(0)]||_infinity,
    L >= ||C||_(infinity <- infinity),
    H >= sup_(||x||<=rbar) ||C D^2f(x)||_(infinity,infinity -> infinity).

The curvature norm is the norm of the projected Hessian itself. Bounding
||C|| times an unrelated scalar Hessian norm is valid but may discard
decisive cancellations. Bounds for H are discussed in Section 5.

For 0<r<=rbar and ||h||_infinity<=epsilon, sufficient tests are

    Y + L epsilon + (H/2) r^2 <= r,
    q = H r < 1.                                      (9)

Proof: (5) and Taylor's theorem at x=0 give

    ||Phi_h(x)|| <= Y+L epsilon+(H/2)||x||^2.

Integrating the projected Hessian along the segment from 0 to x gives
||D_x Phi_h(x)||<=H||x||<=q. Hence Phi_h maps the box into itself and
contracts there. Banach's theorem gives one projected fixed point for
each h. Every fully compatible physical system in the box equals that
fixed point. A projected fixed point may be incompatible with the full
record, so the theorem alone does not establish physical existence.

For a fixed approximate C whose center defect is bounded by Z<1,
replace (9) with

    Y+L epsilon+Zr+(H/2)r^2 <= r,
    q = Z+Hr < 1.                                     (10)

Here Y,L,H are computed for that actual fixed approximate matrix.
In particular, C may be a frozen rational matrix obtained by rounding a
numerical proposal; its arithmetic entries are then exact, while J0 and
the optical derivatives are enclosed. This version needs no exact
implementation of (7).

The important simplification is exact: the two mixed/noise curvature
constants needed by the algebraic corrector vanish, because (4) is
affine in the shared observation error. No inverse-chart envelope is
required as epsilon varies.

For an actual finite-precision recovery task, epsilon is the supplied
measurement/rounding allowance. It must be tested at that allowance;
reducing it after a failed certificate does not solve the original
input-precision problem. Keeping epsilon symbolic here supplies a
conditional theorem, not freedom to improve the observations.

### Unchanged native box and delivered accuracy

For the existing prescribed box S=0.001 I18 and r=1, a compatible center
has Y=0. The noiseless sufficient condition reduces to H<1. With a
positive noise allowance, (9) additionally requires

    L epsilon + H/2 <= 1.

Neither H<1 nor a positive admissible epsilon has been evaluated here.
The previously failed lag bound is absent from these conditions; the
exact optical projected-curvature obligation replaces it.

The fixed points obey the deterministic sensitivity bound

    ||xhat(h)-xhat(0)|| <= L||h||/(1-q).                (11)

For an actual nominal iterate xbar in the box,

    ||xbar-xhat(h)||
      <= [||xbar-Phi_0(xbar)|| + L epsilon]/(1-q).      (12)

Use an outward residual bound in (12), including finite evaluation error.
Multiplying by row a of |S| summed over its columns gives the native
coordinate error. A certified box of half-width 0.001 alone does not
prove that two arbitrary points inside differ by at most 0.001. Equation
(12), or a sharper enclosure, supplies the separate delivered-accuracy
test. It encloses all compatible systems in the box even when the nominal
projected fixed point is not itself compatible.

## 5. Curvature can retain the already established optical structure

The exact affine geometry identity remains available:

    F_k(z,u) = Pi_k(z) (1,u_1,u_2,u_3,u_4)^T,

with fourteen optical coordinates z and four independent geometry
coordinates u. Fixed projection by C preserves it. Therefore every pure
geometry second derivative vanishes. For block-diagonal native scaling
that keeps optical and geometry directions separate, a componentwise
certificate for H needs only optical-optical and optical-geometry
derivatives. General mixed scales require their full chain rule.

Explicitly, for independent native optical half-widths r_i and geometry
half-widths s_b, take S=diag(r_1,...,r_14,s_1,...,s_4). If M_(a,i,j)
and N_(a,i,b) enclose the absolute native optical-optical and
optical-geometry derivatives of output a of C F on the box, then

    H = max_a [sum_(i,j) r_i r_j M_(a,i,j)
                + 2 sum_(i,b) r_i s_b N_(a,i,b)]        (13a)

is a valid choice of the curvature upper bound. The geometry block has
no s_b s_c term. The same construction can keep
separate output/block radii instead of collapsing early to one scalar
H. The derivatives in M,N already contain the fixed output projection C;
they are not independent samplewise bounds multiplied afterward by |C|.

For example, if outward arrays h_(a,i,j) bound the absolute entries of
the projected normalized Hessian (C D^2f)_(a,i,j) on the box, then

    H = max_a sum_(i,j) h_(a,i,j)                      (13)

is a sufficient upper bound. Form the actual signed C-weighted derivative sums before
bounding them. Common parameter Taylor models, affine geometry blocks,
and the finite wedge Laurent part with a guarded remainder are possible
ways to retain correlation. Independent per-sample intervalization
followed by C remains sound but can be loose.

Unlike the unevaluated projected-lag construction, the final required
object is now the projected second derivative of F, with no auxiliary
fourth wedge derivative forced by the form of the theorem. One can use
a higher-order wedge expansion to sharpen it, but that is an optional
enclosure method rather than a logical prerequisite.

## 6. What this advances, and what remains

Revision 13 had a certified physical box and chord inverse at its center,
but could not continue through its full-box lag-domain bound. The new
map is well-defined on that physical box without that lag branch. It
reuses the center projection in principle, or replaces it with any
verified exact-Jacobian left inverse. It also removes root-solving work
from every subsequent local correction.

The bounded numerical task has subsequently been completed in
[curvature_certificate/](curvature_certificate/README.md): a frozen C,
signed projected Taylor terms, and an interval remainder give a passing
self-map and weighted contraction on the unchanged physical box at the
same working eta=1e-8. The earlier coarse scalar sufficient test is not
asserted to pass. Candidate discovery, ambiguity-complete global coverage, exceptional/critical
regions, and all 400 compatibility constraints remain separate duties.
The algebraic inverse is still useful for discovery and branch handling;
it need not also serve as the local iterative off-image extension.

Sources: ../theory/quantitative_algebraic_correction.md,
../theory/principled_corrector_acceleration.md,
../theory/native_chord_corrected_record_envelope.md, and
../theory/correlation_preserving_lag_certificate.md. These imported
sources were read as preserved evidence and were not edited.

The companion [verify_reformulations.py](verify_reformulations.py) checks
abstract algebraic identities for the tangent/noise comparison and the
vanishing mixed/noise Hessians. It is supplemental mathematical checking,
not an evaluation of this optical curvature bound, an optical recovery
trial, or a certificate for the specified witness.
