> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md)

# A direct physical inverse at normal incidence

September 22, 2026. Research note. The full finite-scan T5 criterion is
unchanged and remains open. This note proves a small global inverse on a
specific physical stratum: **the incoming direction is known to be
normal to the flat entry plane**. It does not infer that direction from
the scan and does not exclude competitors of nonzero incidence.

The result uses eight signed frozen-slice response values, one strictly
monotone scalar equation, and explicit formulas. It preserves the
physical parameter relationships and never fits the 25 unrestricted
implicit coefficients. It treats zero lateral offset without division
by that offset. Its conditioning constants are explicit but are not
claimed to meet the native noise allowance. In particular, the small
curvature divided differences below expose a real sensitivity cost.

## 1. Physical model and even/odd separation

Use the variables of `LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md`, now
with `sigma=tau=0`. Let

    a=A^2,   m(u)=Au/sqrt(1-A^2u^2),
    t(u)=tan(arcsin(nAu)-arcsin(Au)),
    X(u)=d t(u)+Q[1-m(u)t(u)].                         (1)

Assume `0<|A|<1`, `n>1`, `d>0`, and choose four magnitudes
`0<u1<u2<u3<u4` for which both signs are on the transmitted forward
branch. The sign of A is either given by the established rotor
convention or recovered from the sign of the odd response.

The exact paired values give

    O_i=[X(u_i)-X(-u_i)]/2=d t(u_i),
    E_i=[X(u_i)+X(-u_i)]/2=Q[1-m(u_i)t(u_i)].          (2)

Thus the four odd values contain A,n,d and contain no Q. The coordinate
transformation

    x_i=O_i^2,    z_i=x_i/u_i^2                       (3)

has `0<x1<x2<x3<x4`. Indeed the absolute value of the outgoing angle is
strictly increasing with u. Writing s=|A|u, its derivative in s is

    n/sqrt(1-n^2s^2)-1/sqrt(1-s^2)>0.

## 2. The identity that removes all free polynomial coefficients

Set

    Y=d^2,  r_i=sqrt(x_i+Y),
    C=a(n^2+1),  D=2an sqrt(Y)>0.

Then the measured pairs satisfy the exact identity

    z_i=C(x_i+Y)-D sqrt(x_i+Y).                       (4)

To prove it, the unsquared physical Snell equation is

    t+m=n m sqrt(1+t^2).

Since n>1, its physical rearrangement gives

    m=O/[n sqrt(d^2+O^2)-d].

Use `1/(a u^2)=1+1/m^2`, multiply by O^2, and expand. The result is
(4). No output branch was discarded by squaring: the derivation uses
the physical square root and its positive denominator.

For distinct nodes write ordinary divided differences as

    z[i,j]=(z_j-z_i)/(x_j-x_i),
    z[i,j,k]=(z[j,k]-z[i,j])/(x_k-x_i).

The elementary square-root identities give

    z[i,j]=C-D/(r_i+r_j),
    B_ijk:=z[i,j,k]
          =D/[(r_i+r_j)(r_i+r_k)(r_j+r_k)]>0.        (5)

Consequently the data ratio R=B_123/B_234 satisfies

    R=Phi(Y;x)
      =[(r_2+r_4)(r_3+r_4)]/[(r_1+r_2)(r_1+r_3)].   (6)

## 3. A globally monotone distance readout

For fixed measured x, Phi is strictly decreasing for Y>0:

    d log(Phi)/dY
      =(1/2)(1/r_2+1/r_3)(1/r_4-1/r_1)<0.           (7)

Here `d log(r_i+r_j)/dY=1/(2r_i r_j)`. Also

    Phi(0;x)>1,    lim_{Y->infinity} Phi(Y;x)=1.

Thus R in `(1,Phi(0;x))` selects exactly one positive Y. Every exact
physical dataset meets this condition. Interval bisection needs no
initial parameter guess and excludes all other positive distances
within this known-normal-incidence model.

After solving (6), recover

    D=B_123(r_1+r_2)(r_1+r_3)(r_2+r_3),
    C=z[1,2]+D/(r_1+r_2),
    K=2 sqrt(Y) C/D=n+1/n>2,
    n=(K+sqrt(K^2-4))/2,
    a=D/[2n sqrt(Y)],  d=sqrt(Y),
    A=sign(O_1) sqrt(a).                             (8)

The branch n>1 removes index reciprocity. Then any one paired even
value gives

    Q=E_i/[1-m(u_i)t(u_i)],   t(u_i)=O_i/d.          (9)

The denominator is strictly positive on the transmitted forward branch:
if phi=arcsin(Au), theta=arctan(t), then

    1-mt=cos(theta+phi)/(cos(phi) cos(theta))>0.

In particular (9) is regular at Q=0. The remaining even values and the
constant term of (4) supply exact consistency checks; they were not
needed for the inverse.

**Theorem.** Within the class of normal-incidence transmitted forward
last-prism responses with `A!=0,n>1,d>0`, eight values at
`+/-u1,...,+/-u4` uniquely determine A,n,d,Q. The inverse is (3),(5)--(9)
and contains exactly one strictly monotone scalar solve.

Proof. Any compatible member of this physical class gives the same
O_i, hence the same x_i,z_i and R. Equation (7) forces the same Y.
Equations (8)--(9) force all remaining parameters. This includes Q=0
truths and Q=0 competitors. It does not address competitors whose
incoming direction is nonzero. QED.

## 4. Deterministic interval readout and explicit loss factors

Suppose each of the eight input values has absolute error at most
epsilon. The paired O and E then each have error at most epsilon.
For a measured odd value O_hat_i, a valid square enclosure is

    x_i in [max(0,|O_hat_i|-epsilon)^2,
            (|O_hat_i|+epsilon)^2].                 (10)

First verify that the four x intervals are strictly positive and
ordered. Define z_i=x_i/u_i^2 with the same x dependence. Evaluate the
divided differences by directed interval arithmetic, and require a
strictly positive lower bound for B_234. This supplies an interval
`R in [R_-,R_+]`. Keeping the shared x dependence or subdividing the
four-dimensional x box improves this enclosure; independent interval
overestimation remains valid. No probabilistic error interpretation is
used.

The signs of Phi's four node derivatives are explicit:

    Phi_x1<0,  Phi_x2<0,  Phi_x3<0,  Phi_x4>0.        (11)

For example,

    partial_x2 log(Phi)
      =[1/(r_2+r_4)-1/(r_1+r_2)]/(2r_2)<0;

the other signs follow directly from (6). Therefore ordered interval
corners give the exact componentwise bounds

    Phi_-(Y)=Phi(Y;x1_+,x2_+,x3_+,x4_-),
    Phi_+(Y)=Phi(Y;x1_-,x2_-,x3_-,x4_+).             (12)

Intersect a declared positive distance prior with

    Phi_-(Y)<=R_+,   Phi_+(Y)>=R_-.                 (13)

Each inequality is solved by a monotone scalar root or an endpoint
test. The surviving interval encloses every compatible normal-incidence
physical candidate globally. Equations (8)--(9), evaluated with outward
rounding and positive denominator checks, propagate it to all four
parameters. If a denominator check fails, the result is inconclusive;
it does not justify discarding a physical branch or claiming a bound.

For fixed exact x and `0<Y<=Y_max`, (7) gives the explicit slope margin

    -Phi_Y >= (x4-x1)/[2(Y_max+x4)^2].               (14)

Indeed Phi>1, `1/r2+1/r3>=2/r4`, and
`1/r1-1/r4=(x4-x1)/[r1 r4(r1+r4)]>=(x4-x1)/(2r4^3)`.
Thus a scalar residual e at a candidate Y bounds its distance from the
true root by `2(Y_max+x4)^2 |e|/(x4-x1)`, on a common prior interval.
Node uncertainty must additionally be included using (12); (14) alone
does not account for noisy x.

One can make every denominator margin depend only on explicit physical
class bounds. Suppose `a>=a_min>0,n>=n_min>1,d>=d_min>0` and
`d<=d_max, |O_i|<=O_max`. With

    g=d_min sqrt(a_min)(n_min-1),
    r_max=sqrt(d_max^2+O_max^2),

the angular derivative above is at least `|A|(n-1)`, so

    x_j-x_i >= g^2(u_j^2-u_i^2),
    B_ijk >= a_min n_min d_min/(4 r_max^3).          (15)

The second bound follows directly from (5) and D=2and. These are
positive explicit norming margins for this stratum. They do not imply
that a specified epsilon is small enough: divided-difference formation,
the distance-root factor (14), and n's inverse factor
`dn/dK=n^2/(n^2-1)` all enter the propagated error. Small wedges make
these constants poor even when exact global uniqueness holds.

## 5. An optional five-value inverse when Q is resolved

If Q!=0 is resolved and a zero-tilt value is available, two magnitudes
suffice. Normal incidence gives Q=X(0). Define

    y_i=[Q-E_i]/(Q O_i)=m(u_i)/d,
    f_i=u_i^2/y_i^2=d^2/a-d^2 u_i^2.

For two distinct magnitudes,

    d^2=(f_1-f_2)/(u_2^2-u_1^2),
    a=d^2/(f_1+d^2 u_1^2),
    n=[t_i+m_i]/[m_i sqrt(1+t_i^2)].                (16)

This uses exactly `X(0),X(+/-u1),X(+/-u2)`. It is an exact smaller
protocol, but division by Q makes it inappropriate near zero offset.
The eight-value theorem deliberately avoids that singularity.

## 6. Incidence can be inferred if Q=0 is known

There is an exact extension beyond an initially known normal direction,
provided zero offset is imposed on **all** competitors. At one nonzero
magnitude the two unsquared Snell equations give

    2 sigma=sin(theta_+)+sin(theta_-)
              +m[cos(theta_+)-cos(theta_-)].        (17)

When Q=0, `X(+/-u)=d tan(theta_+/-)`. A single exactly odd pair therefore
gives `theta_-=-theta_+`, and (17) forces sigma=0. Consequently **four
positive values and one matching negative value suffice** to determine
A,n,d within the Q=0 physical class whenever that one pair is odd. The
four positive values supply the O_i of Sections 2--3 after normal
incidence has been established. Non-normal Q=0 competitors are excluded,
even though incidence was not assumed known initially.

The inference also has an explicit finite-error bound. Set

    beta=(theta_++theta_-)/2,
    delta=(theta_+-theta_-)/2,
    phi=arcsin(Au),   gamma=delta+phi,   w=cos(phi).

The physical branch gives `cos(gamma)>0` and

    sigma=sin(beta)cos(gamma)/w,
    e_t=[tan(theta_+)+tan(theta_-)]/2
       =sin(beta)cos(beta)/[cos(theta_+)cos(theta_-)].

Since `cos(theta_+)cos(theta_-)=cos^2(beta)-sin^2(delta)>0`,

    sign(e_t)=sign(sigma),   |sigma|<=|e_t|/w.

For Q=0, the measured even value is E=d e_t. If its measured value
E_hat has absolute error at most epsilon, then every compatible Q=0
candidate with `d>=d_min` and `|A|<=A_max` satisfies

    |sigma| <= (|E_hat|+epsilon)
                /[d_min sqrt(1-A_max^2u^2)].        (18)

This is an incidence bound; using the exact normal formulas at nonzero
sigma would still need a separately bounded forward perturbation.

Unknown Q prevents that parity inference. In the general-incidence
model write `t_e=(t_++t_-)/2`, `t_o=(t_+-t_-)/2`, and
`tau=sigma/kappa`. Directly averaging the two geometric factors gives

    ell_e=[1-m t_o-m^2 tau t_e]/(1-m^2 tau^2)>0,
    E=d t_e+Q ell_e.                                (19)

The positivity follows from each transmitted, forward, positive-
intersection geometric factor being positive. For any such angular
candidate, choosing `Q=-d t_e/ell_e` makes one pair exactly odd despite
nonzero incidence. Small nonzero incidence makes this required offset
arbitrarily small, so the phenomenon is not confined to large offsets.
This is an exact obstruction to deducing incidence from parity alone;
it is not a construction of a competing eight-value response. No
unknown-Q, unknown-incidence global monotonic inverse is asserted.

## 7. What this establishes, and what is still missing

This is a global structured inverse on a physical stratum, with a
one-dimensional monotonicity proof and a deterministic finite-error
enclosure procedure. It establishes that the free polynomial's very
poor conditioning is not an unavoidable algebraic step on that
stratum. It does not establish a useful native error tolerance, and
small physical curvature remains a possible severe loss.

The normal-incidence assumption is substantive when Q is unknown.
Neither paired odd data nor agreement with the reconstructed normal
model excludes a non-normal competitor under the eight-value theorem.
Section 6 removes the incidence assumption only within the known-Q=0
submodel. Nor do the existing 200 moving-scan samples supply these
frozen-state values. Recovering or bounding incidence with unknown Q,
globally excluding the full physical competitor family, and transferring
the actual finite record remain obligations of the original problem.
No solver battery, archived-case recovery, or statistical argument is
part of this result.

An independent algebraic audit checked (4), the square-root divided
differences (5), the derivative (7), and the normal-incidence scope.

## 8. Reproducible finite-error control

`python experiments/structured_last_prism_control.py` checks the core
algebraic identities with SymPy, reproduces the exact rational physical
noise obstruction in `STRUCTURED_SLICE_NOISE_AUDIT_2026_09_22.md`, and
implements the outward-rounded enclosure procedure above. It uses only
rational arithmetic and square roots from `risley_lattice/ivx.py`, under
that module's deterministic A-fp contract; no libm or BLAS assumption
enters this interval control. An independent code review checked that
the monotone exclusions retain every compatible normal-incidence candidate.

The one fixed synthetic instance is A=1/5,n=3/2,d=100,Q=2, using magnitudes
1/4,1/2,3/4,1 and distance prior [50,200]. Exact-forward enclosures are
enlarged by the stated absolute observation allowance. This simple
implementation gives d radii approximately 3.43e-4 at zero additional
allowance, 1.68e-3 at 1e-12, and 0.134 at 1e-10. At allowances 1e-8 and
1e-6, propagation becomes inconclusive. The nonzero width at zero
allowance includes binary64 outward-rounding loss.

These are conservative enclosure widths of this implementation, not
physical lower bounds or a noise threshold for the model. They show why
the exact inverse alone must not be reported as a useful native-noise
solution. The separate compensated-family result is a genuine finite-error
lower bound for another slice. Results are saved in
`experiments/results/structured_last_prism_2026_09_22/control.json`.
