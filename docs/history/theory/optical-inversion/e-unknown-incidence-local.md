> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/E_unknown_incidence_local.md)

# E. An explicit local seven-parameter modulus; global target open

2026-09-29. This note proves a local result with unknown incidence and
unknown offset on both axes. It does not solve target E over the native
prior. The box below is extremely small; calling it the required global
inverse would be incorrect.

The exact symbolic check is
experiments/p2_theory_2026_09_28/EF_symbolic_2026_09_29.py.
It manipulates formal series and rational matrices, with no optical
samples, observations, or solver calls.

## 1. Variables and features

Use the seven coordinates

    x=(A,n,D,sigma_x,q_x,sigma_y,q_y),
    D=d/100, sigma_a=sin(beta_a), q_a=Q_a/100.

Let f_a(u)=X_a(u)/100, with the normalized tilt u supplied by D's
plate-state reduction. Both axes have this same one-prism functional
form, even though one uses a cosine and the other a sine on the torus.
Write c_ka for its Taylor coefficients at u=0. Define

    H(x)=(c_1x,c_3x,c_5x,c_0x,c_2x,c_0y,c_2y).           (E1)

All seven physical parameters remain free. The fixed center is

    x0=(1/5,3/2,1,0,0,0,0).

## 2. Exact rank at normal incidence, including zero offset

At sigma=q=0, put

    b1=n-1,
    b3=(n-1)(n^2-n+1)/2,
    b5=(n-1)(3n^4-5n^3+7n^2-5n+3)/8.

These follow by expanding

    t(s)=s[n sqrt(1-s^2)-sqrt(1-n^2s^2)]
              /[sqrt(1-s^2)sqrt(1-n^2s^2)+n s^2].

The shape-feature block is (D A b1,D A^3 b3,D A^5 b5). Its Jacobian
with respect to (A,n,D) has determinant

    -A^8 D^2 (n-1)^4(n+1)(n^2-3n+1)/8.                 (E2)

It is nonzero for 0<|A|, D>0 and 1.3<=n<=1.8. The zeros of the last
quadratic are (3+-sqrt(5))/2, outside that index interval.

The even-feature block for each axis, with columns (sigma,q), is

    [ D,                         1             ]
    [ D(n-1)(3n-1)A^2/2,        -(n-1)A^2      ].         (E3)

To check it, at sigma=0 one has ell=1-mt and
partial_sigma t=w/(R v^2), whose constant and s^2 coefficients are
1 and (n-1)(3n-1)/2. At q=sigma=0, changes of shape have odd response;
changes of incidence or offset have even response. Thus the full
seven-by-seven Jacobian is block diagonal in the ordering (E1).

At x0 its determinant and inverse norm are exactly

    det J0=121/640000000000,
    B=||J0^(-1)||_infinity=88738.                        (E4)

This proves actual physical rank, not a conditional assumption that
a singular value is positive.

## 3. A proved complex neighborhood and derivative bound

For each complex parameter with |x_j-x0_j|<=Rpar=1/100 and |u|<=1,
use the same radicals as C, with incoming sine sigma and s=Au. Then

    |s|<=21/100, |w-1|<1/20,
    |Bglass-3/2|<21/1000, |Bglass|<153/100,
    |qSnell|<17/50, |Rexit-1|<3/25,
    |v-1|<1/4, |Tglass-3/2|<1/10.

Proof. The squared-argument perturbations about 1 and 9/4 obey the
right-half-plane square-root bound used in C. Specifically the glass
perturbation is at most 3/100+2/10000; division by 3/2 is less than
21/1000. Next qSnell=sigma*w+Bglass*s has modulus less than 17/50.
Its squared modulus is less than 3/25. Finally

    |v-1| < (3/25)(21/20)+1/20+(17/50)(21/100)<1/4,
    |Tglass-3/2| < (21/1000)(21/20)+3/40+21/10000<1/10.

All radicands and denominators are therefore holomorphic with the
physical branches at the center. Also |t|<4/5, |ell|<5/3, so

    |f_a(u)| <= (101/100)(4/5)+(1/100)(5/3)<1.           (E5)

Cauchy's estimate in u gives |c_ka|<=1 for every k. On the real parameter
cube of radius Rpar/2, Cauchy's estimate in the parameter variables gives
the uniform entrywise bound

    |partial_i partial_j H_l| <= 8/Rpar^2=80000=:M2.     (E6)

The factor 8 includes the factorial for a repeated second derivative.
All inequalities used above have slack, so closed contours are allowed.

## 4. Explicit local inverse theorem

### Theorem E1

On the closed real seven-dimensional cube

    B_r={x:||x-x0||_infinity<=r},
    r=1/(98 M2 B)=1/695705920000,                        (E7)

the map H is injective and

    ||x'-x||_infinity <= 2B ||H(x')-H(x)||_infinity.     (E8)

Proof. The cube is convex and inside the cube in (E6). Each Jacobian
entry changes by at most 7 M2 r; a row sum is at most 49 M2 r. Hence

    ||I-J0^(-1) DH(x)||_infinity <=49 B M2 r=1/2.

Integrate DH on the straight segment between x and x'. Its normalized
deviation from the identity has norm at most one half, proving (E8).
Every state on that segment belongs to the explicitly proved
holomorphic/physical neighborhood. QED.

This also gives a constructive inverse with feature errors. For any
estimated feature vector hhat, iterate

    x_(j+1)=projection_Br[x_j+J0^(-1)(hhat-H(x_j))].      (E9)

Coordinate clipping is nonexpansive in the infinity norm. The map in
(E9) is a contraction with constant at most 1/2, maps B_r to itself,
and converges from x0. If the true x is in B_r and its feature error is
at most eH, the limit satisfies ||xhat-x||<=2B eH. A finite iteration
has the additional bound 2r*2^(-j). This is a proved iteration on this
cube; it is not a claim of convergence from the full native prior.

## 5. Sup-norm data give a finite Holder modulus

Suppose both dimensionless response functions are known on [-1,1]
to per-value error e<=1/64. Set h=e^(1/6)/5 and use their values at
0,h,2h,...,5h. Invert V_jk=j^k, j,k=0,...,5, and divide coefficient
row k by h^k. Its row norms are exactly

    (1,256/15,80/3,44/3,10/3,4/15).

By (E5) the tail after degree five at a node is at most
(5h)^6/(1-5h)<=2e. Therefore the error of each required feature is at most

    eH<=250000 e^(1/6).                                 (E10)

Equations (E8)--(E10) give an explicit local Holder bound with unknown
incidence and offset. For two exact physical responses differing by
at most e, use twice the analytic-tail bound; this gives instead

    ||x'-x||_infinity <= (2500000 B/3) e^(1/6),          (E11)

also capped by the cube diameter 2r. At e=0 take the limit, or use the
exact Taylor coefficients, to obtain equality of parameters.

For native data allowance epsilon, e=epsilon/100 for a single response.
Convert D and q errors by multiplying by 100, and sigma errors by
180/[pi sqrt(1-sigma_max^2)]. Convert A to wedge angle in the same way.

## 6. What remains open

The box (E7) is too small to supply the unknown-hardware theorem in J.
Its membership is a strong prior premise, not a consequence of fitting
the scan. In particular it excludes nearly all native competitors.
No positive useful noise threshold follows from this result.

Still needed: a global modulus for the physical seven-parameter response
family on a substantial declared box, covering both signs of the wedges
after A's sign readout, all native incidences, and Q=0. This is not
replaced by this local result or by the existing ideal-record uniqueness.
The separate entering-ray interface is now proved in
E2_entering_ray_readout.md, on the upstream interval needed by F.
