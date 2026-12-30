# Projected correction on the unchanged native box

This is the theorem implemented by `taylor_certificate.py`. Numerical
success requires a saved passing certificate; the theorem alone supplies
no numerical verdict. All derivatives below are for the coupled vector
Snell model, with respect to the normalized coordinates.

## Fixed inputs and domain

The native order is

`N1,N2,N3,a1,a2,a3,phi1,phi2,phi3,n1,n2,n3,beta_x,beta_y,b_x,b_y,g,d`.

The original witness is

- `N=(1,7,49)/20` Hz;
- `a_i=(180/pi) asin(1/10)` degrees, `phi_i=0`;
- `n=(sqrt(17/8),sqrt(233/125),sqrt(13/5))`;
- `beta=((180/pi) atan(1/3),0)` degrees;
- `b=(1,2), g=3, d=100`.

Let `S=(1/1000)I`, `B=[-1,1]^18`, and
`f(x)=F(theta0+Sx)` using the original 200 ideal times `k/20`,
`k=0,...,199`, with sample-major x,y output order. Let `y0=f(0)`.
Every coordinate of the native box has exactly the original half-width
`1/1000`. No smaller box is substituted in the proof.

The saved whole-box optical enclosures verify every original prior,
transmission, non-grazing, and forward-traversal guard with a strict
positive margin. In particular the optical circuit is analytic on a
neighborhood of B, as required for the derivatives and integral Taylor
remainders below. The smallest recorded scaled exit discriminant is
greater than 0.7625.

The hard observation allowance is the unchanged working benchmark
`eta=1/100000000` per screen coordinate. Consider the entire family
`y0+h`, `||h||_infinity <= eta`. The nominal mathematical record is exact;
the allowed perturbation represents uncertain input. Computing nominal
constants and proof bounds at higher internal precision does not require
more precise observations.

Fix the saved 18-by-400 dyadic matrix C and define

    Phi_h(x) = x + C[y0+h-f(x)].

C is a numerical design frozen before verification. It need not be an
exact left inverse: the full interval bound on `E=I-C Df(0)` is charged.

## Preserve cancellation before bounding curvature

For each sorted multiindex alpha of order p=2,3,4, let

    b[a,alpha] >= |(C D^alpha f(0))_a| / alpha!.

The interval engine contracts signed sample coefficients first and takes
absolute values afterward. This preserves cancellations across the 400
observations. Set

    I_p[a] = sum_{|alpha|=p} b[a,alpha],
    K_p[a,j] = sum_{|alpha|=p} alpha_j b[a,alpha].

Repeated indices use their multiplicity factorials; these expressions
are exactly the Taylor-polynomial bounds on the original unit cube.

The radial interval engine supplies a nonnegative tensor R with

    R[a,i,j] >= sum_m |C[a,m]| sup_{z,delta in B}
                 |D^5 f_m(z)[delta,delta,delta,e_i,e_j]| / 3!.

It computes radial Taylor coefficients over second-order interval jets;
it does not estimate these derivatives by finite differences. In
particular, the base point ranges over the entire original box and the
radial direction independently ranges over the entire normalized cube.

Taylor's theorem applied to the Hessian along `t*x` gives

    C D^2 f(t*x) = C D^2 f(0) + t C D^3 f(0)[x]
                + (t^2/2) C D^4 f(0)[x,x] + remainder,
    |remainder[a,i,j]| <= t^3 R[a,i,j].

Integrating against `1-t` for the map, and against 1 for its derivative,
produces the different exact tail factors `1/20` and `1/4`.

## Two separate sufficient inequalities

Let `D[a,j]` enclose `|E[a,j]|`, and let
`n[a] >= eta sum_m |C[a,m]|`. A self-map bound is

    s[a] = n[a] + sum_j D[a,j] + I_2[a] + I_3[a] + I_4[a]
         + (1/20) sum_{i,j} R[a,i,j].

If every `s[a] <= 1`, then every `Phi_h` maps the ORIGINAL B into B,
uniformly over the allowed observation perturbations.

A componentwise derivative bound is

    K[a,j] = D[a,j] + K_2[a,j] + K_3[a,j] + K_4[a,j]
           + (1/4) sum_i R[a,i,j].

Choose a positive dyadic vector w and verify with outward arithmetic that
`K w <= q w` with `q<1`. The derivative is then contractive in
`||x||_w = max_j |x_j|/w_j` on B. The weights change ONLY the norm used
to prove contraction. They do not replace B with a differently shaped
domain. The independent, unweighted self-map test is still required.

Banach's theorem now gives a unique projected fixed point in B for every
allowed h, and convergence from every starting point in B in exact
arithmetic. Finite-precision implementation errors would require their
own residual allowance and are not silently included here.

## Native uncertainty and compatibility

At h=0, the fixed point is exactly x=0. If a nonnegative vector e satisfies

    n + K e <= e,

then the fixed points for all allowed h obey `|xhat(h)| <= e`. The native
coordinate uncertainty is at most `e/1000`, with outward conversion.
This follows from `|xhat(h)| <= n + K|xhat(h)|` and the nonnegative
Neumann inverse of `I-K`; convergence is ensured by the weighted bound.

Every full-data solution `f(x)=y0+h` in B is the unique projected fixed
point for that h. More generally every `x in B` satisfying
`||f(x)-y0||_infinity <= eta` lies within the same native uncertainty
bounds by setting `h=f(x)-y0`.

The converse does not follow: a projected fixed point need not fit all
400 data coordinates. An arbitrary perturbed record can be incompatible.
For uncertainty slabs around a DIFFERENT reported record, its offset from
y0 must be included explicitly in the right-hand side; two distinct error
allowances must not be silently identified.

This is a local theorem on a supplied box, not a method for finding the
box from unknown data. It neither excludes nor describes compatible
systems outside this box. The complete global inverse and its remaining
computational obligations are unchanged.

## Computational consequence

After C and its certificate are constructed, each correction step needs
one forward evaluation and one fixed matrix-vector product. With m scalar
observations and fixed three-prism physics, that is O(m) arithmetic work
for the forward map and O(18m) for the projection. It avoids the repeated
algebraic inverse solves used by the earlier corrector. A certified factor
q<1 gives geometric convergence in the stated norm. This operation count
is for local correction with a supplied certified box; it is not a bit
complexity bound or a measured full-prior recovery speedup. Constructing
the high-order enclosure can still be expensive.

## Arithmetic contract and replay

`interval_optics.py` states the arithmetic contract: outward binary64
elementary operations with gradual underflow, and mpmath interval
trigonometry and exact-input conversion at 70 decimal digits. Tensor
recurrences use interval differentiation, retaining structural zeros for
the affine geometry block. See `ARITHMETIC_AUDIT.md` for independent
formula and optical checks. This is a computer-assisted interval proof
under that contract, not a Lean formalization of Python or its libraries.

`taylor_certificate.py` verifies domain metadata and records input hashes.
`replay_inequalities.py` independently treats saved floats as exact dyadic
rationals and verifies the final noise, image, weighted-contraction, and
uncertainty inequalities. Its rational replay does not replace verification
of the optical derivative enclosures.
