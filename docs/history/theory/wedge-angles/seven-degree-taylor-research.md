> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_TAYLOR_RESEARCH_2026_09_27.md)

# What the seven-degree margins permit next

This is a mathematical/research specialization, not a seven-degree inverse
certificate. No optical record, state, forward value or optical DAG is
evaluated. The accompanying control checks free derivative identities and
exact rational constants only. The underlying branch theorem is in
`SEVEN_DEGREE_RESEARCH_2026_09_27.md` and its independent audit.

## New domain, existing techniques

The new prior-only theorem gives the normalized original exit root chi>1/5
and outgoing vertical component v>1/20 at every prism, for all wedges up to
seven degrees, full native beam/glass priors, arbitrary rotor orientations
and all continuous times. Its proof also covers the rational transformed box
|a_i|<=1/8, |beam_tangent|<=15/32, with the existing speed/phase outer bounds
and native glass. This box contains the requested native angular class.

The other raw propagator denominators remain regular: each incoming unit
sine has |x|<=3/4, B=sqrt(n^2-x^2)>1, normal scales are >=1, rotor denominators
are 1+h_i^2 and 1+p_i^2, and c*B-s*x>25/32. Thus the original transfer
denominator v*D is >5/128, since the unscaled D is at least c*B-s*x.
The internal intersection factor 1-(V/Q)*x/B is >29/32 on this rational box.
These bounds handle the original signed-leg transfer formulas; no extra
positive-leg assumption is introduced.

Consequently the original coefficient map is smooth on a neighborhood of
this compact box for every fixed finite observation time horizon. A whole
parameter segment in the box stays away from critical radicals. This removes
the *critical/clipping* obstruction to forward Taylor bounds here. Rational
outer angular caps can still contain nonnative points, so native membership
must remain a separate exact obligation. Added source restrictions also
remain separate. Smoothness does not certify injectivity or useful constants.

This is not the first positive-margin or Taylor result in the repository.
`ATTACK_PRIOR_MARGINS_2026_09_17.md` already regularizes the first exit;
`ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md` gives data-conditioned later
margins and linear interval contraction. `OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md`
already bounds a regular reverse-root Hessian. The distinct specialization
here is a data-independent, wholly regular *original forward* domain
containing the seven-degree class, and the following explicit forward jets.

## A concrete single-prism bound

Work in coordinates w=(x,phi,n), where phi is an effective face angle in
RADIANS. On the convex block |x|<=3/4,
|phi|<=asin(1/8), n in [13/10,29/16], put

    B=sqrt(n^2-x^2), c=cos(phi), s=sin(phi),
    h=c*x+s*B, chi=sqrt(1-h^2),
    u=c*h-s*chi, v=s*h+c*chi.

Here B>1, |h|<=125/128, chi>1/5 and v>1/20. A componentwise bound on the
gradient of h, in the order (x,phi,n), is

    (35/32, 61/32, 29/128).

An entrywise absolute Hessian bound is

    [ 841/2048,  7/8,    87/512 ]
    [ 7/8,       1,     29/16  ]
    [ 87/512,   29/16,   9/128 ].

These follow from B_x=-x/B, B_n=n/B,
B_xx=-n^2/B^3, B_xn=x*n/B^3, B_nn=-x^2/B^3, and h_phiphi=-h.
Thus Lh=413/128 bounds ||grad h||_1 and Mh=14737/2048 bounds the sum of
absolute Hessian entries. For chi(h), |chi'|<5 and |chi''|<125.
Treating u,v first as functions of (h,phi), use

    |u_h|<=13/8, |u_phi|<=1, |u_hh|<=125/8,
    |u_hphi|<=41/8, |u_phiphi|<=1;
    |v_h|<=41/8, |v_phi|<=1, |v_hh|<=125,
    |v_hphi|<=13/8, |v_phiphi|<=1.

The unit norm proves the pure phi bounds. Chain rule gives

    Lu=1+(13/8)Lh=6393/1024,
    Lv=1+(41/8)Lh=17957/1024,
    Mu=1+(41/4)Lh+(125/8)Lh^2+(13/8)Mh
      =27319693/131072 <209,
    Mv=1+(13/4)Lh+125Lh^2+(41/8)Mh
      =11056767/8192 <1350.

For any two block points whose difference is delta, therefore,

    |u(w+delta)-u(w)-grad u(w)*delta| <= (209/2)||delta||_infinity^2,
    |v(w+delta)-v(w)-grad v(w)*delta| <= 675||delta||_infinity^2.

These constants describe ONE prism in (x,phi,n), not the full fourteen-input
coefficient map. Rotor time factors, native-degree conversions, preceding
prisms, geometry and shared hardware must still be propagated.
For a vector inner map y with componentwise derivative norm <=L and
directional second derivative <=M, an outer scalar block with constants
(Lf,Mf) has bounds Lf*L and Lf*M+Mf*L^2. Products obey

    L(fg)<=Vf*Lg+Vg*Lf,
    M(fg)<=Vf*Mg+2Lf*Lg+Vg*Mf.

For a positive denominator f>=mu, reciprocal propagation gives
L(1/f)<=Lf/mu^2 and M(1/f)<=Mf/mu^2+2Lf^2/mu^3.
Those explicit rules provide a finite route to full coefficient jets, but
that source-bound propagation has not been implemented or evaluated here.

## Primary literature and a falsifiable inverse target

I re-read the retained primary text of Araya, Trombettoni and Neveu,
[A Contractor Based on Convex Interval Taylor, CPAIOR 2012](https://www.lirmm.fr/~trombetton/publis/xnewton_cpaior_2012.pdf),
especially page 5's corner inequalities and pages 6-7's limits on corner
selection. Its source is retained as
`tmp/pdfs/global_inversion_2026_09_27/xnewton_2012.txt`; the source manifest
records PDF SHA256 `43f14cbbebbc0ebb58923107c33bb61dc62f0c7d46487e32a4248db17fe0b31c`.
On a box, a corner and sign-correct derivative endpoints give an affine lower
bound for a nonlinear inequality. Verified LP postprocessing is explicitly
required. This construction needs no inverse Jacobian. The seven-degree
margin now permits it on original forward coefficient/cofactor expressions
throughout the stated regular domain. It does not guarantee that two corner
cuts are sharp, nor that choosing an optimal corner is cheap.

Also re-read were Jaulin's
[centered contractor manuscript](https://webperso.ensta.fr/Jaulin/paper_centeredActa.pdf),
especially the full-row-rank sensitivity premise of Proposition 1, and
Zha, Villanueva and Houska's
[Interval Superposition Arithmetic, Theorem 4.3](https://arxiv.org/html/1610.05862v2).
The latter's O(diam(Q)/N+diam(Q)^2) enclosure claim explicitly assumes smooth
atoms on a compact nonsingular domain. That premise is available here, but
the quadratic mixed-dependence remainder remains. Neither primary result
turns optical branch margins into an inverse singular-value lower bound.

A concrete next certificate can retain the existing rank-free five-row
cofactor route. Let v_i(q) be the cofactors of any selected augmented support,
C(q)=sum_i v_i(q)b_i(q), and e_i its fixed nonnegative band radii. On a q-box
with center q0 and radii r_j, suppose source-bound derivatives and entrywise
Hessian bounds M_C,jk and M_i,jk have been proved. Then either orientation
sigma in {-1,1} has the whole-box surplus lower bound

    sigma*C(q0)-sum_i e_i*|v_i(q0)|
    -sum_j (|C_j(q0)|+sum_i e_i*|v_i,j(q0)|)*r_j
    -(1/2)sum_jk (M_C,jk+sum_i e_i*M_i,jk)*r_j*r_k.       (1)

If (1)>0, the full affine fiber is excluded. This follows by Taylor's theorem
for C and each v_i, then the triangle inequality. It does not differentiate
|v_i|, divide by a determinant, or discard cofactor zeros. Center/derivative
arithmetic errors must be included outward. Collect C symbolically before
derivative enclosure to preserve the v6 shared-source cancellation. This is
a precise stronger local enclosure target, not an assertion that it beats
the existing direct cofactor interval test on any optical cell.

For an actual inverse theorem, after fixed affine rescaling let F be the
original observation map in theta coordinates on a convex parameter cell B.
Here theta has all eighteen coordinates, or the explicitly stated coordinates
of a conditioned subproblem; it is not silently the profiled fourteen-vector.
Let C0 be a fixed left preconditioner and M_kjl bounds on
|partial_j partial_l F_k|. The falsifiable
sufficient inequality is

    kappa=||I-C0*JF(theta0)||_infinity
          +max_i sum_k |C0_ik| sum_jl M_kjl*r_l <1.       (2)

Mean-value integration then proves injectivity on B and
||theta-theta'||_infinity <= ||C0||_infinity*||F(theta)-F(theta')||_infinity/(1-kappa).
Existence still needs a separate witness. Condition (2) is an existing
contraction principle, newly eligible for original-forward derivative bounds
on this domain; it has NOT been verified here. On the entire retained full18
prior it cannot hold: at zero wedges, changing rotor speeds/phases leaves the
scan unchanged. Those branches must stay in the compatibility analysis.
Global confinement plus localized criteria or rank-free exclusions remain
necessary. Seven-degree branch safety is not seven-degree inverse robustness.
