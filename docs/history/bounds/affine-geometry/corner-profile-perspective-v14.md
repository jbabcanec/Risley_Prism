> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CORNER_PROFILE_PERSPECTIVE_V14_2026_09_27.md)

# Choosing common corner slopes without repeating derivative bounds

This extends the v13 whole-product partial Taylor theorem and v12 profile
feedback. The exact affine profiling split predates these notes. The
perspective substitution below is the classical linear-fractional
programming transformation, not a new general optimization principle.
The contribution here is its precise use with all16 affine corners, the
five-coordinate inverse norm, and exact reconstruction of usable slopes.
All implementation controls are generic nonoptical examples.

Let z=(d,g,p_x,p_y) range over its original box, let A be the three wedge
sines, and let h denote the remaining eleven outer coordinates. Suppose a
single signed residual f(h,A,z) is affine in z. For each of the16 vertices
z_c, suppose whole-h enclosures have been proved at a common wedge anchor A0:

    f_c(h,A0) in V_c,  partial_i f_c(h,A0) in G_ci,
    directional half-second remainder in Q_c on the original wedge box.

No corner enclosure, anchor residual, sign design or outer transport is
established merely by this generic data declaration. An actual source
adapter must bind them separately. The variables d,g and p are covered by
the corner theorem; they have not become known physical parameters.

For common slopes a=(a_A,a_p), put Delta_i=X_i-A0_i. The largest constant
certified by these Taylor enclosures for this a is

    c(a) = min_c [ inf V_c + inf Q_c
              + sum_i min_{g in G_ci,delta in Delta_i}(g-a_Ai)*delta
              - a_A.A0 - a_p.p_c ].

The inner minima use the four endpoint products. Every corner then obeys
f_c >= c(a)+a_A.A+a_p.p_c. Affine interpolation gives the same inequality
for every z in the box, with the SAME slopes. Independent slopes at each
corner cannot be combined by merely taking their minimum intercept.
The original v13 half-second coefficient appears exactly once.

Let B=rho+E, alpha=8/3, and let the anchor inverse norm have dual

    D(a)=max(max_i |a_Ai|/w, |a_px|+|a_py|), w=d0*tau_sign/50.

The v12 feedback bound is [c(a)+a.x0-alpha*D(a)*B]/[1+alpha*D(a)].
All rho, E and the anchor condition have their earlier scopes; the residual
minorant is raw and has no second noise subtraction.

Introduce t>0, v=t*a and z=t*c. The equivalent positive-bound search has

    t+alpha*D(v)<=1,
    e_ci <= (t*g-v_Ai)*delta  for all interval endpoints,
    z+v_A.A0+v_p.p_c <= t*(inf V_c+inf Q_c)+sum_i e_ci,

and maximizes z+v.x0-(1-t)*B. These are linear inequalities: six inequalities
encode the three weighted absolute values and four encode the two-source
l1 norm. With three inner wedges and16 corners the formulation has55
variables and218 inequalities, in addition to 0<=t<=1.

To prove the bound directly, write k=1/t-1. The norm constraint gives
k>=alpha*D(a). Since B+residual is nonnegative, replacing alpha*D(a) by k
in the inverse-modulus inequality preserves its direction. Rearrangement
gives residual >= z+v.x0-(1-t)*B. Conversely every common slope choice maps
to equality t=1/(1+alpha*D(a)). If a feasible point yields a positive lower
bound, saturating this norm constraint at its recovered slopes cannot make
the useful bound worse. Thus the formulation loses no positive feedback
bound available from this family of corner Taylor minorants.

Allowing t=0 closes the LP but does not create a positive certificate. At
t=0, evaluate the implied homogeneous affine minorant at the common inner
anchor and any affine geometry corner, then interpolate its source corners.
It gives z+v.x0<=0, so the objective is at most -B<=0. The implementation
requires strictly positive rational t before dividing.

The exact verifier does not trust a numerical intercept or optimizer status.
It rebuilds every endpoint product and chooses the minimum permissible
scaled intercept from all16 corners. The optional numerical LP proposes
only five slopes; these are rationalized and the scale/intercept are
reconstructed exactly. Even a nonoptimal finite proposal therefore gives
a valid conditional bound. No exact optimizer-completeness or optimality
claim is returned.

The generic control completes an affine residual row by32 explicit sign
rows that realize the weighted inverse norm. All13 outer variables affect
the residual; its anchor residual and transport allowance are calculated
from that abstract family. Zero common slopes give no exclusion. Automatic
slope selection produces an exactly replayed positive profile lower bound
499/65536. The original coordinate-box lower bound remains negative.
There are729 independent rational comparisons, exact LP feasibility/objective
checks and corruption/refusal controls. None represents an optical recovery.

The remaining bottleneck is the quality and provenance of actual optical
corner jet enclosures, together with the unverified anchor and transport
premises. A finite slope-selection LP does not prove global optical
identifiability, a practical cover size or blind full18 recovery.
