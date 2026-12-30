> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROJECTED_FEATURE_CHART_2026_09_22.md)

# A finite physical projection for the five-feature correction

At fixed `(n1,n2,n3,d,g,tx,ty)`, the five flat coordinates
`z=(Cx,Cy,lx1,lx2,lx3)` reconstruct all three wedge sines and both source
positions. This note supplies the projection required by the **direct
native-feature** correction. It does not identify flat coordinates with
raw measured coefficients and does not solve the remaining seven variables.

Implementation: `risley_lattice/projected_feature_chart.py`.
Control: `experiments/projected_feature_chart_control.py`.
Report: `experiments/results/constructive_turbo_2026_09_22/projected_features.json`.
All controls are rational convex geometry or flat physical algebra. No
optical record or physical feature iteration is evaluated.

## 1. The actual physical domain is convex

Let `t` denote a beam tangent, `k_i=sqrt(n_i^2+(n_i^2-1)t^2)` and
`H=1+t^2`. The zero-wedge output constant is source position plus

\[
 o=t\{6+2g+d+3\sum_i1/k_i\}.
\]

For the X axis, set `air_i=d+(3-i)g`, with prisms numbered `i=1,2,3`, and
`lever_i=air_i+3 sum_(j>i)1/k_j`. The leading gains are affine in `Cx`:

\[
 G_i(C_x)=\alpha_i+\beta_i C_x,
\]

\[
 \alpha_i=(k_i-1)\left\{air_iH+
 3\sum_{j>i}\frac{k_j^2+t^2}{k_j^3}
 +\frac{t^2 lever_i}{k_i}\right\},\qquad
 \beta_i=-\frac{(k_i-1)t}{k_i}.
\]

For a declared wedge sine bound `a`, the source and wedge priors become

\[
 K=\{C_x\in[o_x-5,o_x+5],\ C_y\in[o_y-5,o_y+5],
       |l_i|\le aG_i(C_x)\}.
\]

All gains are positive on the physical source strip. These are affine
inequalities, so `K` is a compact convex polytope. Its vertices are contained
in the two endpoint X-source boxes, times the two Y-source endpoints: at
most 32 vertices. Zero wedges and source positions are included.

## 2. Exact projection uses at most four quadratics

For proposal `v`, minimize `sum_i w_i(z_i-v_i)^2` on `K`, with positive
weights. At fixed `c=Cx`, both `Cy` and each `li` clip explicitly into their
intervals. The remaining scalar objective is a constant plus

\[
 w_0(c-v_0)^2+
 \sum_{i=1}^3w_{i+1}\max\{|v_{i+1}|-a(\alpha_i+\beta_i c),0\}^2.
\]

Each of three hinges has at most one breakpoint, giving at most four
quadratic pieces. On a piece with active set `J`, its stationary point is

\[
 c_*=
 \frac{w_0v_0+\sum_{i\in J}w_{i+1}a\beta_i
             (|v_{i+1}|-a\alpha_i)}
      {w_0+\sum_{i\in J}w_{i+1}a^2\beta_i^2}.
\]

Clip each such point to its piece and compare the finite candidate values
exactly. The denominator is strictly positive. The implementation separately
verifies the projection variational inequality at all 32 vertices,

\[
 \sum_i w_i(v_i-p_i)(x_i-p_i)\le0.
\]

Linearity in `x` extends this certificate to every point of `K`. No QP
optimizer status is trusted. Rational gains give exact rational outputs.

## 3. Enclosed algebraic gains retain physical feasibility

For rational free tangents and glasses, the gain coefficients can be
algebraic. `physical_feature_domain_enclosures` computes outward dyadic
enclosures of their exact values and of `ox,oy`. The beam input check uses
the rational outer tangent bound `7/15`; exact native output membership
must additionally be retained by the caller.

`project_enclosed_five_features` constructs a rational inner polytope lying
inside **every** domain consistent with those enclosures. The source
intervals are `[offset_upper-5,offset_lower+5]`. With `c0` the offset
midpoint, `M` bounding `|c-c0|`, and slope midpoint/radius `b0,rb`, use

\[
 G_i^-(c)=\underline{G_i(c_0)}-r_bM+b_0(c-c_0).
\]

This is pointwise below the true gain. The gain gap is at most
`width(G_i(c0))+2 rb M`. Clipping any point of the true domain into the
inner domain moves its source coordinates by at most the offset widths
`dx,dy`, and its linears by at most

\[
 d l_i=a\{|\beta_i|_{\max}d_x+
                 width(G_i(c_0))+2r_bM\}.
\]

Their weighted norm bounds the directed Hausdorff distance `delta`. If
`p=Proj_K(v)` and the exact rational inner projection is `q`, then

\[
 \|q-p\|_w\le\sqrt{2D\delta+\delta^2},
 \qquad D\ge\operatorname{dist}_w(v,K).
\]

The computable `D=||v-q||_w` suffices because `q` is feasible in `K`.
Projection optimality and the nearby inner-domain point prove this bound.
The returned rational point always remains physical, including near prior
boundaries. A failed positive-gain or accuracy check is inconclusive.

The generic oblique flat-geometry control certifies projection error below
`3.85e-15` at 160-bit coefficient arithmetic. This is a per-input projection
bound, not a uniform executed optical feature-iteration certificate.

## 4. Finite correction error

Suppose the actual native feature map has the form `Phi(z)=z+r(z)` and
`r` is `q`-Lipschitz in this same Hilbert norm on `K`, with `q<1`.
The map `z -> Proj_K(b-r(z))` is a contraction and maps all of `K` to
itself. It therefore has one fixed point for every data feature vector `b`.
This fixed point need not satisfy `Phi(z)=b` when noise puts the feature
target outside the physical image.

If a compatible true point supplies `b*=Phi(z*)`, and `||b-b*||<=eta_f`,
then after `m` iterations with initial error at most `d0` and each complete
update error at most `mu`,

\[
 \|z_m-z_*\|\le q^m d_0+
       (\eta_f+\mu)\frac{1-q^m}{1-q}.
\]

Every approximate returned iterate must remain in `K`; otherwise the next
evaluation could leave the proven Lipschitz domain. The inner-polytope
projection enforces precisely that condition. Feature evaluation error and
projection error both contribute to `mu`. A truncated optical polynomial's
physical tail is part of the evaluation error; it is not merely arithmetic.

The current global `q` certificate uses the ordinary Euclidean norm. If
using `native_feature_chart`'s coordinate scales `s_i`, pass projector
weights `w_i=1/s_i^2`; the two APIs use different weight conventions.

The contraction, the remaining seven-variable construction, rotor accuracy,
and whole-record residual are separate obligations. The projector does not
prove them. Independent audits and exact controls verify its geometry,
four-piece formula, vertex certificates, enclosed-domain feasibility and
error bound.
