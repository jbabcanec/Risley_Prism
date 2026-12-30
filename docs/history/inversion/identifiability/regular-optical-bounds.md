> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md)

# A monotone terminal-face inverse and observation-conditioned ray bounds

September 17, 2026. Mathematical and exact scalar/polynomial work only.
Current `HANDOFF.md` and latest `DIARY.md` were read. No optical evaluations,
inverse decisions, observation arrays, archive inputs or recovery runs.

## Results

For the original full18 prior, a bounded observed coordinate does more than
exclude critical transmission. At the last prism, hold its incoming ray and
position, glass index and workpiece distance fixed **as arguments**, without
supplying their unknown values to the inverse problem. Its output `Y(m)` as a
function of the projected exit-face slope obeys

\[
 |Y(m)|\le G\quad\Longrightarrow\quad
 Y'(m)\ge\frac{144}{2125}G\ge\frac{288}{85}>0,\qquad G=d_W\ge50. \tag{1}
\]

Each level `Y in [-G,G]` therefore has at most one admissible face slope.
That slope is the unique admissible root of an explicit quartic below.
The proof retains signed propagation; it does not assume the ray reaches
the workpiece after its tilted exit. In fact the observation condition itself
forces that final remaining distance to be positive.

An independent signed-propagation bound gives

\[
 |Y|\le50\quad\Longrightarrow\quad
 |u_3|<10/11,\quad |q_3|<10/\sqrt{21},\quad z_3>\sqrt{21}/11. \tag{2}
\]

Thus rays outside a terminal angular cone are excluded across the full prior,
including ordinary strictly regular rays. These are necessary finite-sample
constraints, not all-case localization or parameter recovery. One conditioned
coordinate at one time only constrains that ray. The full eighteen unknowns,
common rotor phases, prism order, and nuisance fibers remain in force.

## 1. Exact one-prism identities

Use incoming horizontal air momentum `x` with `|x|<1`, flat-entry position
`p`, glass index `n`, and distance `G`. Set

\[
 B=\sqrt{n^2-x^2},\quad g=x/B,\quad c=(1+m^2)^{-1/2},\quad s=mc,
\]
\[
 h=cx+sB,\quad\chi=\sqrt{1-h^2},\quad D=\sqrt{n^2-h^2},
 \quad u=ch-s\chi,\quad t=sh+c\chi,\quad q=u/t.
\]

The source-transfer gain and exact output are

\[
 A=\frac{1-mq}{1-mg}=\frac{B\chi}{tD},\qquad
 Y=A(p+3g)+Gq.                                               \tag{3}
\]

Previous exact derivations give

\[
 C=B-t>0,\quad u-x=mC,\quad
 q-g=\frac{C(x+mB)}{Bt},\quad 0\le A\le2.                    \tag{4}
\]

Relevant conservative full-prior bounds are

\[
 n\ge13/10,\quad |m|\le1/3,\quad c^2\ge9/10,
 \quad B,D>4/5,\quad C\ge24/85,\quad 1-mg\ge7/12.
\]

See [RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md),
[ATTACK_RAY_COORDINATES_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_RAY_COORDINATES_2026_09_17.md),
and [ATTACK_PRIOR_MARGINS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md).
The original tighter prior endpoints remain imposed in every application.

For fixed incoming `x,n`, the closed transmitted slopes form an interval:

\[
 h_m=\frac{B-mx}{(1+m^2)^{3/2}}>0
\]

on `[-1/3,1/3]`, and `h(0)=x in (-1,1)`. Thus `|h|<=1` cuts out a connected
interval containing zero. Its outgoing `t` remains positive. Indeed, a zero
of `t` would have `u=+1` or `-1`; the guard `chi=c(t-mu)>=0` and (4) would
then give respectively `x>=1` or `x<=-1`, a contradiction. The branch starts
at the positive `t=sqrt(1-x^2)` at `m=0`.

At an endpoint with `chi=0`, (3) gives `Y=Gq`, and the normal relation gives
`|q|>=3`. Such an endpoint cannot have `|Y|<=G`. All points used in (1) are
therefore on the strict analytic branch, including when the original closed
relation is used for global exclusion.

## 2. Observation-conditioned positive derivative

Differentiate (4) in `m` with `x,n,p,G` fixed. Since `t_u=-q`,

\[
 u_m=\frac{C}{1-mq},\qquad q_m=\frac{C}{t^3(1-mq)}>0.         \tag{5}
\]

Define

\[
 R=\frac{q-g}{(1-mg)q_m}=\frac{t\chi h}{cD}.
\]

Differentiating (3) and eliminating `p+3g` in favor of `Y` gives exactly

\[
 Y_m=\frac{q_m}{1-mq}
 \{G(1+qR)-Y(m+R)\}.                                       \tag{6}
\]

This identity is the cancellation needed for a uniform sign. Bounding the
two position-dependent derivative terms separately loses it.

Put `v=h*chi/D`. Then

\[
 c(1+qR)=c+uv=cA_0-sB_0,\qquad
 c(m+R)=s+tv=sA_0+cB_0,
\]
\[
 A_0=1+h^2\chi/D\ge1,\qquad B_0=h\chi^2/D.
\]

The additional rotation has a small tangent. Writing `w=|h|`,

\[
 \frac{|B_0|}{A_0}
 =\frac{w\chi^2}{D+w^2\chi}
 \le\frac{w\sqrt{1-w^2}}{n+w^2}
 \le\frac1{2\sqrt{n(n+1)}}
 \le\frac5{\sqrt{299}}<\frac3{10}.                          \tag{7}
\]

Here `D>=n*chi` follows by squaring. The middle bound follows from the exact
nonnegative-square identity, for `z=w^2`,

\[
 (n+z)^2-4n(n+1)z(1-z)=[n-(2n+1)z]^2.
\]

Together with `|m|<=1/3`, (7) yields

\[
 1+qR\ge9/10,\qquad
 \frac{|m+R|}{1+qR}\le\frac{1/3+3/10}{1-(1/3)(3/10)}
 =19/27.
\]

For `|Y|<=G`, the braces in (6) are consequently at least

\[
 G(1+qR)\left(1-\frac{19}{27}\right)\ge\frac4{15}G.
\]

Finally `1-mq=chi/(ct)`, so

\[
 \frac{q_m}{1-mq}=\frac{Cc^2}{t\chi^2}
 \ge\frac{24}{85}\frac9{10}=\frac{108}{425}.
\]

Equations (6)--(7) prove (1). No bound on `p` was needed for this derivative
theorem; conditioning on the actual output replaces it.

Because the admissible slope interval is connected and `Y` is continuous,
two crossings of the same level inside `[-G,G]` would require a downward
crossing of a level in that band. Equation (1) excludes such a crossing.
More explicitly, between any two points whose outputs belong to that band,
the curve cannot leave the band and return: the return would contradict its
strictly positive derivative at the boundary level. The intervening curve
therefore stays in the band, where the mean-value theorem applies.

For fixed incoming `x,p,n,G`, if an observation interval `I_Y` is contained
in `[-G,G]`, its compatible slope set is empty or an interval and

\[
 \operatorname{diam} I_m
 \le\frac{2125}{144G}\operatorname{diam}I_Y
\le\frac{85}{288}\operatorname{diam}I_Y.                   \tag{8}
\]

This interval statement concerns the one-axis optical subproblem before
imposing shared-rotor and other-sample constraints. Those additional
constraints can retain a subset of the interval; its diameter still obeys (8).

In particular `I_Y=[y-eta,y+eta] subset[-50,50]` gives width at most
`85*eta/144`. This is conditional noise sensitivity of a projected face
slope, not a bound on physical wedge/phase error with upstream parameters
still unknown.

## 3. An explicit quartic with one admissible root

For a proposed exact output `Y in [-G,G]`, define the affine polynomials in `m`

\[
 S=p+3g,\quad W=Y(1-mg)-S,\quad
 L=G-m[p+(G+3)g].                                          \tag{9}
\]

If `E=(p+3g)/(1-mg)` is the tilted exit position, the signed equation
`Y=E+(G-mE)q` implies

\[
 G-mY=(G-mE)(1-mq)>0.
\]

Thus the observation itself forces `G-mE>0`. Also

\[
 L=\frac{G-mY}{A}\ge G/3>0,\qquad q=W/L.                    \tag{10}
\]

Using (4), the transmitted direction equation becomes

\[
 \frac{W+mL}{\sqrt{L^2+W^2}}=x+mB.
\]

Hence the required face solves the explicit polynomial of degree at most four

\[
 \boxed{P(m)=(W+mL)^2-(x+mB)^2(L^2+W^2)=0.}                 \tag{11}
\]

Retain `|m|<=1/3`, the original projected-normal restrictions, `L>=G/3`, and
the sign guard

\[
 (W+mL)(x+mB)\ge0.                                         \tag{12}
\]

The squared equation handles zeros correctly: if either factor in (12) is
zero, (11) forces the other to be zero. No negative square-root branch is
admitted. Moreover the exact identity

\[
 L-mW=(G-mY)(1-mg)>0                                       \tag{13}
\]

shows that the transmitted-root sign is automatic. Construct
`(u,t)=(W,L)/sqrt(L^2+W^2)`; (11)--(12) give tangential Snell, (13) gives
`chi=c(t-mu)>0`, and the unit norm gives the original positive transmitted
root. Equation (9) recovers (3). These guarded polynomial equations are
therefore equivalent to the strict one-prism relation at the bounded output.

By Section 2, there is at most one such real root. This is an exact scalar
elimination, not selection among unguarded quartic roots. For a noisy output,
keep `Y` in its entire permitted interval; (8) describes the resulting slope
interval for fixed upstream arguments.

The upstream state is generated by unknown source/prisms one and two; `n_3`
and `G` also remain unknown. Across samples and axes, the required slopes must
still come from the same last physical wedge and rotor, via
`s=m/sqrt(1+m^2)` and the two shared sine/cosine quadratures. All eighteen
coordinates must be retained or reconstructed. In particular (11) couples
`G` and upstream position, and does not automatically preserve the convenient
four-coordinate affine separation of the older global LP. No net dimension
reduction or practical search cost is asserted.

## 4. An ordinary large-angle region excluded directly by bounded output

The full-prior bound `C<=151/100` and `|m|<=1/3` give

\[
 |x_i-x_{i-1}|\le151/300.                                   \tag{14}
\]

Suppose the terminal horizontal component satisfies `u_3>=10/11`.
Then `x_1>=-161/1650` and `x_2>=1339/3300>0`. Consequently

\[
 q_1>-1/10,\quad g_2>-1/8,\quad q_2>0,\quad g_3>0.
\]

The sharper first-glass bound is `|g_1|<3/8`: indeed its squared upper bound
is `(1/5)/[(13/10)^2-1/5]=20/149<9/64`.
Since `p_1>=-8` and `A_1<=11/8`, signed position propagation gives

\[
 p_2>-(11/8)(8+9/8)-15/10=-899/64,
\]
\[
 p_3+3g_3>-2(899/64+3/8)=-923/32.
\]

The last slope obeys `q_3>=10/sqrt(21)>24/11`. Since `A_3<=2`,

\[
 Y>50(24/11)-923/16=9047/176>50.                            \tag{15}
\]

Simultaneous lateral reflection gives the negative counterpart, proving (2).
This reflection is used only in the scalar inequality; it introduces no
independent second-axis rotor. The theorem excludes the full physical
parameter regions that produce these terminal ray angles, with every nuisance
coordinate still free. It supplies no count of excluded observations or
independent individual-wedge bounds.

## 5. Exact controls and limits

[regular_optical_bounds_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/regular_optical_bounds_control.py)
checks the derivative-cancellation identities, quartic branch/position
identities, rational inequality certificates and signed cone arithmetic.
Its source-bound report is
[regular_optical_bounds_control_reviewed.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/regular_optical_bounds_2026_09_17/regular_optical_bounds_control_reviewed.json).
These controls contain no optical imports or evaluations and do not locate
an inverse. The monotonicity proof remains a mathematical proof reviewed
independently, rather than a full formalization.
