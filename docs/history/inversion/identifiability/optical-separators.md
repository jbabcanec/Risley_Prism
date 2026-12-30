> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md)

# Bounded observed positions exclude the critical optical boundary

September 17, 2026. Mathematical derivation and exact scalar controls only.
The current `HANDOFF.md` and latest `DIARY.md` were read. No optical forward
evaluation, inverse decision, archived observation, or recovery experiment was
used. All eighteen physical coordinates retain their original unknown ranges.

## Result and scope

At any one sample time, for either one observed coordinate, every solution of
the original full18 **closed transmitted relation** satisfies

\[
 |Y|\le50\quad\Longrightarrow\quad
 \chi_2>\frac3{3250},\qquad \chi_3>\frac1{25}.                 \tag{1}
\]

Here `chi_i` is that axis's transmitted root at tilted exit `i`; the first
root already obeys `chi_1>1/5` throughout the prior. In particular, a measured
coordinate `y` with deterministic componentwise error at most `eta` supplies
the directly checkable sufficient condition `|y|+eta<=50`.

This excludes a substantial optical region using the observation itself:
neither later root can be critical or arbitrarily close to critical in a
compatible ray. It retains signed internal propagation, shared rotors, prism
order, collisions, zero or weak wedges, and the full source/geometry fiber.
No source position or optical parameter is inferred from simulation truth.

One coordinate at one time only constrains that coordinate's ray at that
time. If **every measured coordinate at every sampled time** satisfies the
amplitude condition, these margins hold for all compatible sampled rays.
They do not assert regularity at unobserved times. The amplitude threshold is
in the forward model's position units and origin. No observed scan has been
checked against it here, so no archive classification count changes.

The result permits linear root secant bounds on the compatible observation
fiber, instead of the prior-wide fourth-root modulus. It does not establish
unique inversion, useful global computational cost, or a uniform inverse
condition number.

## 1. Exact scalar equations and prior constants

For one prism let incoming air horizontal momentum be `x`, incoming flat-plane
position `p`, outgoing air direction `(u,t)` with `t>0`, and exit normal `(s,c)`
with `c>0`. Write

\[
 B=\sqrt{n^2-x^2},\quad h=cx+sB,\quad \chi=\sqrt{1-h^2},
 \quad D=\sqrt{n^2-h^2},\quad m=s/c,
\]
\[
 u=ch-s\chi,\quad t=sh+c\chi,\quad g=x/B,\quad q=u/t,
 \quad A=\frac{B\chi}{tD}.
\]

The exact position update to the following flat plane is

\[
 p^+=A(p+3g)+Gq.                                             \tag{2}
\]

For the last prism `p^+=Y` and `G=d_W`. This form includes the tilted
intersection and the possibly signed remaining path length. No positivity of
that remaining length is assumed.

The existing deflection and gain identities are

\[
 C=B-t>0,\quad u-x=mC,\quad
 A=\frac{1-mq}{1-mg},\quad
 q-g=\frac{C(x+mB)}{Bt}.                                    \tag{3}
\]

See [RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md), especially
its proof of `C>0` and `0<=A<=2`, and
[ATTACK_RAY_COORDINATES_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_RAY_COORDINATES_2026_09_17.md).
Useful conservative consequences of the original prior are

\[
 n\le\nu=181/100,\quad B,D>4/5,\quad |m|\le1/3,\quad
 |s|\le1/3,\quad c\ge16/17,\quad |g|\le5/4,
\]
\[
 G_1=G_2\in[2,15],\quad d_W\in[50,200].
\]

[ATTACK_PRIOR_MARGINS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md)
gives `t_1>1/2`, `t_2>1/12`, `t_3>1/440` on the same closed branch.
The gain caps are `(11/8,2,2)`. The corresponding flat-position caps from
[ATTACK_STATE_CONTRACTION_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_STATE_CONTRACTION_2026_09_17.md)
are

\[
 |p_1|\le8,\quad |p_2|\le1477/32,\quad |p_3|\le4477/16.
\]

For example, they follow directly from
`P_next=A_bar*(P+15/4)+G_bar/delta`, so

\[
 |p_2+3g_2|\le1597/32,\qquad |p_3+3g_3|\le4537/16.           \tag{4}
\]

Two elementary normal bounds will be used repeatedly. Since
`chi=c*t-s*u`, `|m|<=1/3`, and `1/c<=17/16`,

\[
 t\le |u|/3+(17/16)\chi.
\]

Since `|h|=sqrt(1-chi^2)>=1-chi`,

\[
 |u|\ge(16/17)\sqrt{1-\chi^2}-\chi/3
       \ge16/17-(65/51)\chi.                                 \tag{5}
\]

These inequalities hold for `0<=chi<=1` and either direction sign.

## 2. The last root: an explicit amplitude-dependent margin

Multiply (2) for the last prism by its positive outgoing `t`:

\[
 Yt=(B\chi/D)(p_3+3g_3)+d_Wu.
\]

Thus `|Y|<=M` implies

\[
 50|u|\le Mt+K\chi,\qquad
 K=\frac{181}{80}\frac{4537}{16}=\frac{821197}{1280}.
\]

For `0<=M<150`, put `R=50-M/3>0`. Applying (5) gives

\[
 R|u|\le(K+17M/16)\chi,
\]
\[
 \boxed{\displaystyle
 \chi_3\ge\frac{(16/17)(50-M/3)}
 {821197/1280+17M/16+(65/51)(50-M/3)}.}                       \tag{6}
\]

At `M=50` the right side is exactly

\[
 \frac{6144000}{144367141}>\frac1{25}.
\]

The threshold `150` also has a direct interpretation. At `chi_3=0`, the
source gain vanishes, `Y=d_W*q_3`, and `t_3<=|u_3|/3`; consequently
`|Y|>=150`. Equation (6) makes this boundary exclusion quantitative.

## 3. A nearly critical second exit forces a large final position

Suppose, toward a contradiction, that

\[
 \chi_2\le\epsilon_*:=3/3250.
\]

By (5), the horizontal direction after that exit satisfies

\[
 |x_2|\ge16/17-(65/51)(3/3250)=47/50.
\]

The scalar equations and all bounds are invariant under simultaneous lateral
sign reversal. We may therefore write the following argument with `x_2>0`;
the other case reverses the final position sign. This is a symmetry of the
scalar proof, not a replacement of the physical shared rotor constraints.

The second outgoing slope is then

\[
 q_2\ge47/\sqrt{291}>11/4.
\]

Its gain satisfies

\[
 A_2\le\frac{\nu}{(1/12)(4/5)}\chi_2=\frac{543}{20}\chi_2.
\]

Using (2), the lower gap bound, and (4),

\[
 p_3>11/2-K_2\chi_2,\qquad K_2=\frac{867171}{640}.            \tag{7}
\]

In particular `p_3>0` under the hypothesized root bound. Moreover,
`g_3=x_2/B_3>=94/181>1/2`.

We next show that **every admissible last prism** with `x>=47/50` has
`u>2/3` and `q>8/9`. From (3), `m>=-1/3`, and `C>0`,

\[
 3u-t\ge3x-B
 \ge3(47/50)-\sqrt{\nu^2-(47/50)^2}>127/100,                 \tag{8}
\]

because the squared root is `957/400<(31/20)^2`.
If `u<0`, the left side is negative. If `0<=u<=2/3`, it is at most
`2-sqrt(5)/3<127/100`, since `5/9>(73/100)^2`. Both possibilities contradict
(8). Hence `u>2/3`, and

\[
 q>2/\sqrt5>8/9.
\]

There are two final-face signs to consider.

* If `m_3>=0`, (3) gives `u_3>=x_2`, hence `q_3>=q_2>11/4`.
  All terms in `A_3(p_3+3g_3)` are nonnegative, so
  `Y>50*(11/4)>50`.
* If `m_3<0`, then
  `x_2+m_3*B_3>=47/50-nu/3>0`. Equation (3) gives
  `q_3>g_3`, and therefore
  `A_3=(1+|m_3|q_3)/(1+|m_3|g_3)>1`.
  Using (7), `3g_3>3/2`, and `50q_3>400/9`,

\[
 Y>463/9-K_2\chi_2
 \ge463/9-\frac{867171}{640}\frac3{3250}
 =50+\frac{3626383}{18720000}>50.                            \tag{9}
\]

Thus either face sign forces `Y>50` in the reflected coordinates, contradicting
`|Y|<=50`. This proves the second-root part of (1). The calculation preserves
the common unknown gap and only uses its true lower bound; it does not replace
the two gaps by independently fitted variables.

## 4. What the separator changes

Unlike an assumed optical margin, (1) is forced by a checkable property of the
observations and the original physical ranges. It is valid before selecting
a candidate inverse. Critical gain cancellation does help suppress upstream
position contributions, but the remaining positive gap and detector terms
then force a large observed displacement. The two effects produce the
separator rather than a prior-wide Lipschitz theorem.

For any two compatible systems at a conditioned sample, the endpoint identity

\[
 |\chi_i-\chi_i'|
 =\frac{|h_i^2-(h_i')^2|}{\chi_i+\chi_i'}
 \le\frac{|h_i-h_i'|}{\kappa_i},\quad
 (\kappa_1,\kappa_2,\kappa_3)=(1/5,3/3250,1/25)
\]

requires no physical line segment between their parameters. Repeating the
existing state-difference recurrence therefore gives linear, rather than
fourth-root, continuity on this observation fiber. The small second-root
constant may still make the resulting global enclosure expensive. Neither
this statement nor the interval restriction supplies a recovery or
identifiability conclusion.

## 5. Reproducible proof controls

[attack_optical_separators_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/attack_optical_separators_control.py)
checks the rational comparisons and constants, prior-only position recurrence,
and polynomial deflection/slope identities. The source-bound report is
[optical_separators_control.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/attack_optical_separators_2026_09_17/optical_separators_control.json).
These are bounded exact scalar and polynomial controls. They neither import
an optical model nor construct/evaluate a physical parameter vector, and are
not a formal proof of the complete theorem.
