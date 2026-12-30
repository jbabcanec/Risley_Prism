> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_STATE_CONTRACTION_2026_09_17.md)

# Physical subdivision contracts the ray states, with sharp critical exponent

September 17, 2026. Mathematical and exact scalar work only. The current
`HANDOFF.md` and latest `DIARY.md` were read before this attack. No optical
forward evaluation, inverse decision, population replay, or individual recovery
experiment is performed or authorized by this note.

## Result and scope

For every finite observation horizon `|t|<=T`, there is an explicit interval
evaluation of the closed transmitted three-prism relation whose **computed
interval widths**, not only its exact solution diameters, tend to zero when
the physical parameter cell shrinks. The worst exponent is `1/4`: the first
exit is uniformly regular and the last two may be critical. This controls the
unmeasured final rays without subdividing independent ray coordinates.

Only the fourteen nonlinear physical coordinates need shrink for the direction
states and the affine observation coefficients to contract. Positions need
not contract if the other four physical coordinates remain free; their full
affine fibers must then be preserved. Shrinking all eighteen coordinates
contracts positions as well.

An exact scalar construction below shows that the exponent `1/4` cannot be
uniformly improved on this prior. This is a worst-case continuity result,
not a lower bound on every instance's difficulty. The resulting conservative
constants do not establish a practical global-covering cost.

These statements concern the specified reduced per-axis mathematical model,
including its closed `chi>=0` outer branch. Strict physical existence still
requires `chi>0`. A closed-boundary compatible point cannot be classified as
strict physical existence by this theorem.

## 1. Prior bounds used, independently reviewed

Use the original physical prior, with the conservative bounds

\[
 n_-=13/10\le n_i\le\nu=181/100,\quad
 |\tan\alpha_i|\le1/3,\quad |\tan\beta|\le1/2.
\]

The actual stored index endpoints and exact native angular prior remain in
force; these rational bounds only enlarge them for inequalities. The source
position has magnitude at most 5, thickness is 3, source distance is 6,
the two gaps are the same unknown in `[2,15]`, and the last distance is the
unknown `d_W in [50,200]`.

The derivation in [GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md) gives
`B=sqrt(n^2-x^2)>4/5`, `|g=x/B|<=5/4`, and

\[
 |m|\le1/3,\qquad 1-mg\ge7/12.
\]

[ATTACK_PRIOR_MARGINS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md)
sharpens the ray margins to

\[
 \kappa_1=1/5<\chi_1,\qquad
 \delta_0=8/9,\quad
 (\delta_1,\delta_2,\delta_3)=(1/2,1/12,1/440),
 \qquad z_i>\delta_i. \tag{1}
\]

Its first-stage corner and later signed threshold arguments were independently
reviewed for this note. In particular the later argument does not assume the
two unknown critical-root margins are positive. The older weaker constants
would also establish the theorem with larger coefficients. The first-exit
regularity itself was already established in `EXACT_SIMPLIFICATION_LEMMAS.md`.

The existing transfer bounds from
[RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md) are

\[
 0\le A_i\le\bar A_i,\quad
 (\bar A_1,\bar A_2,\bar A_3)=(11/8,2,2),\quad
 |H_i^{\rm tr}|=|A_i g_i|\le(5/4)\bar A_i. \tag{2}
\]

They apply to the closed branch. All prism ordering remains physical.

## 2. The exact local recurrence

For either axis use the shared physical rotor

\[
 s_i=\sin\alpha_i\cos\gamma_i\quad\hbox{or}\quad
 s_i=\sin\alpha_i\sin\gamma_i,
 \qquad \gamma_i=2\pi N_i t+\phi_i.
\]

Here `alpha`, `phi`, and `beta` are in radians inside functions. Their physical
native coordinates remain degree-valued. No independent rotor is introduced
for the second axis. Define

\[
 c=\sqrt{1-s^2},\quad B=\sqrt{n^2-x^2},\quad
 h=cx+sB,\quad\chi=\sqrt{1-h^2},
\]
\[
 u=ch-s\chi,\quad z^+=sh+c\chi,\quad
 d=\sqrt{n^2-h^2},\quad
 g=x/B,\quad q=u/z^+,\quad
 A=B\chi/(z^+d). \tag{3}
\]

The reverse root `d` has the uniform margin `d>4/5`. The independent reverse
identities in `OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md` give exactly the same
states; (3) is used here to tighten their intervals from the common unknown
incoming beam. This does not require measuring either outgoing angle.

## 3. An anchor-free interval operator

Start from a physical coordinate box `Q`, which may contain invalid systems
and need not have a physical midpoint. All following arithmetic is exact real
interval arithmetic, or an outward enclosure with separately controlled
arithmetic inflation.

Evaluate the rotor intervals from the shared physical coordinates. Evaluate
(3) in order, intersecting every interval with its proved prior bounds:

\[
 s\in[-1/3,1/3],\quad c\in[\sqrt{8}/3,1],\quad
 x,u,h\in[-1,1],\quad B,d\in[4/5,\nu],
 \quad\chi\in[0,1],\quad z^+\in[\delta_i,1]. \tag{4}
\]

Before taking the first exit root also intersect

\[
 h_1\in[-\sqrt{1-\kappa_1^2},\sqrt{1-\kappa_1^2}].
\]

Evaluate `m=s/sqrt(1-s^2)` as one scalar function and intersect it with
`[-1/3,1/3]`. Evaluate `g=x/sqrt(n^2-x^2)` by its joint scalar rectangle
range (its derivative signs give the extrema), then intersect `g` with
`[-5/4,5/4]`, `q` with `[-1/delta_i,1/delta_i]`, and `A` with (2).
Use positive root branches. Square an interval by its exact scalar range,
including zero if it straddles zero. A negative raw lower radicand bound is
intersected with the proved nonnegative range; it is not called a physical
violation. An empty intersection excludes this interval branch soundly.

After intersecting `h` with `[-1,1]`, the exact interval image of `1-h^2`
is nonnegative. This is an outer-domain operation, not a claim that every
point of the parameter box is transmitted. Do not patch an actual invalid
parameter trace and report it as a solution.

Every exact closed physical trace in `Q` lies in all intervals by induction.
This operator therefore needs no physical anchor. Its widths contract even
if no physical anchor was found.

## 4. Explicit interval-width recurrence

Write `w_v` for the width of an interval, with zero for a point interval.
Empty branches are finished. The following bounds apply to the **computed
intervals** in section 3, including independent interval products; they are
not only bounds between two physically realizable endpoints.

For a time with `|t|<=T`, use `k=11/630>pi/180` and

\[
 w_{s_i}\le k w_{\alpha_i}
       +\frac13\left(\frac{44}{7}T w_{N_i}+k w_{\phi_i}\right),
 \qquad w_{x_0}\le k w_\beta. \tag{5}
\]

The widths on the right are original native physical widths. Trigonometric
intervals may additionally use their bounded full ranges. Periodic wrapping
does not make (5) discontinuous. Speed collisions, zero speeds and zero wedges
need no special case. The bound is uniform on a finite horizon, not uniformly
over all real times when the speeds vary.

On the deliberately enlarged scalar interval `|s|<=1/3`,

\[
 w_c\le\frac38 w_s,\qquad
 w_m\le\frac65 w_s,\qquad
 w_B\le\frac54w_x+\frac{13}{8}w_n. \tag{6}
\]

For `m`, the scalar function `s/sqrt(1-s^2)` may be bounded before its
intersection with `[-1/3,1/3]`. Its derivative is at most
`(9/8)^(3/2)<6/5`. For `B`, the whole scalar rectangle is regular and its
derivatives obey `|B_x|<=5/4`, `B_n<=13/8`. This bounds the exact interval
image even when its maximizing and minimizing inputs differ.

It follows from interval product widths that

\[
 w_h\le\frac{17}{12}w_x+\frac{437}{200}w_s
                                      +\frac{13}{24}w_n. \tag{7}
\]

The normal coefficient `437/200=3/8+181/100` is slightly larger than the
`643/300` available for two actual physical endpoints. Using the latter
without respecting the tighter normal domain would be an unjustified
improvement to this particular interval operator.

For the three exit roots,

\[
 w_{\chi_1}\le5w_{h_1},\qquad
 w_{\chi_i}\le\sqrt{2w_{h_i}}\quad(i=2,3). \tag{8}
\]

The first bound follows from the first-root margin and the difference of
squares. The others use `|sqrt(r)-sqrt(r')|<=sqrt(|r-r'|)` and
`|h^2-h'^2|<=2|h-h'|`. Intersections additionally cap root width at one.

Then

\[
 \boxed{\begin{aligned}
 w_u&\le w_h+\tfrac13w_\chi+\tfrac{11}{8}w_s,\\
 w_{z^+}&\le\tfrac13w_h+w_\chi+\tfrac{11}{8}w_s.
 \end{aligned}} \tag{9}
\]

These formulas explicitly count the repeated interval dependencies. Feed
`u` into the next incoming `x`.

The remaining local coefficients obey

\[
 w_d\le\frac54w_h+\frac{13}{8}w_n,\qquad
 w_g\le3w_x+\frac{23}{10}w_n,
\]
\[
 w_q\le\frac{w_u}{\delta_i}+\frac{w_{z^+}}{\delta_i^2},
\]
\[
 \boxed{w_A\le\frac5{4\delta_i}
 \left[w_B+\nu w_\chi+
       \bar A_i(\nu w_{z^+}+w_d)\right],}
 \qquad
 w_{H^{\rm tr}}\le\bar A_i w_g+\frac54w_A. \tag{10}
\]

For `g`, `g_x=n^2/(n^2-x^2)^(3/2)` and
`|g_n|=|nx|/(n^2-x^2)^(3/2)` are maximized at `n=13/10,|x|=1` and are less
than 3 and `23/10` respectively. This is the joint scalar range used in
section 3, not an assertion about dividing independent reused intervals
for `x` and `B`. For `A`, bound numerator width by
`w_B+nu*w_chi` and denominator width by `nu*w_z+w_d`; use its positive
denominator `z*d>=4*delta_i/5` and the clipped cap `A<=Abar_i`.

The quotient argument remains valid after clipping: any two points in a
clipped quotient interval are realizable as quotients of independently chosen
numerator/denominator values in the preceding intervals. Their magnitudes
are bounded by the clipping cap. No correlation between those choices is
assumed.

### The explicit quarter-power rate

If all fourteen nonlinear native widths are at most `rho<=1`, define

\[
 D_T=\frac43 k+\frac{44}{21}T,\quad
 a=17/12,\quad b=437/200,\quad c_0=13/24,\quad e=11/8.
\]

One explicit set of constants for (7)--(9) is

\[
 H_1=ak+bD_T+c_0,\quad
 U_1=\tfrac83H_1+eD_T,\quad Z_1=\tfrac{16}3H_1+eD_T,
\]
\[
 H_2=aU_1+bD_T+c_0,\quad
 U_2=H_2+eD_T+\tfrac13\sqrt{2H_2},\quad
 Z_2=\tfrac13H_2+eD_T+\sqrt{2H_2},
\]
\[
 H_3=aU_2+bD_T+c_0,\quad
 U_3=H_3+eD_T+\tfrac13\sqrt{2H_3},\quad
 Z_3=\tfrac13H_3+eD_T+\sqrt{2H_3}.
\]

Thus the first outgoing pair has widths at most `(U1,Z1)*rho`, the second
at most `(U2,Z2)*sqrt(rho)`, and the last at most `(U3,Z3)*rho^(1/4)`.
Equations (6) and (10) give explicit constants for every other coefficient.
Keeping the mixed powers and interval caps in (5)--(10) is tighter than
compressing everything into this one exponent.

## 5. Propagate to all18 positions or exact affine fibers

Convenient prior position caps, improved using (1)--(2), are

\[
 P_1=8,\quad P_2=1477/32,\quad P_3=4477/16,
 \quad P_4=708537/8,
\]
\[
 (E_1,E_2,E_3)=(141/7,4791/56,13611/28). \tag{11}
\]

Here `P_i` bounds the flat-entry position, `E_i` the tilted exit position,
and `P4` the workpiece. They follow from

\[
 E_i=\frac{12}{7}(P_i+15/4),\qquad
 P_{i+1}=\bar A_i(P_i+15/4)+\bar G_i/\delta_i,
 \quad\bar G=(15,15,200).
\]

These are finite bounds, not typical scan sizes. Signed propagation is allowed.
For all eighteen shrinking physical intervals initialize

\[
 w_{p_1}\le w_{\rm source}+\frac{15}{2}k w_\beta.
\]

Evaluate `e=(p+3g)/(1-mg)` and `pnext=(1-qm)e+qG`, clipping positions by
(11). Their computed interval widths obey

\[
 w_e\le\frac{12}{7}\left[
 w_p+(3+E_i/3)w_g+(5E_i/4)w_m\right],
\]
\[
 \boxed{w_{p^+}\le
 (1+1/(3\delta_i))w_e+
 (\bar G_i+E_i/3)w_q+(E_i/\delta_i)w_m+w_G/\delta_i.} \tag{12}
\]

These formulas also count independent numerator/denominator and repeated
product intervals. They imply output interval widths `O(rho^(1/4))` when
all eighteen physical coordinates shrink.

If only the fourteen nonlinear coordinates shrink, retain instead the exact
four-coordinate affine relation

\[
 Y=K p_{\rm source}+6Kb+3H+\mathrm{gap}\,J+d_W q_3,
\]
\[
 K=A_3A_2A_1,\quad
 H=A_3(A_2H_1^{\rm tr}+H_2^{\rm tr})+H_3^{\rm tr},
 \qquad J=A_3(A_2q_1+q_2). \tag{13}
\]

For bounded interval factors the rule
`w_fg<=sup|f|*w_g+sup|g|*w_f`, applied recursively to (13), supplies
`O(rho^(1/4))` coefficient widths from (10). In particular `K<=11/2` and
`|b|<=1/2`. The source positions and distances are still unknown and their
complete joint compatible sets must be reconstructed, as in the exact affine
fiber construction. A genuine interval of these four unknowns is not an
unphysical latent-state defect.

**Consequences for branch dimension.** Direction auxiliaries need no independent
branch dimensions: add the shrinking interval bounds to their reverse or
bidirectional graph. At fixed nonlinear parameters, all remaining position
equations are affine in the four physical coordinates. If positions are kept
as lifted variables, products of a shrinking optical coefficient with a
bounded position have vanishing McCormick error. One need not subdivide a
position coordinate merely because the physical affine fiber is broad.

## 6. Fixed parameters: exact uniqueness versus relaxation ghosts

For a fixed physical parameter vector, the exact closed trace is either
undefined because a required root domain fails, or has exactly one collection
of ray/position states. The positive roots and the nonzero denominators give
this by induction. At a critical exit the nonnegative root is still unique.
This ray-state uniqueness is not identifiability of the physical parameters.

The exact convex hull of each reverse root does **not** by itself have this
property after coupling to other equations. Here is a scalar optical-block
counterexample at fixed physical coordinates:

\[
 n=3/2,\quad s=0,\quad c=1,\quad x=u=h=1/3,
 \quad z=t=\chi=\sqrt8/3.
\]

The beam angle is allowed since its tangent is `1/sqrt8<1/2`, and the wedge
is exactly zero. The true reverse/glass root is `sqrt(77)/6`. But consider
the convex hull of the reverse-root graph over the still-broad domain
`n=3/2, h in [-1,1]`. Its lower boundary is `sqrt5/2` and its upper boundary
is `sqrt(9/4-h^2)`. Therefore

\[
 d=B=5/4
\]

is allowed by that exact root hull at `h=1/3`, although it is not the true
root. All other reverse direction equations are satisfied. The flat-plate
positional increment `3x/B` is then false. This is a ghost of the convex
relaxation, not a second exact optical trace.

The state interval operator removes it immediately: fixed incoming `x,n`
make the interval for `B` a singleton, and also narrow the reverse root's
`(n,h)` rectangle to a point. This example proves why shrinking physical cells
must be propagated into auxiliary bounds; reusing broad root hulls cannot be
assumed to converge merely because the physical box width vanishes.

## 7. The exponent is optimal on the full prior

This section is a symbolic construction; no specified ray trace is evaluated
by software. Work on the x axis with zero speeds and phases, beam tangent
`b=2/5`, and all three indices `n=9/5`. The y beam is zero; at these phases
the y-axis exit normals are zero, so its branch is regular. All three wedge
tangents used below are strictly between zero and `3/10`, apart from the
first at its limiting value `3/10`; these lie inside the native prior.

At the limiting first wedge `m1=3/10`, the incoming momentum is `2/sqrt29`.
The exact first tangential component is

\[
 h_1=\frac{100+3\sqrt{2249}}{5\sqrt{3161}}.
\]

The scalar bounds `sqrt2249>237/5`, `sqrt3161<225/4` give `h1>43/50`.
Then `chi1<13/25`, while `c1>200/209` and `s1<3/10`; hence

\[
 x_1>\frac{172}{209}-\frac{39}{250}
     =\frac{34849}{52250}>\frac23. \tag{14}
\]

This first state is strictly regular by the full-prior first-exit theorem.

For any incoming momentum `x in [2/3,1)`, with this fixed `n=9/5`, there
is a unique positive critical slope `m_*(x)<3/10` satisfying

\[
 \frac{x+m\sqrt{n^2-x^2}}{\sqrt{1+m^2}}=1.
\]

Indeed the left side is strictly increasing in `m` on `[0,3/10]`, starts
below one, and at `x=2/3,m=3/10` exceeds one: use
`sqrt629/15>5/3` to bound its numerator above `7/6`, whereas
`sqrt(109)/10<21/20`. It is increasing in `x`, so the same holds for all
larger `x`. Equivalently, put `B=sqrt(n^2-x^2)`, `k_n=sqrt(n^2-1)` and

\[
 c_*(x)=\frac{x+B k_n}{n^2},\qquad
 s_*(x)=\frac{B-xk_n}{n^2},\quad m_*=s_*/c_*.
\]

Both components are positive, are unit-normalized, and obey the displayed
critical equation. The critical outgoing momentum is `c_*(x)>10/sqrt109>2/3`.

Choose the second face critical at the first state's limiting momentum,
and the third face critical at the second state's limiting momentum. Keep
those two face slopes fixed. Decrease the first wedge tangent to
`m1(epsilon)=3/10-epsilon`, with `epsilon>0` sufficiently small.

The first angular map has a finite strictly positive derivative in its face
slope, so

\[
 x_1(\epsilon)=x_1(0)-a\epsilon+O(\epsilon^2),\quad a>0.
\]

The second tangential map has strictly positive derivative in incoming `x`,
and its selected root is zero at the limit. Therefore

\[
 \chi_2(\epsilon)=b\epsilon^{1/2}+O(\epsilon^{3/2}),\qquad
 x_2(\epsilon)=x_2(0)-s_2b\epsilon^{1/2}+O(\epsilon),\quad b>0.
\]

The same reasoning at the third prism gives

\[
 \chi_3(\epsilon)=c\epsilon^{1/4}+O(\epsilon^{3/4}),\qquad
 x_3(\epsilon)=x_3(0)-s_3c\epsilon^{1/4}+O(\epsilon^{1/2}),
 \quad c>0. \tag{15}
\]

Both later exits are strictly transmitted for every sufficiently small
positive epsilon. All native parameter changes are `O(epsilon)`, since
native wedge angle is `atan(m1)` times its fixed degree conversion.
Comparing the two strict systems at epsilon and `2*epsilon` proves that
no uniform Hölder exponent greater than `1/4` can bound all ray-state
differences on the original strict physical domain. Using its closed boundary
is not essential to this negative conclusion.

The same exponent reaches the measured position for some allowed geometry.
The third tilted-exit position has change `O(sqrt(epsilon))`, whereas the
last slope satisfies

\[
 q_3(\epsilon)=c_3/s_3-(c/s_3^2)\epsilon^{1/4}
                                 +O(\epsilon^{1/2}).
\]

The final position is `e3+(d_W-m3*e3)q3`. Its quarter-power coefficient is
nonzero unless `d_W=m3*e3(0)`. The tilted exit does not depend on `d_W`;
at least one of the allowed values 50 and 200 has distance at least 75 from
`m3*e3(0)`. Choose that value, with any allowed fixed gap and source position.
This proves failure of every larger uniform exponent for the observation map
as well, without a forward numerical calculation or hidden calibration.

## 8. What is and is not now established

The missing contraction lemma has a positive answer for the explicit interval
operator: a physical cell alone supplies shrinking bounds on all direction
auxiliaries and all affine observation coefficients. Its worst critical
exponent is also characterized sharply. Raw root-hull relaxations need the
additional narrowing; the explicit ghost above shows why.

For actual finite-precision code, interval arithmetic inflation must tend to
zero as cells shrink. Fixed machine precision is not the arbitrary-refinement
theorem. Operations near a strict boundary may remain unresolved. In particular,
if a closed critical system fits the data but no strict one does, this
closed-outer algorithm need not finitely prove strict infeasibility.

No completed full18 global confinement, practical subdivision count, new
archive recovery or noise-free failure classification follows. Large prior
constants and the optimal quarter-power rate make a uniform fine-grid attack
unattractive. Their justified use is to tighten a data-driven exclusion
relaxation and to prove that auxiliary uncertainty does not create hidden
independent search dimensions.
