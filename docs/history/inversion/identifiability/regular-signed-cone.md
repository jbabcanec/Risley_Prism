> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REGULAR_SIGNED_CONE_2026_09_17.md)

# A direct beam, glass and rotor constraint from the observed position

September 17, 2026. Short mathematical corollary with exact scalar/polynomial
controls. No optical evaluation, inverse decision, observation fixture,
archive input or recovery run. All earlier frozen notes and reports remain
unchanged.

## A physical-coordinate separator with no hidden ray variables

Fix one axis and one observed time. Let `x0=sin(beta)` be the incoming unit
air horizontal component, and let the three projected exit normals be

\[
 s_i=\sin(\alpha_i)\cos(2\pi N_i t+\phi_i)
 \quad\hbox{or}\quad
 s_i=\sin(\alpha_i)\sin(2\pi N_i t+\phi_i).
\]

The two formulas use the same physical rotors. Native angles are converted
to radians inside these functions. Suppose, for a sign `sigma in {-1,+1}`,

\[
 \sigma x_0\ge0,\qquad \sigma s_i\ge0\quad(i=1,2,3).         \tag{1}
\]

These are conditions on the parameter region being tested, not conclusions
silently inferred from the data. Define the nonnegative physical expression

\[
 V=\sigma\left[x_0+\sum_{i=1}^3(n_i-1)s_i\right].
\]

For the complete original prior and every closed transmitted explanation,

\[
 \boxed{\displaystyle
 \sigma Y\ge -5+50\frac{V}{\sqrt{1-V^2}},\qquad 0\le V<1.}  \tag{2}
\]

In particular, if the measured coordinate has deterministic allowance `eta`
and `M=sigma*y+eta`, then `M<-5` excludes the whole cone (1). For `M>=-5`,
every compatible explanation in that cone must obey

\[
 \boxed{\displaystyle
 V\le\frac{M+5}{\sqrt{2500+(M+5)^2}}.}                     \tag{3}
\]

Equivalently, after retaining the cone signs, a division-free necessary test is

\[
 [2500+(M+5)^2]V^2\le(M+5)^2.                              \tag{4}
\]

This couples actual unknown beam angles, all three indices, wedges, phases
and speeds directly. The workpiece distance, common gap and both source
positions retain their entire original ranges. There are no inferred
frequencies, optical state variables, fitted nuisance values or statistical
assumptions in this inequality.

## Proof: positive gains preserve the source bound

Reflect the scalar equations if needed, so `x0,s_i>=0`. Let outgoing
horizontal momenta and slopes be `x_i,q_i`, glass slopes `g_i`, and source
gains `A_i`. The exact identities from
[RAY_TRANSFER_ELIMINATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md) give

\[
 x_i-x_{i-1}=s_i(D_i-\chi_i)\ge s_i(n_i-1)\ge0.              \tag{5}
\]

The middle inequality uses
`D_i^2-chi_i^2=n_i^2-1` and `D_i+chi_i<=n_i+1`.
Thus all air momenta, air slopes and glass slopes are nonnegative.

Also `0<=A_i<=1` in this cone. Indeed `m_i=s_i/c_i>=0`, and
`u_i>=x_{i-1}>=0`, while `B_i>t_i>0`. Hence
`m_i*q_i>=m_i*g_i`; the exact ratio

\[
 A_i=(1-m_iq_i)/(1-m_ig_i)
\]

has a nonnegative numerator no larger than its positive denominator. This
also includes zero gain at the closed critical boundary.

Put `K=A3*A2*A1`. Expanding the three exact signed position recurrences gives

\[
 Y=Kp_{\rm source}+6Kb
 +3(Kg_1+A_3A_2g_2+A_3g_3)
 +\mathrm{gap}(A_3A_2q_1+A_3q_2)+d_Wq_3.                  \tag{6}
\]

Here `b` is the incoming beam tangent and is nonnegative. Every term except
the source term is nonnegative. Since `0<=K<=1` and the original source
coordinate is at least `-5`, its contribution is at least `-5`, regardless
of whether that coordinate is positive or negative. Therefore

\[
 Y\ge-5+50q_3.
\]

Summing (5) gives `x3>=V`, and the slope map is increasing on `[0,1)`.
The existing positive vertical bound ensures `x3<1`, so also `V<1`.
This proves (2). Rearranging its nonnegative quantities proves (3)--(4).
No assumption about the signs of individual internal propagation lengths
was used; (6) is the exact affine transfer identity.

## A concrete ordinary regular region excluded at a retained zero time

The following example makes the region's scope explicit without constructing
or evaluating an optical system. Suppose a record retains `t=0`. Keep **all
original speeds, phase offsets, glass indices, distances and source positions**
free, and consider the parameter region

\[
 3/25\le\tan\alpha_i\le1/8\quad(i=1,2,3),\qquad
 0\le x_{0,x}\le1/100,\quad |x_{0,y}|\le1/100.             \tag{7}
\]

Its wedges lie roughly between 6.84 and 7.13 degrees. No zero wedge, stationary
speed, speed collision or sampling return is required. The original native
phase interval is `[-18,18]` degrees. At zero time,

\[
 \cos\phi_i>19/20,\qquad
 \sin\alpha_i\ge\frac{3/25}{1+(3/25)^2}=75/634,
\]

so every horizontal projected normal satisfies

\[
 s_{x,i}>\frac{285}{2536}>\frac19.
\]

All indices remain in their complete prior, with `n_i-1>=3/10`; consequently
`V>1/10`. Equation (2) gives the observation-only conclusion

\[
 Y_x(0)>50/\sqrt{99}-5>1/40.                               \tag{8}
\]

Thus a retained observation with `y_x(0)+eta<=1/40` excludes the entire
region (7). The negative reflection has the corresponding reversed sign.
This statement is conditional on such an observation; none was read or
selected here.

The region (7) is uniformly strictly regular at **every real time**, not
merely at zero. For either axis use `|s_i|<=|tan(alpha_i)|<=1/8` and
`n_i<=181/100`. The usual direction induction gives

\[
 |h_i|,|x_i|\le1/100+3(181/100)/8=551/800<7/10.
\]

To verify the induction without assuming transmission, the input bound at
each stage first gives `|h_i|<7/10`, hence `chi_i>7/10`, and then

\[
 t_i\ge c_i\chi_i-|s_i h_i|
 >\frac7{10}\left(\frac{16}{17}-\frac18\right)
 =777/1360>1/2.
\]

The resulting unit ray has `t_i<=1` and `B_i<=181/100`, so
`|x_i-x_(i-1)|<= (181/100)/8`, closing the induction. The glass and
intersection margins remain positive; for example
`1-m_i*g_i>=1-(1/8)(5/4)=27/32`.
This family contains an open subset of the full18 parameter space, with broad
unknown nuisance ranges. The explicit region is a theoretical exclusion example,
not a newly classified scan or a numerical recovery test.

## Limits and evidence

When the signs in (1) are uncertain, retain the complementary sign regions;
(3) is not valid unconditionally for arbitrary mixed-sign rotors. The bound
can be imposed at several times, but it does not infer the signs at other
times or certify an entire inverse. For an axis/time with all four signs
verified, violating (3) or (4) excludes that entire physical region before
any fitting. The inequalities give joint constraints rather than individual
index/wedge identification.

[regular_signed_cone_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/regular_signed_cone_control.py)
and its
[source-bound report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/regular_signed_cone_2026_09_17/regular_signed_cone_control.json)
check the transfer expansion, sign-safe source bound cases, rational cone
constants, zero-time phase bound and uniform physical envelope. They contain
no optical model imports or evaluations. The proof is not a full formalization.
