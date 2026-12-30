> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md)

# Nonuniform phase-obstruction envelopes for the full eighteen-parameter prior

September 17, 2026. Exact rational scalar inequalities and synthetic controls;
no optical forward evaluation, inverse decision or archive input. This extends
the fixed small-angle theorem in
[OUTSIDE_OBSERVABILITY_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OBSERVABILITY_2026_09_17.md)
without changing that frozen note or its validation evidence.

## 1. A conditional theorem with computable constants

Retain the complete original full18 prior. Supply three possibly different
normal-amplitude envelopes \(S_i\), and a common beam sine envelope \(X_0\):

\[
 |\sin(a_{x,i})|\le S_i\le1/3,\qquad
 \max(|\sin\beta_x|,|\sin\beta_y|)\le X_0\le1/2.
\]

These bounds define a subfamily of the original prior; they do not assign
known values to the eighteen unknown physical coordinates. They can be
larger than the necessary original sine bounds as conservative outer bounds.
All original phase/speed ranges, three independent glass-index ranges, both
geometry ranges and both beam-position ranges remain free. Physical prism
order is preserved. No speed separation or sampling assumption is used.

**Envelope theorem.** If the scalar inequalities below close, they return
positive rational constants \(M_1,M_2,M_3\) such that changing only prism
\(j\)'s phase gives

\[
 \sup_{t\in\mathbb R}\|F(\theta;t)-F(\theta';t)\|_\infty
 \le M_j|\sin a_{x,j}|\,|\Delta a_{y,j}|_{\rm rad}.
 \tag{1}
\]

Every member of the specified envelope subfamily, including the altered
phase, is strictly transmitted and forward at all times. The constants bound
both axes; distinct beam sine envelopes can instead be processed separately
and their resulting constants combined by \(M_j=\max(M_{x,j},M_{y,j})\).

For \(0<d\le18^\circ\), choose a phase change of magnitude \(d\) toward the
interior of its original \([-18^\circ,18^\circ]\) range. If

\[
 M_j\left(\frac\pi{180}\right)^2
                 |a_{x,j}|_{\rm deg}d_{\rm deg}\le\eta,
 \tag{2}
\]

both systems are compatible with the actual ideal observation \(y=F(\theta)\)
at deterministic allowance \(\eta\). Every estimator's worst native phase
error at that observation is at least \(d/2\). In particular \(d=0.003^\circ\)
gives lower error \(0.0015^\circ\), strictly larger than the requested 0.001.
The bound holds for arbitrarily long, dense or irregular observations.

Failure of an envelope inequality means **uncertified envelope**. It does not
mean that a physical system is impossible, that a recorded pattern is invalid,
or that accuracy is impossible. The output constant is a sufficient upper
sensitivity bound; its size is not a lower sensitivity bound.

## 2. A sharper monotone envelope for the directions

For one transverse axis at one prism, let \(x\) be the incoming horizontal
unit air direction, \(s\) the horizontal unit exit normal, and \(n\) the glass
index. Set

\[
 c=\sqrt{1-s^2},\quad B=\sqrt{n^2-x^2},\quad
 h=cx+sB,\quad \chi=\sqrt{1-h^2},
\]

\[
 u=ch-s\chi,\qquad v=sh+c\chi.
 \tag{3}
\]

The pair \((u,v)\) is the outgoing unit air direction. These are exact
algebraic identities for the reduced per-axis model, derived in the preceding
note. The scalar envelope calculation does not evaluate a chosen ray trace.

Suppose \(|x|\le X<1\), \(|s|\le S<1\), and
\(n_-\le n\le n_+\), where throughout this note

\[
 n_-=13/10,\qquad n_+=181/100.
\]

These rational bounds contain both stored original index endpoints. Define
\(C=\sqrt{1-S^2}\), and require

\[
                             n_- C>X.\tag{4}
\]

To prove the relevant monotonicity, write \(D=cB-sx\). Condition (4) implies
\(D>0\) throughout the rectangular \((x,s,n)\) domain: if \(sx\le0\), it
is immediate; otherwise \(c^2B^2-s^2x^2=n^2c^2-x^2>0\). Then

\[
 h_x=D/B>0,\qquad h_s=D/c>0.
\]

At fixed \(n\), the maximum of \(h\) occurs at \(x=X,s=S\). At that corner
\(h_n=Sn/B\ge0\), so maximize \(n\) afterward. Do not assert that \(h\)
is increasing in \(n\) when \(s<0\). Symmetry under
\((x,s)\mapsto(-x,-s)\) gives the minimum. Consequently

\[
 |h|\le H:=CX+S\sqrt{n_+^2-X^2}.
 \tag{5}
\]

Require \(H<1\). For the outgoing angle
\(\psi=\arcsin h-\arcsin s\),

\[
 \psi_x=D/(B\chi)>0,\qquad
 \psi_s=\frac{D/\chi-1}{c}>0,
 \quad D^2-\chi^2=n^2-1>0.
\]

Again, only after maximizing \(s\) is monotonicity in \(n\) needed. The
maximum is
\(\psi_* =\arcsin H-\arcsin S\in[0,\pi/2)\); the minimum is its negative.
Thus every ray is forward, and the exact corner envelopes are

\[
 |u|\le X^+:=CH-S\sqrt{1-H^2},\qquad
 v\ge\sqrt{1-(X^+)^2}>0.
 \tag{6}
\]

This allows outgoing horizontal bounds substantially above 1/2. There is no
fixed 2-degree wedge or 5-degree beam restriction. The recursion does require
the whole independent-normal envelope to be transmitted, which is stronger
than checking the trajectory's finitely many observed phases.

## 3. Exact rational implementation of the directional bounds

All quantities in the implementation are rational upper/lower bounds. For
each prism, given rational \(X,S\), enclose the three scalar roots:

\[
 C_-\le\sqrt{1-S^2}\le C_+,\quad
 B_-\le\sqrt{n_-^2-X^2},\quad
 \sqrt{n_+^2-X^2}\le B_+.
\]

Require \(C_->0,B_->0,n_-C_->X\). Compute an outward rational upper bound
\(\overline H\ge C_+X+SB_+\) and require \(\overline H<1\). Choose
\(R>0\) with \(R^2\le1-\overline H^2\). Compute

\[
 \overline X^+\ge C_+\overline H-SR,
 \qquad 0\le\overline X^+<1,
 \qquad 0<Z,\quad Z^2\le1-(\overline X^+)^2.
 \tag{7}
\]

Because the subtracted root is bounded downward, (7) is a valid upper bound
in (6). Set the next incoming horizontal bound to \(\overline X^+\).
The program retains all these rational witnesses in its result.

For a rational radicand \(r\ge0\) and a chosen binary precision \(b\), let

\[
 k=\left\lfloor\sqrt{\left\lfloor2^{2b}r\right\rfloor}\right\rfloor.
\]

Then \(k/2^b\le\sqrt r\le(k+1)/2^b\); if the lower endpoint squares
exactly to \(r\), both endpoints are equal. The implementation uses integer
`isqrt` and checks no floating square root. Positive bounds lost at a selected
finite precision cause an uncertified result, never a false physical exclusion.
Nonnegative upper coefficients are optionally rounded upward to dyadics to
control rational expression size; lower margins are rounded downward.

The degree-input helper uses Machin's identity with alternating rational
arctangent bounds to enclose \(\pi\), then the degree-nine upper Taylor
polynomial for sine at the upper radian endpoint. For caps up to 25 degrees,
the argument is below 1/2, where sine is increasing and the alternating
remainder has the required sign. These are scalar angle inequalities.

## 4. Positions and propagation margins

The unknown initial beam position has absolute value at most 5. With
\(Z_0>0\), \(Z_0^2\le1-X_0^2\), start with

\[
 P_1\ge5+6X_0/Z_0.
\]

At a prism, use the directional bounds above and define rational upper bounds

\[
 m_*\ge S/C_-,\quad g_*\ge X/B_-,\quad q_*\ge\overline X^+/Z.
\]

Choose a positive lower margin

\[
                         0<d_*\le1-m_*g_*.
\]

For thickness 3 and the full geometry prior, compute

\[
 E\ge\frac{P+3g_*}{d_*},\qquad
 P^+\ge E+q_*(G+m_*E),\qquad (G_1,G_2,G_3)=(15,15,200).
 \tag{8}
\]

These bound positions using the signed propagation of the canonical model.
They add no path-length positivity condition. The corresponding exact
positional identities are
\(e=(p+3g)/(1-mg)\), \(p^+=(1-qm)e+qG\), with
\(g=x/B,m=s/c,q=u/v\). The two compared systems have the same unknown
geometry and index values; the proof holds uniformly over their prior ranges.

## 5. Nonuniform finite-difference recurrence

At one prism, let \(d_x,d_s,d_p\) denote the absolute differences in incoming
horizontal direction, projected normal and incoming position. Write all
coefficients below as upper bounds; rounding them upward preserves the proof.

First define

\[
 L_g=\frac{n_-^2}{B_-^3},\qquad L_m=C_-^{-3},\qquad
 a=1+\frac{SX}{B_-},\qquad b=n_++\frac{SX}{C_-},\qquad
 k=\frac{\overline H}{R}.
\]

Then \(|\Delta g|\le L_gd_x\), \(|\Delta m|\le L_md_s\),
\(|\Delta h|\le ad_x+bd_s\), and \(|\Delta\chi|\le k|\Delta h|\).
For \(L_g\), the derivative
\(n^2/(n^2-x^2)^{3/2}\) increases with \(|x|\) and decreases with \(n\)
on this domain, justifying use of \(n_-\) rather than an unproved fixed index.

For outgoing directions, take

\[
 U_x=(1+Sk)a,\qquad U_s=(1+Sk)b+1+\overline H S/C_-,
\]

\[
 V_x=(S+k)a,\qquad V_s=(S+k)b+\overline H+S/C_-.
\]

These follow by subtracting the products in (3), using
\(|\Delta c|\le(S/C_-)d_s\), \(|h|\le\overline H\), \(c\le1\),
\(\chi\le1\). Thus \(|\Delta u|\le U_xd_x+U_sd_s\), and analogously
for \(\Delta v\). The slope difference is bounded by

\[
 Q_x=\frac{U_x}{Z}+\frac{\overline X^+V_x}{Z^2},\qquad
 Q_s=\frac{U_s}{Z}+\frac{\overline X^+V_s}{Z^2}.
\]

Subtracting the intersection identity before applying absolute values gives

\[
 |\Delta e|\le W_pd_p+W_xd_x+W_sd_s,
\]

\[
 W_p=d_*^{-1},\quad W_x=\frac{(3+Em_*)L_g}{d_*},\quad
 W_s=\frac{Eg_*L_m}{d_*}.
\]

For the next flat position, define

\[
 A_p=(1+q_*m_*)W_p,
\]

\[
 A_x=(1+q_*m_*)W_x+(G+m_*E)Q_x,
\]

\[
 A_s=(1+q_*m_*)W_s+(G+m_*E)Q_s+q_*EL_m.
\]

Then \(d_{p^+}\le A_pd_p+A_xd_x+A_sd_s\).

For prism \(j\)'s normal perturbation alone, put \(u_0=v_0=0\) and
\(e_{ij}=1\) when \(i=j\), zero otherwise. Iterate

\[
 u_i=U_{x,i}u_{i-1}+U_{s,i}e_{ij},\qquad
 v_i=A_{p,i}v_{i-1}+A_{x,i}u_{i-1}+A_{s,i}e_{ij}.
 \tag{9}
\]

The desired constant is \(M_j=v_3\), or any rational upper bound. This is a
three-stage inequality recurrence. It supplies a bound on every member of
the envelope subfamily, not a simulation of one member. Applying the phase
Lipschitz bound to the two quadrature normal projections proves (1).

## 6. Implementation and synthetic scalar controls

The executable is
[outside_phase_envelopes.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/outside_phase_envelopes.py).
It has no numpy/scipy dependency and imports no package from the optical
codebase. It accepts rational/decimal angle caps, runs the inequalities above,
and returns their rational witnesses. Its core `build_envelope` also accepts
normal and beam-sine bounds directly. Example commands from the repository root:

```text
python experiments/outside_phase_envelopes.py --self-test --output experiments/results/outside_2026_09_17/phase_envelopes_scalar_controls.json
python experiments/outside_phase_envelopes.py --wedge-caps 0.25 4 8 --beam-cap 12
```

The saved synthetic controls use predetermined envelopes, without reading any
archived specifications. Examples, with decimal values for orientation only:

- Wedges bounded by (2,2,2) degrees and beams by 5 degrees: all stages certify;
  \(M\) is approximately (719.40,662.47,604.43). With phase change 0.003 degrees
  and allowance \(10^{-5}\), sufficient weak-wedge thresholds are approximately
  (0.01521,0.01652,0.01810) degrees. The exact report stores slightly smaller
  rational threshold bounds. This sharpens the earlier fixed-envelope constants.
- Wedges bounded by (0.25,4,8) degrees and beams by 12 degrees: all stages
  certify; \(M\) is approximately (1060.07,993.84,877.30).
- Reversing those wedge envelopes to (8,4,0.25) degrees changes the constants
  to approximately (983.67,836.94,738.12). No permutation symmetry is presumed.
- Wedges bounded by (0,0,18) degrees and beams by 25 degrees certify, including
  a final horizontal-direction upper bound approximately 0.79915. This checks
  that the method does not impose the old 1/2 directional restriction.
- The (18,18,18)-degree, 25-degree-beam envelope is uncertified at the second
  prism. This says nothing about the admissibility of particular trajectories
  in that envelope.

Controls also check square-root enclosure nesting, signed rational rounding,
the Machin enclosure, the independent algebraic identity
\(\sin18^\circ=(\sqrt5-1)/4\), a flat-prism envelope, exact ambiguity-threshold
inequalities, and invalid inputs. Scalar-control JSON records zero optical
evaluations and zero archive records read, together with source/proof hashes.

## 7. What may and may not be inferred

The theorem is conditional on explicit envelope inequalities that can be
checked with rational arithmetic. Successful bounds imply an all-time
finite-noise obstruction when the weak-wedge condition also holds. They do
not imply an optical recovery, blind localization, noiseless ambiguity, or
classification of the entire original prior. No archive applicability or
population count is claimed in this note.

The ideal observation \(y=F(\theta)\) contract is essential. If a particular
observation has separately certified discrepancy
\(\|y-F(\theta)\|_\infty\le\epsilon\), require \(\epsilon\le\eta\) and
replace the right side of (2) by \(\eta-\epsilon\). A theorem for clean
observations does not automatically cover every possible error vector that
uses the entire allowance. The original floating-point simulator's discrepancy
is not assigned a value by these scalar controls.

No positive TIR margin is invented for an uncertified box. The monotone-corner
bound is deliberately sufficient and may refuse envelopes containing valid
individual systems. Narrower valid envelopes may help, but tuning against
observations, evaluating optical candidates, and auditing archive applicability
are separate activities from the symbolic/scalar work reported here.
