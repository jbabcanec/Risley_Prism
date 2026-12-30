> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_SIMPLIFICATION_LEMMAS.md)

# Exact prior-based simplifications of the optical predicate

September 16, 2026. These lemmas specialize the already constructed optical
relation to the original full18 prior. They use exact algebra and inequalities;
no optical evaluation, archived case or inverse optimization is used. Existing
frozen source files and construction artifacts are unchanged.

## 1. Domain and notation

For one axis use the recurrence from
[EXPLICIT_OPTICAL_RELATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXPLICIT_OPTICAL_RELATION.md):

\[
\begin{gathered}
 X_0=b,\quad Z_0=1,\quad H_0=1+b^2,\qquad X^2+Z^2=H,\\
 Q=\sqrt{1+W^2}>0,\quad B=\sqrt{n^2H-X^2}>0,\\
 r=Q^2+V^2=1+V^2+W^2,\quad A=QX+VB,\\
 E=\sqrt{rH-A^2},\quad
 X^+=QA-VE,\quad Z^+=VA+QE,\quad H^+=r^2H,\\
 D=QB-VX.
\end{gathered}                                               \tag{1}
\]

Positive square roots select the physical branches. In the strict model the
exit radicand is positive. We will sometimes permit E=0 only while proving an
inequality; that does not enlarge the final strict compatibility relation.

The exact original prior implies the conservative rational bounds

\[
 13/10\le n\le\nu:=181/100,\qquad |V|\le1/3,
 \quad |b|\le1/2.                                         \tag{2}
\]

The actual glass endpoints are the binary64 rationals in
[exact_prior.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_prior.py); (2) contains them.
The wedge and beam bounds follow from tan(18 degrees)<1/3 and
tan(25 degrees)<1/2. They apply to either instantaneous rotor component,
independently of speeds, phases, collisions or zero wedges.

Every simplification below is conditional on this prior and on the preceding
retained exit-radicand conditions. It is not an unconditional identity for
arbitrary unrelated instantaneous inputs.

## 2. Flat entry and tilted intersection are automatically regular

Suppose H=X^2+Z^2>0 with Z>0. Then

\[
 Q^2=1+W^2\ge1,
\]

\[
 B^2=n^2H-X^2=(n^2-1)H+Z^2
       >\frac{69}{100}H>\frac{16}{25}H.
\]

Consequently Q>=1 and B>(4/5)sqrt(H). Also |X|<sqrt(H), so

\[
        D=QB-VX\ge B-|V||X|
                     \ge\frac7{15}\sqrt H>0.               \tag{3}
\]

Thus Q-radicand, B-radicand and D!=0 guards are redundant on this domain.
The root definitions still mean the positive roots; redundant domain guards
do not authorize arbitrary signs for those roots.

## 3. Forward output is automatic on the selected transmitted branch

**Forward lemma.** Assume H-X^2>0, Q>0, B>0, A=QX+VB,
r=Q^2+V^2 and E>=0 with E^2=rH-A^2. Then

\[
                         Z^+=VA+QE>0.                     \tag{4}
\]

This assertion needs no wedge cap or glass upper bound.

**Proof.** If VA>0, (4) is immediate. If VA<=0, the identity

\[
             Q^2X^2-A^2=-2VAB+V^2B^2\ge0
\]

implies Q^2H-A^2>=Q^2(H-X^2)>0. Hence

\[
       (QE)^2-(VA)^2
             =r(Q^2H-A^2)>0.
\]

Because QE>=0, this gives QE>|VA| and therefore (4). This includes VA=0
and proves the statement even when E=0 is provisionally allowed. The norm
identity \((X^+)^2+(Z^+)^2=r^2H\) propagates the hypothesis H-X^2>0 to the
next prism. Starting with H_0-X_0^2=1 completes the induction.

This strengthens the earlier presentation in
[GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md), where forward direction
was a hypothesis of the quantitative margin lemma. Here the selected root
implies forward direction; the previous quantitative margin then applies.
In particular, Z_i/sqrt(H_i)>=delta_i remains valid with the rational delta_i
defined there. No separate forward guard is needed for this recurrence.

The lemma does **not** say that squaring the optical equations preserves the
transmitted branch. E must still be the selected nonnegative/positive root;
an arbitrary signed solution of E^2=rH-A^2 is insufficient.

## 4. The first exit radicand is uniformly positive

At the first prism X=b, H=1+b^2 and H-X^2=1. From (2),

\[
 B^2=n^2+(n^2-1)b^2
          \le\frac{5\nu^2-1}{4}
          =\frac{153805}{40000}<4,
 \qquad H\le\frac54.
\]

Put m=V/Q, so |m|<=1/3. The exit radicand R_E=rH-A^2 satisfies

\[
 \frac{R_E}{Q^2}
    =(1+m^2)H-(b+mB)^2
    =1-2mbB+m^2\bigl[b^2-(n^2-1)H\bigr].                \tag{5}
\]

Using B<2, |b|<=1/2 and n>1 gives the lower bound

\[
 \frac{R_E}{Q^2}
  \ge1-\frac23-\frac5{36}(\nu^2-1)
  =\frac{413}{24000}>0.                                  \tag{6}
\]

All constants in (6) are rational and include the actual original prior.
Since Q^2>=1, the first homogeneous exit radicand itself is at least
413/24000. Thus its strict guard is also redundant. This is a first-prism
statement: the incoming ray at later prisms need not obey the original beam
tangent bound. Applying (6) again to those rays would be unjustified.

## 5. The remaining physical test and threshold sign

**Prior-specialized domain theorem.** For one three-prism axis under the
original prior, the full strict physical-domain conjunction is equivalent to
the sequential pair

\[
                   R_{E,2}>0,\qquad R_{E,3}>0.             \tag{7}
\]

**Proof.** The original guards imply (7). Conversely, at prism one the prior
and (6) establish every root's strict existence. Section 3 establishes positive
forward direction. Section 2 establishes D_1>0. Repeat Sections 2 and 3 at
prisms two and three, using their retained strict exit-radicand guards. Positive
indices follow from the prior. The homogeneous position denominator is

\[
                         L=\prod_{i=1}^3 Z_iD_i>0.        \tag{8}
\]

Therefore its nonzero guard also follows, proving the converse.

Both later exit guards remain strict and retained; no theorem here declares
them automatic. A compiler must preserve their domains even when the final
output expression happens to cancel a root. Replacing either by a nonnegative
guard would include the critical-transmission boundary of a different model.

For output T/L and threshold q, (8) gives the simpler exact comparison

\[
               \operatorname{sign}(T/L-q)
                     =\operatorname{sign}(T-qL).           \tag{9}
\]

The extra positive denominator factor in the original signed-denominator
comparison \((T-qL)L\) may therefore be removed. Signs of complete products
of known-positive Q_i, B_i, E_i, r_i, D_i and Z_i may likewise be replaced
by +1 while the prior and retained guards hold. Positive summands cannot be
removed or canceled merely because their signs are known.

For two axes and one observation, the mathematical nontrivial conjunction
consists of eta>=0, the four strict later-exit tests, and the four lower/upper
threshold comparisons. An implementation may retain redundant named entries
as constant-true checks for interface compatibility. Such a template is exact
only after conjoining its required prior; it is not the unrestricted
instantaneous template previously saved.

## 6. Use the exact rotor norm before clearing denominators

For the full18 rotor substitution at t_k=k Delta, define

\[
 U+iW=a\frac{(1+ip)^2(1+ih)^{2k}}
                  {(1+p^2)(1+h^2)^k}.
\]

The exact complex norm gives

\[
 U^2+W^2
   =a^2\frac{(1+p^2)^2(1+h^2)^{2k}}
                 {(1+p^2)^2(1+h^2)^{2k}}
   =a^2.                                                  \tag{10}
\]

Every denominator is positive. Thus one may set

\[
 r_i=1+a_i^2,\qquad
 H_i=(1+b^2)\prod_{j=1}^i(1+a_j^2)^2                     \tag{11}
\]

before eliminating or clearing rotor denominators. The expressions in (11)
have no speed or phase dependence. This avoids introducing artificial rotor
denominator powers into the homogeneous scale.

**Required interface condition.** If a specialized instantaneous template
introduces a_i alongside V_i,W_i, it must require V_i^2+W_i^2=a_i^2, or be
used only through a binding that establishes this identity exactly. The new
a_i symbols map to the existing unknown wedge coordinates, not to supplied
calibrations. Omitting the consistency condition for arbitrary independent
V_i,W_i,a_i would invalidate the norm and forward proofs.

All simplifications preserve all eighteen physical unknowns and all zero-
wedge, zero-speed and collision strata. They establish exact expression
reductions, not a runtime bound for inverse decisions or recovery results.
