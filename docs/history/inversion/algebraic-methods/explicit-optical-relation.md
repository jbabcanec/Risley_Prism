> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXPLICIT_OPTICAL_RELATION.md)

# An explicit nine-radical optical relation for one axis

September 16, 2026. Independent symbolic derivation of the sampled reduced
per-axis model in [fmodel.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/fmodel.py). No optical, optimizer,
or archived-case runs were used. This note gives the exact expression that a
branch-preserving radical-sign compiler can eliminate.

## 1. Homogeneous direction without a beam-normalization radical

For one transverse axis let b be its beam tangent and s its source coordinate.
Start the air direction at

\[
 X_0=b,\qquad Z_0=1,\qquad H_0=1+b^2.
\]

Maintain the invariant

\[
 X_i^2+Z_i^2=H_i>0,\qquad Z_i>0.
\]

The corresponding physical unit direction is (X_i,Z_i)/sqrt(H_i). The square
root in this interpretation is used only in the proof. It never needs to occur
in the constructed expression: H_i itself is retained and is a positive
polynomial in the instantaneous rotor components and b.

For each ordered prism write V_i for this axis's primary normal component and
W_i for its secondary component. On the x axis these are the rotor values
(U_i,W_i); on the y axis they are interchanged. Define

\[
 r_i=1+V_i^2+W_i^2>0.
\]

The notation r_i is the *squared* face-normal length, called R2 in code. There
is no radical sqrt(r_i) in the expression below.

## 2. Three radicals for one complete prism

Given incoming X,Z,H and index n>0, define in this order

\[
 Q=+\sqrt{1+W^2},\qquad
 B=+\sqrt{n^2H-X^2},
\]

\[
 A=QX+VB,\qquad
 E=+\sqrt{rH-A^2},\qquad r=1+V^2+W^2=Q^2+V^2,
\]

\[
 X^+=QA-VE,\qquad Z^+=VA+QE,\qquad H^+=r^2H.          \tag{1}
\]

Every square root is the positive real root. Its defining radicand must be
strictly positive for this physical branch. The nontrivial additional forward
condition is Z^+>0. The incoming Z>0 is inherited from the previous stage.

**Direction identity.** The invariant propagates because

\[
 (X^+)^2+(Z^+)^2=(Q^2+V^2)(A^2+E^2)=r^2H=H^+.
\]

**Exact Snell equivalence.** Put S=sqrt(H)>0 temporarily for the proof. Flat
entry sends the air ray to the glass unit ray (X,B)/(nS). The tilted face has
normal components (V,Q)/sqrt(r). Its scaled tangential component after multiplying
by the glass-to-air index ratio is A/(sqrt(r)S), and its positive transmitted
root is E/(sqrt(r)S). Therefore the exiting unit direction is

\[
 \left(\frac{QA-VE}{rS},\frac{VA+QE}{rS}\right)
       =\frac{(X^+,Z^+)}{\sqrt{H^+}},
\]

exactly (1). B>0 selects the flat-entry root and glass forward direction; E>0
selects the positive tilted-exit root. Z^+>0 preserves the forward air branch.
The squared equations without these sign choices would admit extra roots.

The original glass prior has n>=13/10, so the flat-entry radicand is automatically
positive for a unit incoming direction. Keeping its guard makes the expression's
meaning explicit and supports a broader instantaneous-input predicate.

## 3. Exact position transfer and the necessary scale factor

Let P denote a flat-entry position only for the derivation. Thickness is 3.
Let G be the gap to the next flat plane measured from the exit face's base
height: G=gap after prisms one and two, and G=d_W after prism three. Define

\[
                         D=QB-VX.
\]

The glass slope is X/B and the tilted-face slope is V/Q. The intersection is
well-defined precisely when D!=0, and then

\[
 P_{\rm exit}=\frac{Q(BP+3X)}{D}.
\]

The outgoing air slope is X^+/Z^+. Propagating to the next flat plane gives

\[
 P_{\rm next}=\left(1-\frac{VX^+}{QZ^+}\right)P_{\rm exit}
                         +G\frac{X^+}{Z^+}.
\]

Since QZ^+-VX^+=rE, substitution yields

\[
 \boxed{P_{\rm next}=
   \frac{rE(BP+3X)+G X^+D}{Z^+D}.}                       \tag{2}
\]

The factor r on the first two terms is essential. In normalized-direction
notation the physical glass component is B/S, the physical normal root is E/S,
the outgoing vertical component is Z^+/(rS), and the incident normal component
is D/S. Consequently the transfer gain is rBE/(Z^+D), not BE/(Z^+D). Omitting
r incorrectly mixes incoming and outgoing homogeneous scales.

The relation (2) permits signed propagation exactly as fmodel does. No positive
path-length condition is added. In particular, D!=0 suffices for the general
instantaneous-input relation; assuming D>0 without a prior argument would
discard valid signed-intersection branches of that more general relation.

On the actual wedge prior, |V|<=1/3 and n>=13/10 imply B>=4sqrt(H)/5,
|X|<=sqrt(H), and Q>=1. Hence D>=7sqrt(H)/15>0. This is a valid prior-specific
simplification, but it is not needed for the general expression or band test.

## 4. Eliminate every internal position by composing the transfers

For each prism define the four expression values

\[
 a_i^{\rm tr}=r_iE_iB_i,\qquad
 b_i^{\rm tr}=r_iE_iX_{i-1},\qquad
 c_i^{\rm tr}=X_iD_i,\qquad d_i^{\rm tr}=Z_iD_i.
\]

Here X_i,Z_i are the outgoing values after prism i. These are named polynomial
expressions in the radical tower, not new independent unknowns. Equation (2) is

\[
 P_{i+1}=(a_i^{\rm tr}P_i+3b_i^{\rm tr}+G_ic_i^{\rm tr})/d_i^{\rm tr}.
\]

Suppress the superscript tr in the following formulas. Define

\[
 L=d_3d_2d_1,\qquad K=a_3a_2a_1,
\]

\[
 J_b=a_3a_2b_1+a_3b_2d_1+b_3d_2d_1,
\]

\[
 J_g=a_3a_2c_1+a_3c_2d_1,\qquad J_w=c_3d_2d_1,
\]

\[
 T=K(s+6b)+3J_b+\mathrm{gap}\,J_g+d_WJ_w.                \tag{3}
\]

The final workpiece coordinate is T/L. These formulas are obtained by multiplying
the three homogeneous affine matrices

\[
 \begin{pmatrix}a_i&3b_i+G_ic_i\\0&d_i\end{pmatrix}.
\]

They contain no internal position or height variables and require no field
division. Their only nonpolynomial expression operations are the nine positive
square roots from (1). L!=0 follows from Z_i>0 and D_i!=0. All four affine
geometry/source unknowns remain unknown and enter (3) with their exact roles.

The temporary b_i in (3) are transfer coefficients, whereas the unindexed b
is the initial beam tangent. Neither denotes a supplied beam calibration.

## 5. Clear the observation denominator without assuming its sign

For observation y and allowance eta>=0, the two-sided error condition is

\[
                       |T/L-y|\le\eta.
\]

Under L!=0 it is exactly equivalent to the single radical-polynomial sign test

\[
                  \boxed{\eta^2L^2-(T-yL)^2\ge0.}         \tag{4}
\]

Equivalently, both (T-(y-eta)L)L>=0 and ((y+eta)L-T)L>=0 hold. Each version is
valid for either sign of L. Multiplying only by L and preserving the inequality
direction would be wrong when L<0. For eta=0, (4) enforces T=yL exactly.

The complete one-axis predicate consists of the sequential positive-radical
guards, Z_i>0, D_i!=0 for i=1,2,3, eta>=0, and (4). It is a statement about
expressions in the instantaneous physical inputs, not about an independently
chosen list of root signs. Any Boolean sign-elimination expansion must preserve
these guards, including equality branches in later comparisons.

## 6. Full eighteen-parameter substitution

For each prism, speed half-angle h_i, phase half-angle p_i and wedge tangent a_i
produce at the exact uniform sample t_k=k*Delta

\[
 U_{ik}+iW_{ik}=
 \frac{a_i(1+ip_i)^2(1+ih_i)^{2k}}
      {(1+p_i^2)(1+h_i^2)^k}.                            \tag{5}
\]

On the x axis substitute V_i=U_ik, secondary_i=W_ik, b=b_x, s=source_x;
on the y axis interchange U and W and use b_y,source_y. The same three indices,
gap and d_W enter both axes and every sample. Thus there are exactly nine
radical occurrences per axis and eighteen per two-axis sample. Some special
inputs simplify radicals, but no such simplification is required by the count.

All rational denominators in (5) are positive polynomials. After the fixed
single-sample radical-sign elimination, those are the only denominators that
need clearing when forming polynomial sign conditions in the eighteen native-
transformed coordinates. The homogeneous optical construction itself introduces
no divisions and requires no extra beam-normalization radical.

Conjoin the two axis predicates at every retained sample and the exact original
transformed prior. This preserves all eighteen unknowns. It introduces no
division by wedge magnitude, frequency, or frequency differences, so zero
wedges, zero speeds and exact collisions remain in the formula.

As a symbolic consistency check, at V=W=0 one has Q=r=1, B=sqrt(n^2H-X^2),
E=Z>0 and (X^+,Z^+,H^+)=(X,Z,H). Formula (2) reduces to
P_next=P+3X/B+GX/Z, exactly a parallel glass plate followed by an air gap.
The source/index ambiguity of a flat first plate is therefore retained.

## 7. Equivalence and limits

For an admissible fmodel trace, its unit directions supply the homogeneous
recurrence uniquely, and direct line-intersection algebra gives (2)-(4).
Conversely, strictly positive radicands select unique roots in their evaluation
order. The direction identity and the forward guards recover exactly the
selected Snell branch. Nonzero D_i and positive Z_i make every omitted
intersection well-defined, and the affine composition reconstructs its unique
final position. Thus the predicate is equivalent to the sampled mathematical
model, subject to the declared inputs and prior.

Replacing E>0 by E>=0 is a different closed outer model. Dropping root signs,
forgetting D_i!=0, adding positive path lengths, or omitting the r factor in
(2) also changes the represented relation. None is allowed in the exact compiler.

This construction supplies an explicit constant-depth radical expression for
the fixed-chain elimination step. It does not establish global injectivity,
successful inverse recovery, agreement with every floating-point guard in core,
or practical size of a fully expanded quantifier-free polynomial predicate.
