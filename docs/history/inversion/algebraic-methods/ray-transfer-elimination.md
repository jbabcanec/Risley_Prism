> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md)

# Exact elimination of internal ray positions

September 16, 2026. Mathematical reduction of the canonical three-prism,
per-axis model. No optimizer or forward-model experiment is used in this note.

The observation equations can be written using direction variables and affine
transfer coefficients alone. Every internal position, height, and propagation
length can be eliminated. The four geometry/source coordinates remain unknown.

## 1. One prism between flat reference planes

Use incoming air direction \((x,z)\), outgoing air direction \((u,t)\), glass
index \(n\), and

\[
 B=\sqrt{n^2-x^2},\qquad (X_g,Z_g)=(x/n,B/n).
\]

Let the tilted exit have slope \(m=V/Q\), with \(Q>0\), and define

\[
 D=QB-Vx,\qquad E=Qt-Vu,\qquad T=u/t.
\]

The quantities \(D,E\) here are normal components multiplied by the normal's
normalization factor; they are not the Cartesian error bounds used elsewhere.
The incoming/outgoing unit directions and transmitted branch give

\[
 Q(u-x)=V(B-t),\quad u^2+t^2=1,\quad E\ge0.
\]

For the strictly transmitted original branch \(E>0\). The closed outer branch
permits \(E=0\).

Let \(P\) be the position at the flat entry. Thickness is 3. Write \(G\) for
the distance from the exit plane's base height to the next flat reference
plane: \(G=\mathrm{gap}\) after the first two prisms, and \(G=d_W\) after
the third. Exact line intersection gives

\[
 P_{\rm exit}=\frac{P+3x/B}{1-(V/Q)x/B},\qquad
 P_{\rm next}=(1-(V/Q)u/t)P_{\rm exit}+G u/t.
\]

The prior-derived margins from `GLOBAL_OPTICAL_MARGINS.md` imply

\[
 B\ge4/5,\quad D\ge7/15,\quad t\ge\delta_i>0.
\]

These are uniform consequences of the original prior, not newly imposed
calibrations. Thus division is legitimate and gives the exact affine transfer

\[
 P_{\rm next}=A P+3B^{\rm tr}+G T,
 \qquad
 A=\frac{BE}{tD},\quad B^{\rm tr}=\frac{xE}{tD},\quad T=\frac ut. \tag{1}
\]

Equivalently, the two-dimensional affine matrix is

\[
 \begin{pmatrix}P_{\rm next}\\1\end{pmatrix}
 =\begin{pmatrix}A&3B^{\rm tr}+GT\\0&1\end{pmatrix}
  \begin{pmatrix}P\\1\end{pmatrix}.
\]

In particular \(A\ge0\), and \(A>0\) on the strict branch. Neither the
formula nor its proof divides by \(E\) or \(A\). A zero gain at the closed
critical boundary is allowed.

### A division-free version

If retaining one flat-plane coordinate per stage is preferable, introduce

\[
 L=BP+3x,\quad Z=tD,\quad K=Gu,
 \qquad P_{\rm next}Z=EL+KD.
\]

Every displayed equation is at most quadratic. Since \(Z\ge(7/15)\delta_i>0\),
clearing this denominator introduces no additional parameter solutions.
Per-plane rational coordinate scales can be used to keep these coefficients
moderate. The full composition below removes the flat-plane coordinates too.

## 2. Direction identities strengthen the transfer bounds

Let \(R^2=Q^2+V^2=1+a^2\), where \(a\) is the wedge tangent, and let
\(S=Qx+VB=Qu+Vt\) be the shared tangential component. Unit norm gives

\[
 D^2+S^2=R^2n^2,\qquad E^2+S^2=R^2,
\]

and hence the common invariant

\[
                 D^2-E^2=(1+a^2)(n^2-1). \tag{2}
\]

The right-hand side depends on the prism's material and wedge, but not on
sample time or transverse axis. It can therefore be represented by shared
quadratic auxiliaries and reused across samples and axes.

Put \(C=B-t\). The tangential equation implies

\[
 D-E=(Q^2+V^2)C/Q.
\]

Since \(D>0\), \(E\ge0\), and (2) has positive right-hand side, \(D>E\)
and consequently \(C>0\). Useful rational bounds on the present prior are

\[
                 24/85\le C\le151/100. \tag{3}
\]

For the lower bound, \(D\le nR\) and \(E\le R\) give

\[
 D-E=\frac{R^2(n^2-1)}{D+E}\ge R(n-1),
 \quad C\ge(Q/R)(n-1)\ge(16/17)(3/10)=24/85.
\]

For the upper bound, \((D-E)^2\le D^2-E^2\), so
\(C\le(Q/R)\sqrt{n^2-1}\le\sqrt{(181/100)^2-1}<151/100\).
All these inequalities also hold at \(E=0\).

### A small uniform gain bound

The crude formula \(A=BE/(tD)\) suggests an unnecessarily large bound
proportional to \(1/\delta_i\). Sign consistency gives instead

\[
          0\le A\le\min\{2,\ 1+1/(3\delta_{i-1})\}. \tag{4}
\]

To prove this, write

\[
 A=\frac{1-mu/t}{1-mx/B},\qquad u-x=mC,\qquad C>0.
\]

If \(mu\ge0\), then \(mu-mx=m^2C\ge0\). When \(mx\ge0\),
\(t<B\) gives \(mu/t\ge mx/B\), so \(A\le1\). When \(mx<0\),
the numerator is at most one and the denominator exceeds one, with the same
conclusion.

If \(mu<0\), put \(a_m=|m|\), \(U=|u|\), and \(X=|x|\). Then
\(X=U+a_mC\), so \(t\ge z>0\), and the denominator of \(A\) is at least
one. Consequently \(A\le1+a_mU/t\le1+1/(3z)\).
Furthermore,

\[
 t^2-z^2=X^2-U^2=a_mC(X+U)\ge2a_mCU.
\]

Bound (3) gives \(2C>1/3\ge a_mU\), hence \(t^2\ge a_m^2U^2\).
Thus \(a_mU/t\le1\) and \(A\le2\). This completes the proof of (4).

Using \(\delta_0=8/9\), convenient stage caps are therefore

\[
 \overline A_1=11/8,\qquad \overline A_2=\overline A_3=2,
 \qquad |B_i^{\rm tr}|\le(5/4)\overline A_i,
 \qquad |T_i|\le1/\delta_i. \tag{5}
\]

The shift bound uses \(|x/B|\le5/4\). The additional identity
\(A_i x_i=B_i^{\rm tr}B_i\), with \(x_i\) interpreted as that prism's
incoming horizontal component, is quadratic and valid. It should not be
mistaken for a relation using the outgoing horizontal component.

## 3. Compose all three prisms before using observations

The first flat-plane position is

\[
               P_1=\mathrm{source}_{\rm axis}+6b_{\rm axis}.
\]

Write the three transfers as \((A_i,B_i^{\rm tr},T_i)\). Define

\[
 K_2=A_2A_1,\quad K=A_3K_2,
\]

\[
 H_2=A_2B_1^{\rm tr}+B_2^{\rm tr},\quad
 H=A_3H_2+B_3^{\rm tr},
\]

\[
 J_2=A_2T_1+T_2,\quad J=A_3J_2.
\]

The workpiece observation is exactly

\[
 Y=K\,\mathrm{source}_{\rm axis}
       +6K b_{\rm axis}+3H+\mathrm{gap}\,J+d_W T_3. \tag{6}
\]

No internal positions or heights occur. Every assignment above is quadratic
after introducing its named auxiliary. The four original affine unknowns
\((d_W,\mathrm{gap},\mathrm{source}_x,\mathrm{source}_y)\) stay free and share
their original priors across both transverse axes and all sample times.

For fixed fourteen nonlinear coordinates, stack the sampled observations and
write

\[
 Y=\beta(q)+\mathcal A(q)\ell,\qquad
 \beta=6Kb+3H,
\]

where an x-axis row of \(\mathcal A\) is \((T_3,J,K,0)\) and a y-axis row
is \((T_3,J,0,K)\). This is the exact mathematical affinity used by the earlier
affine-exclusion primitive; the transfer construction exposes its coefficients
without tracing positions.

### Compact coefficient bounds

With \(\overline B_i=(5/4)\overline A_i\) and
\(\overline T_i=1/\delta_i\), valid rational bounds are

\[
 0\le K\le\overline A_3\overline A_2\overline A_1\le11/2,
\]

\[
 |H|\le\overline A_3(\overline A_2\overline B_1+\overline B_2)
                  +\overline B_3,
\]

\[
 |J|\le\overline A_3(\overline A_2\overline T_1+\overline T_2).
\]

Likewise \(|\beta|\le3\overline K+3\overline H\) and
\(|Y|\le8\overline K+3\overline H+15\overline J+200\overline T_3\).
These are prior-wide containment bounds, not estimates fitted to a true system.

## 4. Equivalence and limits

For every original strictly admissible trace, algebraic substitution gives
(1)-(6). Conversely, if the direction equations select the same transmitted
branch and satisfy the stated positive denominator bounds, they uniquely
determine every transfer coefficient. Starting from \(P_1\), the affine
recursion reconstructs a unique ordinary trace, and (6) is its final output.
Thus eliminating the internal positions introduces no extra solutions by
division or denominator clearing. Signed propagation remains allowed exactly
as in the canonical model.

The original strict TIR condition still means \(E>0\); replacing it by
\(E\ge0\) is an explicitly closed outer extension. Conservative rational
angular priors are also outer extensions. Those choices should not be hidden
under a claim of exact equality with the original strict prior.

The reduction does not assert invertibility of the affine transfer at
\(E=0\), inverse uniqueness, recovery from arbitrary data, or tightness of a
quadratic relaxation. Its contribution is an exact, smaller observation graph
with bounded auxiliaries and all eighteen physical inputs still unknown.
