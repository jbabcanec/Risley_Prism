> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md)

# A wider terminal inverse band, and the old rotor reduction's precise scope

The new actual-model result is a stronger output-conditioned terminal
derivative bound. On the strict transmitted branch, retaining the full
native eighteen-degree terminal wedge prior and all fifteen other unknown
coordinates,

\[
 |F|<\tfrac32 d
 \quad\Longrightarrow\quad
 F_s\ge\frac{3d-2|F|}{11}>0.                              \tag{1}
\]

Here \(s\) is the effective terminal **face sine**, not a direction slope
or the physical wedge angle; \(d=d_W\) is distance and \(F\) is one screen
position. For a terminal wedge restricted to fifteen degrees the stronger
bound is

\[
 |F|/d<1019/597
 \quad\Longrightarrow\quad
 F_s\ge\frac{3057d-1791|F|}{11000}>0.                      \tag{2}
\]

These are conditional one-axis inverses, with the complete incoming state
held fixed as an unknown argument. They require no positive transmission
margin beyond strictness and no incoming-position bound. They do not
determine the fifteen remaining coordinates, construct a root, or establish
blind full18 recovery. All native phase, speed, glass, beam and geometry
constraints and physical prism order remain imposed.

## 1. Prior audit and a correction to novelty

`REGULAR_OPTICAL_BOUNDS_2026_09_17.md` already establishes the exact
output-eliminated derivative, a unique guarded quartic, and observation-
conditioned interval fibers. Its displayed \(|Y|\le d\) specialization is
not its strongest immediate consequence. Equations (6)--(7) in that note
give, before specialization,

\[
 Y_m\ge\frac{486}{2125}
       \left[d-\frac{19}{27}|Y|\right]>0
       \quad\text{for }|Y|/d<27/19.                       \tag{3}
\]

The proof holds on the full native terminal wedge prior. Since
\(dm/ds=(1-s^2)^{-3/2}\ge1\), this also bounds \(Y_s\) in that band.
The frozen v15 band \(6965/5662\) is narrower than \(27/19\); its valid
terminal result was therefore not a new band or angle extension. The
separate v15 fifteen-degree **joint inner inverse on a common transmission
margin class** is unaffected by this correction. Frozen files are unchanged.

`T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md` already composes the scalar
interval fibers with the exact complex rotor recurrence, includes the
zero-wedge arbitrary-speed/phase branch, and gives noisy fixed-speed planar
convex feasibility. Merely substituting a wider interval into that reduction
does not remove the fifteen-coordinate outer problem. The September 22
implicit and structured last-prism inverses concern frozen response slices;
the 200 moving samples do not supply those slices. `INVERSE_GRAPH_ATTACK`
also explains why the terminal change of residual preserves the full
Jacobian's rank and right kernel.

## 2. Exact contact ratio sharper than the old relaxation

Use the original terminal variables

\[
 q^2+R^2=1,\quad T^2=n^2-q^2,\quad R,T>0,\quad n\ge13/10,
\]
\[
 A_0=1+q^2R/T,\quad B_0=qR^2/T,\quad
 \vartheta=|B_0|/A_0=\frac{|q|R^2}{T+q^2R}.
\]

We prove the strict uniform bound \(\vartheta<3/11\). At fixed \(q\),
the ratio decreases as \(n\) increases. Reduce to \(n_0=13/10\), and put
\(r=R/T\in[0,10/13]\). Algebra gives

\[
 q^2=\frac{1-n_0^2r^2}{1-r^2},\qquad
 R^2=\frac{(n_0^2-1)r^2}{1-r^2},
\]
\[
 \vartheta^2=
 \frac{(n_0^2-1)r^4(1-n_0^2r^2)}
 {(1+r-r^2-n_0^2r^3)^2}.                                \tag{4}
\]

The denominator's unsquared factor is positive: it equals
\((1-r^2)(1+q^2r)\). Therefore the desired bound is equivalent to
positivity of

\[
 P(r)=\frac3{1000}\big(55601r^6+10140r^5-34970r^4
              -16140r^3-3000r^2+6000r+3000\big).          \tag{5}
\]

The control reconstructs (5) independently from (4). On each of the
sixteen intervals \([10j/(13\cdot16),10(j+1)/(13\cdot16)]\), it writes
the exact degree-six Bernstein expansion and verifies all seven coefficients
are positive. The least of all 112 coefficients is
\(1203411567/14974189568>0\). This is a whole-interval rational proof, not
a sample or optical evaluation. It includes the endpoints of the larger
closed scalar interval; the physical conclusion is strict throughout.

## 3. Derivative and interval inverse

Let \(m=s/c\), \(c=\sqrt{1-s^2}>0\), \(v>0\) be the outgoing vertical
component, and \(\Delta=T-R\). The old exact output elimination, in the
notation also used by v15, is

\[
 F_s=\frac{\Delta}{cR^2v}(dJ-FK),\qquad
 J=cA_0-sB_0,\quad K=sA_0+cB_0.
\]

Writing \(b_0=B_0/A_0\) cancels the face cosine:

\[
 F_s=\frac{\Delta A_0}{R^2v}
        \{d(1-mb_0)-F(m+b_0)\}.                          \tag{6}
\]

Since \(\Delta=(n^2-1)/(T+R)\ge n-1\ge3/10\), \(A_0\ge1\), and
\(R^2v\le1\), whenever the bracket lower is positive,

\[
 F_s\ge\frac3{10}
       \{(1-3M/11)d-(M+3/11)|F|\},\qquad |m|\le M.       \tag{7}
\]

For the full native terminal wedge prior, \(M=1/3\) yields (1). For
fifteen degrees, \(\tan15^\circ=2-\sqrt3<27/100\) yields (2).
The native stored-binary glass lower endpoint lies above \(13/10\); no
prior endpoint is tightened. No restriction on upstream wedge magnitude
is needed beyond the original strict physical guards that supply its
incoming unit direction. Other physical parameters remain unknown.

At fixed incoming state, the admissible projected-face interval is the old
connected monotone Snell interval. The clipped-output argument applies:
positive derivative whenever the output is in a band prohibits a return
through any level in that band. Thus any closed band \(I=[y_-,y_+]\)
strictly inside (1) or (2) has an empty or interval preimage. For candidate
distance \(d\ge d_-\), put \(W=\max(|y_-|,|y_+|)\) and let \(m_I>0\)
be (7) with \(d_-\) and \(W\). Then

\[
 \operatorname{diam}S(\xi,I)\le (y_+-y_-)/m_I.             \tag{8}
\]

This diameter holds within each fixed \(\xi\) fiber; it does not bound
the union across an upstream box. The machine certificate explicitly sets
`diameter_is_per_fixed_upstream_fiber=True` and
`whole_upstream_union_diameter_proved=False`. When a known rotor factor \(u\ne0\)
is held fixed, the corresponding physical sine-amplitude diameter is
bounded by (8) divided by \(|u|\). A zero rotor factor supplies no amplitude
readout. An interval whose center has no physical preimage can still be
compatible. Neither (8) nor the implementation requires that center root.

## 4. The guarded quartic remains exact on the enlarged bands

Retain the old incoming sine \(a\), position \(p\),
\(B=\sqrt{n^2-a^2}\), and \(g=a/B\). For symbolic output \(y\), define

\[
 W_q=y(1-mg)-(p+3g),\qquad L=d-m[p+(d+3)g].
\]

The quartic remains

\[
 (W_q+mL)^2-(a+mB)^2(L^2+W_q^2)=0.                       \tag{9}
\]

With \(|y|\le W\), the new band satisfies \(MW<d\).
At a physical point, \(L=(d-my)/G\), where the source-transfer factor
\(0<G<11/8\) is the previously proved universal bound. Hence

\[
 L\ge\tfrac8{11}(d-MW)>0.                               \tag{10}
\]

Retain (10), the original prior, and
\((W_q+mL)(a+mB)\ge0\). The exact identity
\(L-mW_q=(d-my)(1-mg)>0\) then selects the positive transmitted root,
just as in the old proof. Setting \((u,v)=(W_q,L)/\sqrt{L^2+W_q^2}\)
reconstructs the original one-axis relation. All source/geometry arguments
in (9) remain shared unknowns, not supplied measurements. No optical root
is isolated or instantiated here.

## 5. Center-free rotor necessities and their limit

For any fixed upstream tuple, invert each actual observation **band**, not
its center, to get two-axis rectangles \(R_k(\xi)\). Over a whole upstream
cell, externally certified rectangles must contain their entire union.
The terminal normal sequence has the old form
\(z_k=Ae^{i(\phi+k\omega)}\). Thus

\[
 z_{i+1}z_j-z_i z_{j+1}=0                                \tag{11}
\]

for all indicated pairs. This division-free identity holds when \(A=0\)
and does not select speed, phase, order or a nonzero amplitude branch.
If an exact collected interval evaluation of either real component of
(11) excludes zero on supplied whole-cell rectangles, every terminal
speed/phase is excluded simultaneously. Equality or missing resource budget
remains unresolved. Zero-containing rectangles cannot be excluded merely
by this homogeneous identity. The generic implementation retains repeated
squares and exact polynomial cancellation.

Equation (11) is a redundant consequence of the already known rotor
recurrence, not a new exact inverse reduction. Its implementation is a
cheap necessary test and never returns feasible. The source-only adapter
checks the actual reduced graph's terminal rotor identities and compiles
these quadratic consequences using its homogeneous tangent coordinates
\(U_k+iW_k\). Their common scale \(\sqrt{1+a_3^2}\) cancels, so (11) is
valid there too. It preserves the original native phase/speed guards, all
eighteen coordinates, sample contract and physical order. It does **not**
certify a data-derived rectangle or replace any original source constraint.

The general fixed-speed convex feasibility problem and noiseless ratio
readout remain those of the old T5 note. The new derivative bound improves
bandwise scalar sensitivity; neither that improvement nor (11) proves
useful whole-cell confinement of the fifteen shared upstream coordinates.
Full18 recovery, useful actual optical exclusions and computation cost
remain open. All controls use free algebra, exact scalar bounds, generic
nonoptical rectangles or symbolic source construction only.
