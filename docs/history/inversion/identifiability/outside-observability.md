> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OBSERVABILITY_2026_09_17.md)

# A quantitative weak-phase obstruction with every physical parameter unknown

September 17, 2026. Analytic derivation and exact rational scalar controls only.
No optical forward evaluation, inverse decision, archive replay or new recovered
case is involved. Read `HANDOFF.md` and the September 16 diary entries first.

## Result

Consider the original full eighteen-parameter prior, with the additional
**subfamily conditions**

\[
 |a_{x,i}|\le 2^\circ\quad(i=1,2,3),\qquad
 |\mathrm{bm\_ax}|,|\mathrm{bm\_ay}|\le 5^\circ.
\]

All three speeds, all three phases, all three glasses, both geometry distances,
both beam angles, both beam positions and all three wedge tilts remain unknown.
The other coordinate ranges are their complete original priors. No separation
of speeds, nonzero speed, positive wedge, prism permutation or hidden calibration
is assumed. The conclusion includes exact speed collisions and zero speeds.

**Theorem.** If at least one wedge obeys

\[
                         |a_{x,j}|\le 0.008^\circ,
\]

there is another allowed, strictly transmitted full18 system, differing only
in phase \(a_{y,j}\) by \(0.003^\circ\), whose ideal mathematical output differs
by less than \(10^{-5}\) in each axis **at every time**. Consequently, at the
actual ideal observation \(y=F(\theta)\), with deterministic observation allowance
\(\eta=10^{-5}\), every estimator has worst-case native-coordinate error at
least \(0.0015^\circ\) over the compatible full18 systems. It cannot guarantee
the requested error strictly below \(0.001\) in all eighteen coordinates.

The stronger wedge restriction \(0.005^\circ\) gives output difference below
\(6.19\times10^{-6}\), leaving more room for a separately certified model/data
discrepancy. The \(0.008^\circ\) theorem has less slack; its rational upper bound
is approximately \(9.89219\times10^{-6}\).

This is a population-independent obstruction on an explicit infinite subfamily.
It is **not a count of archived cases**, a global recovery algorithm, an
impossibility result at zero noise, or an explanation of the historical
noiseless optimizer failures. Equal nuisance coordinates in the constructed
pair are unknown to the estimator; they are not supplied as calibrated inputs.

## 1. Exact per-prism coordinates

Work separately on either transverse axis. Let \((x,z)\) be the incoming unit
air direction, with \(z>0\), let \(p\) be the position at the flat entry, and let
\(n\) be this prism's index. The projected exit normal is

\[
 s=\sin(a_x)\cos\gamma\quad\hbox{or}\quad
 s=\sin(a_x)\sin\gamma,\qquad c=\sqrt{1-s^2},\qquad m=s/c,
\]

where \(\gamma=2\pi Nt+a_y\), using radians inside trigonometric functions.
This follows directly from `fmodel.py` because
\(\tan(a_x)/\sqrt{1+\tan^2(a_x)}=\sin(a_x)\) on the prior.

The flat entry and the tilted exit combine exactly as

\[
 B=\sqrt{n^2-x^2},\quad g=x/B,\quad h=cx+sB,\quad
 \chi=\sqrt{1-h^2},\qquad
 u=ch-s\chi,\quad v=sh+c\chi.
\]

Here \(g\) is the glass slope and \((u,v)\) is the outgoing unit air direction.
The strict physical branch requires \(\chi>0\), \(v>0\). Writing \(q=u/v\),
the exact positional update to the next flat plane is

\[
 e=\frac{p+3g}{1-mg},\qquad
 p^+=e+q(G-me),\qquad G=(\mathrm{gap},\mathrm{gap},d_W).
\]

These are the same mathematical axis map as in `fmodel.py` and
`GLOBAL_OPTICAL_MARGINS.md`. They do not include the numerical clamps and
round trips in `core.fast_forward`.

## 2. This whole subfamily is uniformly strictly admissible

Use exact rational outer bounds

\[
 13/10\le n\le181/100,\quad |s|\le1/25,\quad
 |x_0|\le1/10,\quad |\tan(\mathrm{beam\ angle})|\le1/10.
\]

They follow from the stated angle restrictions and contain the stored index
endpoints, including the binary64 upper endpoint near 1.8. Since
\(|u|\le|h|+|s|\le|x|+(n+1)|s|<|x|+3/25\), induction gives
\(|x|\le1/10,11/50,17/50\) before the three exits. At each exit,

\[
 |h|\le17/50+(181/100)/25=1031/2500<1/2.
\]

All incoming and outgoing horizontal air components are therefore below
\(1/2\) in magnitude. Uniformly over arbitrary phases and times,

\[
 c\ge24/25,\quad \chi\ge6/7,\quad
 v\ge(24/25)(6/7)-1/50=281/350>4/5.
\]

These inequalities construct the strict branch inductively; they do not
presuppose successful physical tests at sample times. Also

\[
 B\ge6/5,\quad |g|\le5/12,\quad |m|\le1/24,\quad
 1-mg\ge283/288>49/50.
\]

Thus all entry/exit square roots, forward directions and propagation
denominators are uniformly positive for the **entire** subfamily, including
the altered phase and all intermediate phases. No perturbation crosses TIR.

The entry-position bound is initially \(|p|\le5+6/10<6\). The simple bounds

\[
 |p_i|\le(6,18,30)_i,\qquad |e_i|\le E_i:=(8,20,32)_i
\]

follow from

\[
 |e_i|\le\frac{50}{49}(|p_i|+5/4),\qquad
 |p_{i+1}|\le E_i+\frac58(G_i+E_i/24),
 \quad (G_1,G_2,G_3)=(15,15,200).
\]

This allows the signed propagation of the canonical model; no extra positive
path-length constraint is imposed.

## 3. Uniform finite-difference constants

Compare two trajectories with the same indices, geometry and beam source,
whose projected normal sequences may differ. Write \(d_x,d_s,d_p\) for
absolute differences at a given prism. All inequalities apply to either axis.

The elementary bounds above give

\[
 |\Delta g|\le d_x,\quad |\Delta c|\le d_s/24,\quad
 |\Delta m|\le(21/20)d_s,
\]

\[
 |\Delta h|\le(61/60)d_x+(11/6)d_s,\qquad
 |\Delta\chi|\le(7/12)|\Delta h|.
\]

For the glass bound, the derivative is
\(\partial_xg=n^2/(n^2-x^2)^{3/2}\le1690/1728<1\);
the maximum over \(n\ge13/10, |x|\le1/2\) occurs at the smallest index and
largest magnitude of \(x\). For the surface-slope bound, the stronger
\(c\ge99/100\) gives \(c^{-3}\le(100/99)^3<21/20\).
For \(h\), use \(|\partial_xh|\le61/60\) and
\(|\partial_sh|\le181/100+1/48<11/6\).
The root-difference bound uses only the scalar interval
\(h\in[-1/2,1/2]\), which contains both endpoints and their scalar segment.

Expanding the two outgoing direction differences yields

\[
 |\Delta u|\le(307/300)|\Delta h|+(49/48)d_s
             \le(21/20)d_x+3d_s,
\]

\[
 |\Delta v|\le(187/300)|\Delta h|+(13/24)d_s.
\]

Since both vertical components are at least \(4/5\) and both horizontal
components have magnitude at most \(1/2\),

\[
 |\Delta q|\le(5/4)|\Delta u|+(25/32)|\Delta v|
                 \le(9/5)d_x+5d_s.
\]

The exact intermediate coefficients in the last inequality are
\(206851/115200<9/5\) and \(14219/2880<5\). For positions, subtract the
two rational intersection formulas before bounding:

\[
 |\Delta e|\le\frac{50}{49}
 \left[d_p+(3+E_i/24)d_x+(7E_i/16)d_s\right],
\]

\[
 |\Delta p^+|\le\frac{197}{192}|\Delta e|
       +(G_i+E_i/24)\left[(9/5)d_x+5d_s\right]
       +(21E_i/32)d_s.
\]

The first formula uses
\(|\Delta(1-mg)|\le d_x/24+(7/16)d_s\). The second uses
\(p^+=(1-qm)e+qG\), bounding the coefficient of \(\Delta e\) by
\(1+(5/8)(1/24)=197/192\). Products retain the endpoint bounds already proved.

For a change of projected normal at prism \(j\) alone, initialize
\(U_0=V_0=0\) and, for \(i=1,2,3\), set \(d_i=1\) if \(i=j\) and zero
otherwise. Propagate the coefficients

\[
 W_i=\frac{50}{49}\left[V_{i-1}+(3+E_i/24)U_{i-1}
                                      +(7E_i/16)d_i\right],
\]

\[
 V_i=\frac{197}{192}W_i+(G_i+E_i/24)
                 \left[(9/5)U_{i-1}+5d_i\right]+(21E_i/32)d_i,
 \qquad U_i=(21/20)U_{i-1}+3d_i.
\]

This supplies exact constants

\[
 V_3^{(1)}=\frac{1005036210730381}{743487897600}<1352,\quad
 V_3^{(2)}=\frac{76310554097}{63221760}<1208,\quad
 V_3^{(3)}=\frac{350221}{336}<1043.
\]

Consequently, with \(M=(1352,1208,1043)\),

\[
 \sup_t\|F(\theta;t)-F(\theta';t)\|_\infty
       \le M_j\sup_t\max(|\Delta s_{x,j}(t)|,|\Delta s_{y,j}(t)|).
\]

The proof is pointwise in time. No time differentiation, FFT, nonresonance,
sampling gap, asymptotic expansion or numerical optical evaluation enters it.

## 4. Construct the two compatible full18 systems

If phase is nonpositive, add \(0.003^\circ\); if positive, subtract that amount.
Both phases lie in the original interval \([-18^\circ,18^\circ]\).
All other physical coordinates of \(\theta'\) equal those of \(\theta\).

The sine/cosine Lipschitz bound gives, for every time on both axes,

\[
 |\Delta s|\le|\sin(a_{x,j})|\,|\Delta a_{y,j}|_{\rm rad}
 \le\left(\frac{\pi}{180}\right)^2
                   |a_{x,j}|_{\rm deg}(3/1000).
\]

Using \(\pi<22/7\), \(|a_{x,j}|_{\rm deg}\le1/125\), and \(M_j\le1352\),

\[
 \sup_t\|F(\theta;t)-F(\theta';t)\|_\infty
 <1352\left(\frac{11}{630}\right)^2\frac1{125}\frac3{1000}
 =\frac{20449}{2067187500}<\frac1{100000}.
\]

Both systems are compatible with the **same actual ideal observation**
\(y=F(\theta)\) at allowance \(1/100000\). Since their phase coordinates differ
by \(3/1000\), every estimate is at least \(3/2000=0.0015\) from one endpoint
in that native coordinate. The strict \(0.001\) target fails even for an
estimator allowed arbitrary, nonphysical output vectors.

For the \(0.005^\circ\) version the displayed bound is
\(20449/3307500000<6.19\times10^{-6}\). More generally,

\[
 M_j\left(\frac{\pi}{180}\right)^2
          |a_{x,j}|_{\rm deg}\,|\Delta a_{y,j}|_{\rm deg}\le\eta
\]

is a sufficient actual-observation ambiguity condition in this subfamily,
provided the phase change is allowed. With a measured/rounded observation
known to satisfy \(\|y-F(\theta)\|_\infty\le\epsilon\), replace the right
side by \(\eta-\epsilon\); require \(\epsilon\le\eta\) separately.
No unknown simulator discrepancy is silently assigned a value.

Longer scans, denser uniform sampling and irregular sampling do not remove
this particular bounded-error ambiguity: its bound holds for every real time.
At \(\eta=0\), the theorem proves only the already known exact invisibility
when the wedge is zero; nonzero weak wedges need not be exactly ambiguous.

## 5. Exact scalar validation

The following Python uses rational arithmetic only. It neither imports nor
evaluates any optical model. It checks the margins, recurrence constants and
the numerical threshold used above. The hand derivation connecting these
inequalities to the optical map remains the mathematical proof.

```python
from fractions import Fraction as Q

assert Q(2)*Q(11,630) < Q(1,25)
r = Q(5)*Q(11,630)
assert r < Q(1,10)
assert r/(1-r*r/2) < Q(1,10)
assert Q(17,50)+Q(181,2500) == Q(1031,2500) < Q(1,2)
assert Q(1)-Q(1,625) > Q(99,100)**2
assert Q(3,4) > Q(6,7)**2
assert Q(24,25)*Q(6,7)-Q(1,50) > Q(4,5)
assert Q(13,10)**2-Q(1,2)**2 == Q(6,5)**2
assert 1-Q(1,24)*Q(5,12) > Q(49,50)
assert Q(1690,1728) < 1
assert Q(100,99)**3 < Q(21,20)
assert Q(181,100)+Q(1,48) < Q(11,6)

dxh, dsh = Q(61,60), Q(11,6)
u = [Q(307,300)*dxh, Q(307,300)*dsh+Q(49,48)]
v = [Q(187,300)*dxh, Q(187,300)*dsh+Q(13,24)]
q = [Q(5,4)*a+Q(25,32)*b for a,b in zip(u,v)]
assert u[0] < Q(21,20) and u[1] < 3
assert q == [Q(206851,115200), Q(14219,2880)]
assert q[0] < Q(9,5) and q[1] < 5

E, G, P = [8,20,32], [15,15,200], [6,18,30]
for i in range(3):
    assert Q(50,49)*(P[i]+Q(5,4)) <= E[i]
    if i < 2:
        assert E[i]+Q(5,8)*(G[i]+Q(E[i],24)) <= P[i+1]

expected = [Q(1005036210730381,743487897600),
            Q(76310554097,63221760), Q(350221,336)]
M = [1352,1208,1043]
for j in range(3):
    U = V = Q(0)
    for i in range(3):
        e, g, d = Q(E[i]), Q(G[i]), int(i == j)
        W = Q(50,49)*(V+(3+e/24)*U+Q(7,16)*e*d)
        V = Q(197,192)*W+(g+e/24)*(Q(9,5)*U+5*d)+Q(21,32)*e*d
        U = Q(21,20)*U+3*d
    assert V == expected[j] and V < M[j]

gap008 = M[0]*Q(11,630)**2*Q(1,125)*Q(3,1000)
gap005 = M[0]*Q(11,630)**2*Q(1,200)*Q(3,1000)
assert gap008 == Q(20449,2067187500) < Q(1,100000)
assert gap005 == Q(20449,3307500000) < Q(619,100000000)
assert Q(3,2000) > Q(1,1000)
print('Exact rational margin, recurrence, and obstruction controls passed.')
```

## 6. Outside-perspective implications and limits

The frequency-estimation literature supplies useful coordinates around
colliding exponential nodes, including divided differences and confluent
Prony systems. Its stability constants and coefficient assumptions belong
to its exponential model. They do not prove that a physically ordered,
nonlinear optical mixture has the same observability or a complete initializer.
See Batenkov and Yomdin, [On the accuracy of solving confluent Prony systems](https://arxiv.org/abs/1106.1137)
and [Geometry and Singularities of the Prony mapping](https://arxiv.org/abs/1301.1336).

Here, an explicit finite-difference bound answers a question that a generic
rank test or generic global-identifiability assertion does not answer: when
full18 accuracy is impossible at a specified deterministic allowance, even
with unlimited scan duration. The relevant obstruction can survive locally
injective forward maps and perfectly separated speeds.

The weak-phase theorem does not imply a weak-glass bound, identify every
ambiguous family, exclude remote alternatives for strongly informative
observations, or establish an archive-wide count. Outside this small-angle
subfamily, replacing \(\chi\ge6/7\) by an unproved positive constant would be
invalid. A margin-free root inequality
\(|\sqrt r-\sqrt{r'}|\le\sqrt{|r-r'|}\) gives a possible global Holder
recursion, but its usefulness requires separate quantitative work. No global
Lipschitz constant near TIR is claimed here.
