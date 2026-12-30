# When the exposure times are completely free

The readings are a finite ordered list of planar spots. A single scanner must pass them in order, with any amount of waiting and no constraint on the gaps. Its motors run at **constant** speeds. This differs from losing the numerical value of an otherwise even clock. An even clock still links every pair of successive angles.

Use the [coupled vector Snell model](../REPORT.md) and either its October prior or the [December prior](../proof_search_2026_12_03/TARGET.md). Require transmission, forward propagation and strict traversal at the exposures. There is no requirement to remain physically admissible between exposures. The first exposure can occur after the start of rotation. Section 4 treats the modification when it must occur at time zero.

## 1. A test without time variables

Let \(h\) denote the twelve static settings, namely the three wedge angles, three glass indices, two beam angles, two source offsets, gap and screen distance. For a triple of instantaneous phases \(\gamma\) in turns, write \(f_h(\gamma)\) for the spot and \(U_h\) for the physical phase domain in the three-torus. The domain is open and \(f_h\) is continuous there because the physical tests are strict. For readings \(y_1,\ldots,y_m\) put

\[
 B_i(h,\epsilon)=
 \{\gamma\in U_h:\ \|f_h(\gamma)-y_i\|_\infty<\epsilon\}.
\]

**Theorem.** For \(\epsilon>0\), the following are equivalent.

1. One physical scanner with constant speeds \(N\), allowed starting phases \(\phi\), and times \(0\le t_1<\dots<t_m\) satisfies every strict error band.
2. One choice of \(h\) makes every \(B_i(h,\epsilon)\) nonempty.
3. Such a scanner exists with starting phases zero, three distinct positive rational speeds, and integer exposure times in seconds.

Moreover, for *each* choice of static settings meeting condition 2 one can prescribe any of the allowed starting phases. The candidate speed triples are dense in the motor box. Any prescribed finite lower bound on the time gaps is possible.

**Proof.** A timed solution gives the phases \(\phi+Nt_i\bmod 1\), proving 1 implies 2. For the reverse, fix the common \(h\). Inside each nonempty open \(B_i\) take a product of three open arcs. For each rotor \(j\) choose a distinct prime \(p_j\) so large that \(1/p_j\) is less than every corresponding arc length in turns. The grid
\[
        \phi_j+\{0,1,\ldots,p_j-1\}/p_j\pmod 1
\]
then meets each required arc. Select a residue \(r_{ij}\) giving a hit in row \(i\). Set \(N_j=1/p_j\) turns per second. By the Chinese remainder theorem the three congruences
\[
                t_i\equiv r_{ij}\pmod {p_j},\qquad j=1,2,3
\]
have one solution modulo \(P=p_1p_2p_3\). Add multiples of \(P\) to put the times in any desired order with the required minimum gaps. With zero minimum gaps one can take \(0\le t_1<P\) and \(0<t_{i+1}-t_i\le P\). Choosing \(\phi=0\) gives 3. In particular the required times can be very large.

To put the speeds in any specified open subbox of the allowed speed box, choose \(N_j=a_j/p_j\) in the required interval with integer \(a_j\) coprime to \(p_j\). For large primes there are consecutive candidate numerators, at least one of which is coprime. Solve \(a_j t_i\equiv r_{ij}\pmod {p_j}\) instead. This proves density. The implication 3 to 1 is immediate.

Consequently the ordering of the readings imposes no extra restriction in this strict, unbounded-waiting problem. All readings must still use the same twelve static settings. The construction leaves the initial phase prior intact even in the October model. A phase at a later exposure need not lie in that initial sector.

The test in 2 is semialgebraic. Use two unit-circle coordinates per rotor per row for instantaneous directions and the [exact single-sample optical equations](../theory/global_inverse_completeness.md). Eliminate the phase and internal ray variables in each row separately. Intersect the resulting predicates in the same twelve static coordinates. For rational or algebraic inputs this gives a terminating decision in principle. After obtaining algebraic static settings, one may search successively finer prime grids with exact algebraic comparisons of the roots of unity. The proof guarantees a hit when the strict test succeeds. No upper bound on useful runtime is claimed.

## 2. Inclusive bands and the best possible error

Let \(R\) be the set of actual ordered spot lists using arbitrary increasing times, and \(S\) the set obtained using one common \(h\) and independent physical phases in each row. The theorem gives

\[
 R\subseteq S\subseteq \overline R,\qquad
 \inf_{x\in R}\|x-y\|_\infty
   =\operatorname{dist}_\infty(y,\overline S)=e_*(y).
\]

Indeed any list in \(S\) can itself be taken as the target in every strictly positive band. Thus the optimal **infimum** follows from a semialgebraic computation without times, even if no timed scanner attains it. The distance is finite since flat wedges at axial launch give a physical scanner. For finitely encoded algebraic targets, elimination with the tolerance left free gives an algebraic infimum.

| Test for a required inclusive tolerance \(\epsilon\) | Valid conclusion |
|---|---|
| \(e_*<\epsilon\) | YES. The construction gives a fit with room to spare. |
| \(e_*>\epsilon\) | NO. Even independent physical phases cannot fit. |
| \(e_*=\epsilon\), and the independent-phase test with \(\le\epsilon\) fails | NO. Attainment fails even in \(S\). |
| \(e_*=\epsilon\), and for some common \(h\) each inclusive phase set contains an open patch | YES. The same grid construction hits the patches. |
| Other boundary contacts | This reduction alone is inconclusive. A dense orbit need never hit a prescribed point exactly. |

For **any fixed positive tolerance**, the remaining uncertainty is confined to a lower-dimensional set of targets. In fact \(\{y:e_*(y)=\epsilon\}\) is semialgebraic with empty interior. At any point of this level take a closest point \(x\in\overline S\), which exists in finite dimensions. Moving any small fraction of the way from \(y\) toward \(x\) strictly reduces the distance below \(\epsilon\). Hence the level has dimension at most \(2m-1\) in the ambient \(2m\) observed coordinates. This is a geometric statement and gives no numerical margin for a particular target.

For known rational times, [the original timed decision theorem](../total_decision_2026_11_18/README.md) already includes exact contact. Its time constraints are different.

## 3. Why exact fits cannot be inferred from arbitrarily good fits

There is an open disk \(V\) in the screen plane, reachable with fixed static settings in the common interior of the two priors, with the following property. For \(m\ge17\) every ordered list in \(V^m\) can be fitted to **every positive tolerance**, yet almost every list in \(V^m\) has **no exact fit** even when all eighteen settings and all exposure times are free.

To obtain \(V\), take centered axial launch and three small nonzero wedge sines of equal magnitude \(s\), with ordinary interior glass indices and positive interior distances. For independent angular variations measured in radians, the [first-order optical expansion](../passive_uniqueness_2026_12_13/rank_bridge.md) gives phase derivative columns
\[
 sK_j e_{\gamma_j}^{\perp}+O(s^2),\qquad
 K_j=(n_j-1)\left(d+(3-j)g+\sum_{l>j}3/n_l\right)>0 ,
\]
where \(e_{\gamma_j}\) is the unit vector of the corresponding face. Choosing the first two orientations perpendicular makes the determinant of those columns nonzero for sufficiently small \(s>0\). Traversal is strict by continuity from flat wedges. Varying only these two orientations gives an open disk by the inverse function theorem. Thus \(V^m\subset S\).

For the upper bound on the exact timed image, normalize the first and last times to 0 and 1. Absorb the original first time and duration into the starting phases and speeds, enlarging those ranges to the full torus and \(\mathbb R^3\) if needed. The resulting map has at most
\[
                  12+3+3+(m-2)=m+16
\]
real arguments. It is smooth on the strict physical domain in local charts. Countably many bounded charts suffice even for unbounded normalized speeds. When \(m>16\), their images have zero \(2m\)-dimensional Lebesgue measure by the lower-dimensional smooth image theorem. This persists for any of the finitely many permutations if even the order is unknown. Section 1 supplies arbitrarily close fits throughout \(V^m\). The null-set argument concerns real targets and makes no assertion about which rational lists lie in the exceptional image.

## 4. Changes to the timing contract

* If the first reading is fixed at time zero, require its actual initial phases to obey their prior and its own error band. Apply the grid argument to the remaining readings with that same initial phase vector. With this change the strict test and equality of infima still hold.
* If intervals are equal but their common length is unknown, a single rotation step per motor must be repeated. Independent phases then give only a necessary condition. If time differences are known up to a common scale, only products of motor speeds with that scale enter the angular advances.
* A finite time horizon, prescribed upper bounds on gaps, compulsory observation of intermediate spots, or safety of the entire optical trajectory between exposures requires additional analysis. The proof above permits waiting through unobserved orientations.
