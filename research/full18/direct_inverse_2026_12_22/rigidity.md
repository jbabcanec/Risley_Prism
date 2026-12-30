# How much can a nearly longest scan depend on a second phase?

23 December 2026 · [Length theorem](sharp_compression.md) · [Literature and review](compression_review.md) · [Lean proof of the quantitative estimate](Rigidity.lean)

**Main result.** Fix a set of allowed phases and an analytic screen map whose image on that set has empty interior. Suppose that the winding term \(W\) is larger than the intrinsic diameter \(D\). A map requiring the full length \(W\) must depend on a single phase combination. A map requiring almost that length has a quantitative restriction on how much the other phases can change the spot. In the analytic class the square-root rate below is optimal.

This result starts with a known phase set and a known map. It does not extract either from a photograph. All lengths in the domain are Euclidean lengths in turns. All paths stay in the specified phase set. Clearance lower bounds on that whole set therefore persist.

## 1. The exact minimum for a fixed map

Use the [reduced presentation](sharp_compression.md) \(U=\phi+[0,1]w+H\), \(H=V/\Lambda\), \(w\perp V\). Put \(B=[0,1]w+V\) in the Euclidean covering space, with the constant interval suppressed when \(w=0\). The quotient map \(p(x)=\phi+x\bmod\mathbb Z^d\) identifies \(B/\Lambda\) isometrically with \(U\) in its intrinsic metric. Write \(G=F\circ p\). Let \(L=L(F,U)\) be the shortest straight scan in \(U\) with image \(F(U)\). A constant map has \(L=0\), so take \(F|_U\) nonconstant.

By [the analytic lifting argument](sharp_compression.md), \(F|_U=\pi\circ h\) through the real part of the maximal normalization of a curve germ. The set \(T=h(U)\) is a compact interval, an arc, or an entire circle. Let \(g\) denote the real lift of \(h\circ p\), with the circle measured in turns. Its lattice increments are \(\chi\cdot\lambda\) for \(\chi\in\Lambda^*\). A line has \(\chi=0\). Define

\[
 \delta=
 \begin{cases}
  1 & T\text{ is the whole circle},\\
  \max_B g-\min_B g & \text{otherwise}.
 \end{cases}
\]

In the second case \(g\) descends to \(U\) since a proper arc or an interval admits a real coordinate. Then

\[
 \boxed{L=\min_{x,y\in B}\{\,\|y-x\|:\ |g(y)-g(x)|=\delta\,\}.}
\]

The same minimum holds over **all rectifiable paths** in \(U\) with that screen image. Every minimizing path is straight in the cover up to monotone reparametrization, including pauses.

**Why crossings cannot hide a missing arc.** If \(C\subset T\) is compact with \(\pi(C)=\pi(T)\), then \(C=T\). Otherwise choose \(a\) in an open subarc of \(T\setminus C\) away from the preimages of critical values contributed by \(T\). Only finitely many points are excluded by compactness and isolated zeros for the nonconstant holomorphic projection. Take \(a_j\to a\) in that arc with distinct projected values. Choose \(b_j\in C\) with the same projections and pass to a subsequence converging to \(b\in C\). At \(a,b\) the two regular complex curve germs have intersections accumulating at their common center. They agree by the identity theorem in a common graph coordinate. In the maximal normalization the same point and the same irreducible germ define one point, a contradiction. See [Glutsyuk, Proposition 2.2, proof on pp. 8–9](https://publications.hse.ru/pubs/share/folder/52fv39a5wl/95756353.pdf#page=9). This step would fail for an arbitrarily chosen multiple parametrization of a circle.

**Proof of the formula.** A covering path on a compact time interval lifts to \(B\) without changing its length. By the preceding argument its normalized image must be \(T\). The real lift along it therefore visits two values exactly \(\delta\) apart. The chord between the two corresponding phases stays in the convex strip. Its image covers \(T\) by the intermediate value theorem, and its length is at most that of the path. The same reasoning works for any two points satisfying the formula. The [straight minimum exists](sharp_compression.md), so the endpoint minimum exists too. Equality in the path comparison forces both unused tails to have zero length and the intervening Euclidean path to run monotonically along its chord.

When \(\chi=0\), one has \(L=D\) exactly when every minimum–maximum pair for \(g\) on **the quotient** is diametral and, in the circle case, the oscillation is at most one. Indeed a larger oscillation allows a shortest minimum–maximum chord to be stopped strictly before the end. Otherwise the formula gives precisely the least quotient distance between those two level sets.

## 2. A uniform estimate for nonzero winding

For \(\chi\ne0\) write
\[
 z=\frac{\chi}{\|\chi\|^2},\qquad P=\|z\|=\frac1{\|\chi\|},\qquad
 0<r=\frac{L}{P}\le 1.
\]
Nonzero winding gives the full normalized circle. The upper bound follows by starting where \(g(x)-\chi\cdot x\) is minimal on a torus fiber and advancing by \(z\). The lower bound follows from the nonzero diameter of the image and bounded derivatives on \(U\).

**Theorem.** For \(x,y\in B\) with \(\langle y-x,z\rangle=0\), there is a real \(t\) such that
\[
     g(y)=g(x+t z),\qquad |t|P\le D\,\frac{\sqrt{1-r^2}}r .
\]
Consequently for an \(A\)-Lipschitz screen map in the intrinsic metric,
\[
 \boxed{\displaystyle \|G(y)-G(x)\|\le A D\,\frac{\sqrt{1-r^2}}{r}.}
\]
The estimate uses no derivative of a chosen normalized angle. It holds also on replacing \(r\) by any positive lower bound for \(L/P\).

**Proof.** First take \(0<r<1\). A segment of length at most \(rP\) increases \(g\) by at most one. An increase greater than one would give a full turn on a strictly shorter initial segment. By subdividing a chord into \(N\) equal steps, length at most \(NrP\) permits an increase of at most \(N\) for any positive integer \(N\).

Set
\[
       s=\frac{D}{P r\sqrt{1-r^2}},\qquad b=(1-r^2)s.
\]
Choose \(p'=y+\lambda\), \(\lambda\in\Lambda\), within distance \(D\) of \(x+sz\). This is exactly the quotient diameter property. Put \(d=p'-x\) and \(N=\chi\cdot\lambda\). Then \(g(p')=g(y)+N\), \(\langle d,z\rangle=NP^2\) and
\[
       \|d-sz\|^2\le D^2=r^2(1-r^2)s^2P^2.
\]
Projection along \(z\) gives \(|N-s|P\le D<sP\), so \(N\) is a positive integer. Expanding the squared norms gives
\[
 \|d-bz\|^2-N^2r^2P^2
   =\|d-sz\|^2-D^2-r^2(N-s)^2P^2\le0 .
\]
The chord from \(x+bz\) to \(p'\) thus takes at most \(N\) steps. Subtracting \(N\) from the lift comparison gives \(g(y)\le g(x+bz)\). Apply that same inequality to the ordered pair \(y-bz,x-bz\) to get \(g(x-bz)\le g(y)\). Continuity on the intervening segment gives \(t\), and \(bP=D\sqrt{1-r^2}/r\). If \(r=1\), apply the estimate at all smaller positive ratios and pass to the limit. The spot estimate follows because equal lift values have equal screen values.

## 3. Equality, near equality and a length exclusion

**The exact equality case for a fixed map.** If \(\chi\ne0\), then \(L=P\) if and only if
\[
   g(x)=f(\chi\cdot x),\qquad f(u+1)=f(u)+1,
   \qquad f\text{ strictly increasing}.
\]
Indeed at \(r=1\) the estimate makes \(g\) constant on every transverse slice. Put \(f(u)=g(uz)\). Minimality gives \(g(x+z)-g(x)\le1\). At each fixed transverse interval coordinate the continuous difference has average exactly one on \(H\), since \(g(x)-\chi\cdot x\) is periodic. Thus the difference is one everywhere. If \(a<b<a+1\) with \(f(b)\le f(a)\), the segment from \(bz\) to \((a+1)z\) covers the circle in less than \(P\). This proves strict increase, and the converse follows from the endpoint formula. The proof does not require \(\chi\) to be primitive.

In particular, when \(W>D\), a screen map attains \(L=W\) precisely when for some shortest nonzero dual vector \(\chi\)
\[
     G(x)=Q(\chi\cdot x\bmod 1)
\]
and **no proper closed arc** of the circle has the full \(Q\)-image. Necessity follows from the bounds for zero and nonzero winding, the equality case, and the fact that an arc of fractional length \(a<1\) can be traversed along \(z\) in length \(aW\). Conversely, any shorter segment spans less than one turn of that character. This condition permits isolated self-crossings. The [ambient extension criterion](sharp_compression.md) separately decides whether *some* analytic map on the ambient torus can attain \(W\).

**A quantitative test without computing the lift.** Let \(W>D\), and let \(W_2\) be the reciprocal of the next strictly larger dual length after the shortest one. For each shortest \(\xi\) let
\[
  \Delta_\xi=\max\{\|G(x)-G(y)\|:x,y\in B,\ \xi\cdot(y-x)\in\mathbb Z\},
  \qquad \Delta=\min_{\xi\text{ shortest}}\Delta_\xi.
\]
Each maximum exists on the compact quotient. A single same-character pair gives a lower bound for that character. The minimum ranges over a finite set, and opposite characters give the same answer.

If the actual winding is shortest, two points with the same character value have a shortest lifted displacement \(v\) of norm at most \(D<W\). As \(\chi\cdot v\) is an integer of absolute value below one, it is zero. Apply §2 to these representatives. Combining with the other winding possibilities gives, for \(A>0\),
\[
  \boxed{\displaystyle L\le
   \max\left\{D,\ W_2,\ \frac{W}{\sqrt{1+(\Delta/(AD))^2}}\right\}.}
\]
Thus strictly positive observed separation for each shortest character forces a strict improvement on \(W\). Certified lower bounds for the separations and a certified upper bound for \(A\) suffice. This test requires phase information, so an unordered screen image alone cannot supply its pairs.

For a shortest actual winding \(\chi\), choose \(\lambda_1\in\Lambda\) with \(\chi\cdot\lambda_1=1\), possible since a shortest dual vector is primitive. The analytic periodic curve \(Q(u)=G(u\lambda_1)\) approximates \(G(x)\) at \(u=\chi\cdot x\) uniformly within \(AD\sqrt{1-r^2}/r\). In particular the result concerns the value at each phase, a stronger constraint than equality of the two image sets.

## 4. The square-root rate cannot be improved

On the full two-torus take
\[
   F_\epsilon(x,y)=\exp\!\big(i(2\pi x+\epsilon\sin(2\pi y))\big),
       \qquad 0<\epsilon<1 .
\]
Here \(W=P=1>D=1/\sqrt2\). The angle in turns has Lipschitz constant \(\sqrt{1+\epsilon^2}\), so a full turn requires \(r=L\ge(1+\epsilon^2)^{-1/2}\). The chord from \((0,-a/2)\) to \((1-(\epsilon/\pi)\sin(\pi a),a/2)\) gains exactly one turn. Its length has right derivative \(-\epsilon\) at \(a=0\), hence \(r<1\). At fixed \(x\) the spots at \(y=\pm1/4\) differ by \(2\sin\epsilon\). Every function of \(x\) alone consequently has uniform error at least \(\sin\epsilon\). Functions of the other shortest character \(y\) have error at least one, since every horizontal circle covers the screen circle.

The screen Lipschitz constants are uniformly bounded, \(1-r\le\epsilon^2/2\), and \(\sin\epsilon\) is of order \(\epsilon\). No uniform estimate proportional to \((1-r)^\alpha\) with \(\alpha>1/2\) is possible. This proves optimality of the exponent in the analytic class. The [refined estimate](SharpRate.md) gives the sharp leading coefficient \(\sqrt3/2\) for transverse variation as \(L/W\to1^-\) with \(D<W\) and nonzero winding, and one in the unrestricted ratio \(L/P\). The [physical proof](SnellSharp.md) now distinguishes sensitivity in the allowed set, sensitivity on the entire torus and removal of optically inactive coordinates.

## 5. What Lean verifies

[**Rigidity.lean**](Rigidity.lean) is a stand-alone Lean 4.33.0 proof. The main theorem `PhaseScan.transverse_rigidity` proves the screen inequality of §2 for \(0<r\le1\), including zero transverse variation at equality. It works for any real inner product space and any pseudometric output. It takes the following inputs. The companion [HalfStep.lean](HalfStep.lean) proves the stronger estimate for each positive half-integer. The [combined replay](verify_compression.py) also checks [the optimal leading coefficients](SharpConstants.lean) and [the ambient examples](AmbientSharp.lean).

| Lean hypothesis | Geometric justification |
|---|---|
| `hB`, `line` | The strip is convex and contains the complete line through each point in direction \(z\in V\). |
| `diam` | A lattice translate of the second point lies within \(D\) of the first by the quotient diameter formula. |
| `period` | Each lattice shift increases the lift by an integer \(n\) and has scalar product \(n\|z\|^2\) with \(z\). |
| `turn` | Every chord gaining at least one turn covers the normalized circle, so its length is at least \(r\|z\|\). |
| `cont`, `factor`, `lip` | The lift is continuous, equal lifts give equal outputs and the output has the stated Lipschitz bound. |

The file derives the needed representative, the integer step comparison, the squared norm estimate, the match on a line at ratios strictly below one, and the output estimate through the endpoint by a left limit. The [analytic sharpness examples](SharpRate.md) and [segmentwise factorization](LineAnalytic.md) have separate Lean proofs. The normalized winding classification, identification with the torus and optical reduction are written arguments.

**Replay.** Run in the Wedge root with the [pinned Mathlib build](../../../formal/lake-manifest.json). If needed, use the [existing cache extraction instructions](../passive_uniqueness_2026_12_13/lean/README.md#reproduction) through the extraction step only, retaining its value of `$build`. All build products stay outside the repository.

~~~powershell
if (-not $build) { $build = Join-Path $HOME 'lean/risley' }
$paths = @("$build/.lake/build/lib/lean")
$paths += Get-ChildItem "$build/.lake/packages" -Directory |
    ForEach-Object { Join-Path $_.FullName '.lake/build/lib/lean' }
$env:LEAN_PATH = $paths -join [IO.Path]::PathSeparator
$proof = 'research/full18/direct_inverse_2026_12_22/Rigidity.lean'
Get-FileHash -Algorithm SHA256 -LiteralPath $proof
lean +leanprover/lean4:v4.33.0 $proof
if ($LASTEXITCODE -ne 0) { throw 'Proof check failed' }
~~~

The December 23 run used Lean commit `d8b18978322de05a8f3dba51ef03cf5461676c17` with the local Mathlib cache. The proof source had SHA-256 `1f484fe980d47f707a6600439cdebbed4d28143c8e2b380ffdde3e070237a1e1`. All seven axiom reports contained only `propext`, `Classical.choice` and `Quot.sound`. These reports cover the intermediate lemmas and the final estimate in this one file.
