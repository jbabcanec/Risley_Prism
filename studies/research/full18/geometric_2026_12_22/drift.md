# How far must an untimed scanner drift?

This result covers **nonperiodic motion**. It gives an exact tradeoff for arbitrary continuous paths, hence a necessary test for every optical system. Use the same continuous, order-preserving correspondence with pauses as in [the periodic path decision](repeat.md). All distances use one common norm.

For a scan \(C:[0,D]\to\mathbb R^2\) with \(D>0\), and a shift \(D/2\le h\le D\), define

\[
d_h(C)=\max_{0\le t\le D-h}\|C(t+h)-C(t)\|.
\]

**Theorem.** For a polygon \(P\) and \(e,d\ge0\), the following are equivalent.

1. Some continuous \(C\) matches \(P\) within \(e\) and has \(d_h(C)\le d\) for at least one such shift.
2. Some continuous periodic path observed for at least a full period matches \(P\) within \(e+d/2\).

**Necessity.** Compare scanner intervals \([0,D-h]\) and \([h,D]\). They are disjoint except possibly for their common endpoint. Take the corresponding prefix and suffix of \(P\), using the same cut when the two scanner times agree. Synchronize the two correspondences at equal shifted scanner times as in [the pause argument](repeat.md). The compared target positions are separated by at most \(2e+d\). At \(h=D\) use the two target endpoints. The periodic midpoint construction therefore works at \(e+d/2\).

**Sufficiency.** The periodic decision supplies an ordered prefix and suffix with cuts \(a\le b\) and matched positions \(U(s),V(s)\) at distance at most \(2e+d\). If the endpoints are close enough, take constant prefix and suffix at those endpoints. With \(M=(U+V)/2\) and \(\lambda=2e/(2e+d)\), set

\[
 C(s)=(1-\lambda)U(s)+\lambda M(s),\qquad
 C(2+s)=(1-\lambda)V(s)+\lambda M(s),\qquad 0\le s\le 1.
\]

When \(2e+d=0\), take \(\lambda=1\). Each displacement from the target is at most \(e\), and separation is at most \(d\). On \([1,2]\) traverse the middle of the polygon from \(a\) to \(b\) and add the affine interpolation of the two endpoint corrections. Convexity keeps this correction within \(e\), even for a stationary middle. The resulting path has \(D=3,\ h=2\). This proves the equivalence.

Consequently [possible](drift.py) makes the exact decision in \(O(n^2)\) arithmetic operations and \(O(n)\) auxiliary space. A motor mechanism may impose more constraints. If the relaxed periodic optimum is \(E_*\), the infimum of the attainable drift over all paths matching within \(e\) and all long shifts is \(\max(0,2(E_*-e))\).

## Implication for the four polylines

At **10 µm per coordinate**, every successful path must have the following strict lower bounds on its maximum coordinate drift for **each** shift in the stated range. The last column is an upper bound in the relaxed class of arbitrary continuous paths for some shift. Computation uses the periodic endpoints from [repeat.md](repeat.md). The narrow intervals reflect arithmetic resolution on digitized data.

| Scan | Drift must exceed | Relaxed example within |
|---|---:|---:|
| Limaçon | 39.316 µm | 39.318 µm |
| Trifolium | 25.112 µm | 25.114 µm |
| Rose 1 to −10 | 58.136 µm | 58.138 µm |
| Rose 1 to 10 | 45.634 µm | 45.636 µm |

The same calculation bounds sensitivity to interpolation. If an alternative target is within \(\sigma\) of the archived polyline in the continuous ordered metric, a periodic exclusion at \(L\) still rules out a width \(e\) fit whenever \(e+\sigma\le L\). This follows by composing the matchings. For example a 10 µm fit to the positive rose is still excluded for full periods under up to 22.817 µm of such perturbation per coordinate. No assumption is made that the physical trace stays inside that band.
