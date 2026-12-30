# Different motor ratios can draw the same scan

Use the [December Snell model](../direct_inverse_2026_12_22/inverse_theorem.md) and symmetric Euclidean Hausdorff distance between complete, unordered screen traces. A ratio means signed fast turns divided by signed slow turns for two active motors. Reversing the entire scan preserves this ratio.

## Two active wedges, at most four turns

The same hardware admits mean ratios **+4 and −2**. At constant speed their traces differ by less than **0.5% of outer radius**. With smooth speed variation they can agree point for point. A finite Fourier correction also gives a close pair in the [field study](../direct_inverse_2026_12_22/field_replay/Reconstruction.md) motion model.

Use a centered axial beam, three 3 mm slots, 4 mm gaps, a 45 mm screen distance, indices \((1.5,1.5,1)\) and wedge tangents \((0.2,0.006,0)\). The first two slots are active. Write the screen point as a complex number. For angles in radians set \(\delta=\theta_2-\theta_1\), \(c=\cos\delta\) and \(r=0.006\). The [vector ray equations](../practical_2026_11_18/timed_trace.py) give

\[
\begin{aligned}
q&=0.25/(1.5+\sqrt{0.95}), &P&=4q/(1.5-5q),\\
h&=\sqrt{2.25-q^2}, &I&=h-rqc,\\
K&=1.25/(I+\sqrt{I^2-1.25(1+r^2)}), & E&=P+q(3+rPc)/I,\\
B&=(52-rEc)/(h-K), & w&=rK/(q+E/B),\\
Z(\delta)&=E+B(q+rK e^{i\delta}), & F(\theta_1,\theta_2)&=e^{i\theta_1} Z(\delta).
\end{aligned}
\]

Here \(q,P\) are the transverse momentum and position entering slot two in the first wedge's frame. The second exit is at transverse position \(E\). Its remaining nominal axial distance is \(4+3+45=52\) mm since the final slot is air.

The following bounds hold for the whole cycle. Substitute \(-1\le c\le1\), using \(P=1/(1+1.5\sqrt{0.95})\) directly. All decimals in the bounds are rational.

| Quantity | Lower bound | Upper bound |
|---|---:|---:|
| \(q\) | 0.101023 | 0.101024 |
| \(P\) | 0.40617 | 0.40618 |
| \(h\) | 1.49659 | 1.496595 |
| \(I\) | 1.49598 | 1.49721 |
| \(K\) | 0.50140 | 0.50203 |
| \(E\) | 0.608 | 0.609 |
| \(B\) | 52.24 | 52.30 |
| \(w\) | 0.026698 | 0.026740 |

All refractions and travels are strict, including \(3+rPc>0\) and \(4-rEc>0\). The outer radius \(R\) exceeds 5.88 mm by evaluation at \(\delta=0\). Since \(Z=(E+Bq)(1+w e^{i\delta})\), the angle \(\beta(\delta)=\arg Z(\delta)\) is smooth and periodic with \(|\beta|<0.028\). Also \(Z(-\delta)=\overline{Z(\delta)}\).

For derivative bounds, primes here mean differentiation in \(\delta\). Use \(|I'|\le rq\) and \(|K'|=K|I'|/\sqrt{I^2-1.25(1+r^2)}\). Differentiating the displayed expressions and bounding each term gives

\[
 |K'|<0.00032,\quad |E'|<0.00026,\quad |B'|<0.021,\quad
 |Z'|<0.161,\quad |w'|<0.000020.
\]

Thus \(|\beta'|\le (w+|w'|)/(1-w)<0.028\).

**Exact smooth motion.** Start with \((\theta_1,\theta_2)=(t,4t)\) for \(0\le t\le2\pi\). The alternative angles

\[
 (t+2\beta(3t),\ -2t+2\beta(3t))
\]

give the identical point at every time since \(e^{2i\beta} \overline Z=Z\). Their turns are \((1,-2)\). The added derivative has magnitude below \(6(0.028)=0.168\). Both motors maintain direction, stay within 16.8% of their own mean speeds and obey the 3.5 turns/s ceiling over two seconds. This exact identity allows a general smooth common correction.

**Constant motion.** Compare the first scan to the constant pair \((u,-2u)\) at \(u=t+2\beta(3t)\). This change of comparison parameter is increasing and onto. Its sole discrepancy from the exact identity is the argument of \(Z\), which changes by \(-6\beta(3t)\). Both directed errors are at most \(6(0.028)(0.161)<0.005R\) mm when \(R\) is expressed in mm.

**Finite Fourier motion.** For \(s=t/(2\pi)\), \(\delta=6\pi s\), \(p=0.02672\), add the same correction in turns to both components of \((s,-2s)\),

\[
 f(s)=(p\sin\delta-p^2\sin(2\delta)/2)/\pi .
\]

This uses harmonics 3 and 6. The series for \(\operatorname{Im}\log(1+w e^{i\delta})\) bounds \(|\beta-\pi f|\) by \((0.000022+0.027^3/3)/0.973<0.000030\). Hence the relative screen error is below **0.006%**. Keeping only harmonic 3 gives below **0.08%** by replacing the cubic tail with \(0.027^2/2\). In either case \(|df/ds|\le6(p+p^2)<0.165\). The field study's optional clock \(s+f(s)/4\) is increasing and bounds the relative speed deviation by \(0.75(0.165)/(1-0.165/4)<0.13\). This clock preserves the support. These are existence bounds for admissible motions, independent of which candidates a search proposes.

## Fixed strengths, arbitrarily precise observations

With constant speeds and free duration there is no uniform positive resolution guaranteeing ratio recovery, even with all active strengths fixed. Fix any two or three active wedges with strict travel for every phase and nonconstant screen map \(G\). Such settings exist by perturbing a single active axial scanner. In turns, let \(L_j\) bound the norm of the partial derivative in coordinate \(j\), finite by compactness.

For integers \(N\ge2\) and \(a=2,3\), compare primitive complete cycles with the following turn vectors.

| Active motors | Turn vector | Last divided by first |
|---|---|---|
| Two | \((N,aN+1)\) | \(a+1/N\) |
| Three | \((N^2,N^2+N,aN^2+1)\) | \(a+1/N^2\) |

For a target phase \(x\) modulo one, the two-motor times \((x_1+i)/N\), \(0\le i<N\), match the first coordinate exactly and give an equally spaced grid in the second. For three motors use \((x_1+i+Nj)/N^2\), \(0\le i,j<N\). Choose \(i\) to match \(x_2\) on the grid \(x_1+(x_1+i)/N\) modulo one, then \(j\) to match \(x_3\) on the grid \(a x_1+(x_1+i+Nj)/N^2\). Every grid error is at most \(1/(2N)\).

Both curves lie inside the full phase image and each approaches every point of it within \(\sum_{j>1} L_j/(2N)\). This also bounds their mutual Hausdorff distance. Their diameters tend to the same positive value, while the two ratios differ by exactly one. Longer durations respect the speed ceiling. This argument requires unbounded turn counts. The preceding low-turn construction works under the field study's cap of ten.

## What can still be guaranteed

If a true trace and a returned trace each fit the observation within \(\epsilon\), their distance is at most \(2\epsilon\). For exact ratio identification with arbitrary compact Hausdorff disturbances, every pair with different ratios must be more than \(2\epsilon\) apart. This is sufficient by the triangle inequality and necessary because the midpoints of all cross-pairs at distance at most \(2\epsilon\) form a compact observation within \(\epsilon\) of both traces whenever their Hausdorff distance is at most \(2\epsilon\). At strict inequality a sufficiently fine finite sample also works. A specific sensor may impose extra constraints. See the [existing limiting inverse and minimax results](../direct_inverse_2026_12_22/inverse_theorem.md) for the distinction between recovery at one fixed target and a uniform claim.
