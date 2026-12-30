# How many turns are unavoidable near exact contact?

**Two constant-speed prisms can require exponentially many turns in the bit length of a rational tolerance.** This holds with a fixed, finite integer drawing, unknown hardware, free translation, arbitrary signed speeds and any one continuous observation window. Both a lower bound and a matching order of growth are available. The result concerns physical duration under a speed cap and algorithms that enumerate turns. A compact schedule or a symbolic count decision may still take polynomial space and time.

Use the [December optical prior](../../proof_search_2026_12_03/TARGET.md), the [15,458 integer points](../../count_frontier_2026_12_23/boundary/IntegerContact.csv), symmetric Euclidean Hausdorff error in mm, and the [sharp diameter theorem](../../count_frontier_2026_12_23/boundary/README.md). Denote the sharp diameter for up to two active prisms by \(W\) and set
\[
 e_* = 69\sqrt2-W/2.
\]
At exactly \(e_*\) the earlier result gives minimum three. At any \(e=e_*+\delta\) with \(0<\delta\le10^{-6}\) the minimum is two. The new bounds are

* Every feasible scanner with at most two active prisms must turn **each** active motor by more than \(3/(4\sqrt\delta)\) turns in absolute value.
* There is a feasible scanner turning its motors by \(N\) and \(N+1/2\) turns, where \(N=\lceil7/(2\sqrt\delta)\rceil\).

All constants use numerical distances in mm. In particular the order \(\delta^{-1/2}\) is sharp even if optics, launch, registration and the two speeds can all be reoptimized at every tolerance. This is a mathematical proof with [rational interval checks](turns.py). It does not assert the same bound for variable-speed motion or with a third active prism.

A [separate algebraic result](Degree.md) proves that \(W\) has degree at least four. The exact diameter equality cannot occur for any rational planar pair at rational tolerance. The rational examples below approach the threshold from above.

## Rational input family

For any integer \(m\ge11\), enclose \(e_*\) in a dyadic interval \([l,h]\) of width at most \(1/(4\cdot4^m)\), and take
\[
 e_m=(1+\lceil 4^m h\rceil)/4^m.
\]
Then \(1\le4^m(e_m-e_*)\le9/4\). Its numerator and denominator take \(O(m)\) bits. Each motor must turn more than \(2^{m-1}\) times and \(N=7\cdot2^{m-1}\) suffices. The drawing stays fixed.

| \(m\) | Rational allowance in mm | Necessary turns on each motor | Sufficient turns on faster motor |
|---:|---:|---:|---:|
| 11 | 12475297/4194304 | >1,024 | 7,168.5 |
| 20 | 408790471425/137438953472 | >524,288 | 3,670,016.5 |
| 40 | 898939753311224718846217/302231454903657293676544 | >549,755,813,888 | 3,848,290,697,216.5 |

The replay bisects \(\tan 2^\circ\) by testing the integer real part of \((2^b+i j)^{45}\). The angle \(45\arctan(j/2^b)\) increases through \(\pi/2\) exactly once in the chosen bracket near .034 to .035 and stays below \(\pi\). Evaluate the remaining radicals by the original diameter arithmetic at increasing dyadic precision. The denominators and radicands at the aligned supports are strictly positive, so interval widths tend to zero. This construction avoids comparing a rounded decimal to the exact threshold.

## Lower bound

Use the notation and signed projection formula of [the diameter proof, Section 1](../../count_frontier_2026_12_23/boundary/README.md). Choose one visit to each target disk at the extreme points \(\pm(69,69)\). Write \(\nu=\pm n\) for the signed target unit direction and \(c_i=\nu\cdot e_i\) for the direction cosine of each active face at each of these visits. Let \(D\) be the width projected along the target diagonal, using these two actual spots. The two disk hits give \(D\ge W-2\delta>189.21\). The sum below ranges over both faces at both visits.

### Stability of alignment

We first show
\[
  D+35\sum(1-c_i)\le W. \tag{1}
\]
The estimates for the selected pair in [closure, Sections 5.1 and 5.2](../../window_inverse_2026_12_22/closure.md) use only width above 187.15 after that threshold has been established. In particular two kicks are needed, both pairs of face directions have positive dot product \(y\), and the projected kick and cosine bounds from the diameter proof hold. With the directions fixed, increasing gap and screen to 15 and 200 preserves clearance and increases width. Next increase both tangents to \(\tan18^\circ\), then both active indices to 1.55, then in placement 12 reduce the passive index to one. Each of these operations increases width or leaves it unchanged when already at the endpoint. Indeed the signed derivative bounds from the diameter proof hold throughout the high-width region. The trajectory in parameter space cannot first cross below 187.15 because the derivative is positive in the direction of change there. The entire angular band has strict clearance at the stated distances. This argument applies to the two selected visits independently of the rest of the motion.

The diameter proof bounds the adjusted width by 189.21 outside layout 12 with \(x=n\cdot q_0\ge.038\), choosing the sign of the diagonal to make \(x\ge0\). We are therefore in that layout and range. The signed gap and screen derivatives in layout 12 exceed .2 and .284 respectively. Signed derivatives for the two tangents and then the two active indices exceed 8 and 6, and the signed passive index derivative is below \(-.1\) after those changes. The total possible improvement is at most \(2\delta\). Thus the **original** gap lies in \([14.999,15]\), screen in \([199.999,200]\), both tangents in \([.3248,.325]\), both indices in \([1.549,1.55]\), and passive index in \([1,1.001]\).

At the adjusted parameters the angular gain over aligned width \(W_0(x,Q,P)\) is at most
\[
 \sum\left[-D_i(1-c_i)+(B_i|\eta|+C_i|Z_0|)\sqrt{2(1-c_i)}\right].
\]
Use the diameter proof's rows \((D_i,B_i,C_i)=(37.7,62.31,.101),(35.6,54.29,.165)\). As there, \(A=5\sqrt2\), \(B\) is the maximum launch momentum norm, \(P=n\cdot p\), \(Q=|q_0|^2\), and \(\eta,Z_0\) are the perpendicular components of \(q_0,p\). The earlier derivative bounds give
\[
 W_0(x,Q,P)\le W-43(B-x)-.031(P+A).
\]
First reserve a penalty \(1-c_i\) in each summand. Completing the remaining squares gives total gain at most
\[
 2K_b(B^2-x^2)+2K_c(A^2-P^2),\qquad
 K_b=\sum_{i=1}^2 B_i^2/(D_i-1),\quad
 K_c=\sum_{i=1}^2 C_i^2/(D_i-1).
\]
Since \(4K_b B<43\) and \(4K_c A<.031\), this gain is absorbed by the aligned deficit. Consequently each chord \(h_i=|e_i-\nu|=\sqrt{2(1-c_i)}\) is at most \(2\sqrt{\delta}\le.002\).

The target diagonal gives stronger control. The square source bound gives \(|Z_0|\le A-|P|\le A+P\). If the launch slope vector has diagonal and perpendicular components \(d,f\), then \(d+|f|\le t=\sqrt2\tan 2^\circ\) and \(d\ge0\). For \(g(d)=d/\sqrt{1+d^2}\), we have \(x\le g(d)\), \(B=g(t)\), \(g'>1/1.02\) on this interval. Thus \(|\eta|\le |f|\le1.02(B-x)\). In the original angular gain estimate the four positive terms now sum to at most
\[
 2(.002)\big[(62.31+54.29)1.02(B-x)+(.101+.165)(A+P)\big],
\]
again absorbed by the aligned deficit. Both \(D_i>35\), proving (1) for the adjusted width and hence for \(D\).

### A substantial change of relative phase is necessary

By (1), \(\sum h_i^2\le4\delta/35\). In particular each chord is below .00034 and the two contacts have \(y>.98\). For any original phase write its registered spot as
\[
 X=b+Tq_0+L e_1+U e_2
\]
with constant \(b\). The replay evaluates the same scalar propagation as the diameter proof, using the **original** gap \(G\) and screen \(D_s\). Its two nominal air numerators use \(3+G\) and \(3+G+D_s\) in place of 18 and 218. The final passive glass remains separate. The following outward bounds hold for all relevant launch and phase directions in the parameter ranges above.

| Condition | \(T\) | Additional bounds |
|---|---|---|
| \(y\ge.98\) | (230,279) | \(43<L,U<51,\quad 86<L+U<102\) |
| \(y\ge.5\) | (230,279) | \(L,U>0,\quad L+U>83.5\) |
| \(y=-1\) | (230,279) | \(|L-U|<11\) |

The midpoint of the two selected spots is within .003 mm of zero. Indeed, write their errors from the targets as \(v_\pm\), with \(|v_\pm|\le e\). The sum of the two nonnegative deficits \(e+\nu\cdot v_\pm\) is at most \(2\delta\). Then \(|v_\pm+e\nu|^2\le 2e(e+\nu\cdot v_\pm)\). Averaging and using opposite normals bounds the squared midpoint norm by \(2e\delta\). At the contacts, replacing \(e_i\) by \(\nu\) changes each kick sum by less than \(102(.00034)\), and the aligned sums cancel in the midpoint to within 8. Hence at every phase in the table,
\[
 |b+Tq_0|<.003+49(.05)+8+102(.00034)<11.
\]
Opposition would give radius below 22, whereas the minimum target radius is \(\sqrt{3305}>57\). It is forbidden throughout by the forward error test. If \(y\ge.5\), the norm of the two kicks is at least \(\sqrt{.75}(L+U)\), by projection onto the bisector. Its spot then has radius above \(83.5\sqrt{.75}-11>61\). Since the minimum target radius is below 58 and \(e<3\), the reverse error test forces some phase with \(y<.5\).

### Time separation

Normalize the observation interval to \([0,1]\). The relative phase in turns has one continuous affine lift in \((-1/2,1/2)\) since opposition is forbidden. Its absolute value exceeds \(1/6\) somewhere. At the contacts, each motor's turns error from its signed normal is \(\arcsin(h_i/2)/\pi\le .16h_i\). Their four errors together are at most
\[
 R=.64\sqrt{\delta/35}<.001
\]
by Cauchy-Schwarz. Thus the relative phase changes by at most \(R\) between contacts and has magnitude at most \(R\) at either one. Its absolute slope is at least \(1/6-R\), so the two visit times differ by at most \(R/(1/6-R)\). Each motor travels at least \(1/2-R\) turns between the opposite normals after allowing the angular errors. Its total absolute advance therefore exceeds
\[
 .499(1/6-.001)/R>3/(4\sqrt\delta).
\]
The argument covers both velocity signs and unequal or zero motor speeds.

## Matching construction

Use the diameter-maximizing optics and midpoint registration from [the integer construction](../../count_frontier_2026_12_23/boundary/README.md). For any integer \(N\ge3500\) use turns measured from the positive diagonal
\[
 \theta_1(s)=N(s-1/2)+1/4,\qquad
 \theta_2(s)=\theta_1(s)+(s-1/2)/2,\qquad 0\le s\le1.
\]
All phases lie in the strictly valid band \(y\ge0\). One can take duration \(N+1\) seconds to meet the speed limits. The original band-to-cloud estimate gives forward error below 2.97. For each rounded band point first match the relative phase, then move time by at most \(1/N\) to match phase one exactly within the window. The second phase then shifts from the desired one by at most \(\pi/N\) radians modulo a turn. The reverse error for those points is below \(.708+86\pi/N<2.97\).

For either extreme disk, consider the two times \(s=1/2\pm1/(4N)\) and \(s=1/2\pm1/(4N+2)\) with the same choice of sign. One motor points at the signed normal at the first time, the other at the second. Their signed deviations lie on opposite sides. Since \(L,U>0\) and the remaining terms are parallel to the diagonal, continuity supplies a time between them at which the spot has zero transverse displacement. At that time let \(\alpha_1,\alpha_2\) be the absolute deviations in radians. Then
\[
 \alpha_1+\alpha_2\le\pi/(4N)<.001,\qquad
 L\sin\alpha_1=U\sin\alpha_2.
\]
The bounds \(43<L,U<51\) and \(\sin\alpha\ge.99\alpha\) give a ratio between \(4/5\) and \(5/4\), so \(\alpha_1^2+\alpha_2^2\le(41/81)(\alpha_1+\alpha_2)^2\).

The support derivatives on the diameter proof's scalar box bound the signed projection loss by
\[
 55\big[(1-\cos\alpha_1)+(1-\cos\alpha_2)\big]+11(1-y).
\]
Indeed the incident and source dot products change by at most .05 and 7.08 times their corresponding cosine losses, and the \(y\) derivative is below 11. Here \(y=\cos(\alpha_1+\alpha_2)\). Thus the loss is at most
\[
 \tfrac12(55\cdot41/81+11)\big(\pi/(4N)\big)^2
 <49/(4N^2).
\]
At the zero-transverse crossing this is an upper bound on the excess disk error, since each aligned support is maximal. The selected \(N\) makes it at most \(\delta\). This finishes the upper bound.

## Replay

From the repository root run

    python -B -m research.full18.next_2026_12_23.exact.turns --cloud
    python -B -m unittest research.full18.next_2026_12_23.exact.test_turns

The first command regenerates the original integer fixture in memory and compares every byte after newline normalization. It also verifies the interval bounds, checks the exact rational inequalities and prints sample rational tolerances. It does not sample exponentially long schedules. The proof relies on the existing coupled Snell and width lemmas. The numerical replay is not a Lean formalization.
