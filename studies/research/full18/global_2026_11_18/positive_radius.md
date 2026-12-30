# A small workpiece radius keeps all three Snell branches away from critical refraction

This result applies at each measured time of the coupled vector-Snell model in [the report](../REPORT.md). It uses the entire native prior, including both wedge signs, oblique beams, arbitrary speeds, arbitrary phases in the prior, and the physical surface-order constraints. The direction variables below are unit direction cosines in the laboratory frame.

For an observed pair \(y\) with component error at most \(\epsilon\), set

\[
 S^2=(|y_x|+\epsilon)^2+(|y_y|+\epsilon)^2 .
\]

**Theorem.** If \(S\le9\), every compatible system, including every compatible weak limit, satisfies the following strict bounds at this sample.

| Prism | Outgoing axial cosine \(Z\) | Outgoing normal momentum \(R=Z-u\cdot B\) |
| --- | --- | --- |
| 1 and 2 | \(>39/100\) | \(>9/100\) |
| 3 | \(>1/4\) | \(>7/32\) |

If \(S\le32\), the prism 2 row still holds. These lengths are measured from the model's known screen coordinate origin. The test can be applied to any subset of the original samples. It requires neither a recovered optical box nor a bound on unobserved positions. In particular, the light ray cannot approach a critical square-root branch at any sample passing the all-stage test. Traversal lengths can still approach zero.

## What forces a large screen displacement

Write \(X\) for the incoming external transverse unit direction, \(B,Z\) for the outgoing external components, \(u\) for the tilted-face slope and \(n\) for the glass index. The exact transmitted refraction identities give

\[
 H=\sqrt{n^2-|X|^2},\quad \nu=n^2-1,\quad
 P=H-u\cdot X,\quad D=1+|u|^2,\quad R=\sqrt{P^2-D\nu},
 \qquad B=X+cu,\quad Z=H-c,\quad c=\frac{\nu}{P+R}.
\]

On the closed transmitted branch \(P>0,\ R\ge0\). Thus \(0<c\le\sqrt{\nu/D}\), \(H>83/100\), \(|u|<U=13/40\), and every transverse kick has length

\[
 |B-X|\le\sqrt{\nu}\sin(18^\circ)<K=93/200 .
\]

Fix an outgoing ray with transverse norm at least \(a=23/25\) and let \(e\) be its horizontal unit direction. The next prism can reduce its \(e\)-component by at most \(8/25\). To see this let \(h=-e\cdot u\). For \(h\le0\) the component increases. For \(0<h\le21/100\), \(ch\le(3/2)h\le8/25\). Otherwise, since this incoming transverse direction is parallel to \(e\),

\[
 P/\sqrt{\nu}\ge 1+(21/100)a/(3/2)=t .
\]

Here \(t^2-(1+U^2)>(2/5)^2\). Rationalizing \(c\) gives \(ch\le(3/2)U/(t+2/5)<8/25\).

At the subsequent prism the incoming \(e\)-component is at least \(3/5\) and its perpendicular component has norm at most \(K\). This prism can reduce the \(e\)-component by at most \(21/50\). For \(h\le7/25\) this follows again from \(c<3/2\) and \(c>0\). For larger \(h\),

\[
 -u\cdot X \ge (7/25)(3/5)-\sqrt{U^2-(7/25)^2}\,K
               \ge 9/100 .
\]

Consequently \(P/\sqrt{\nu}\ge t'=1+(9/100)/(3/2)\), \((t')^2-(1+U^2)>(13/100)^2\), and \(ch\le(3/2)U/(t'+13/100)<21/50\). This step accounts for rays and wedges outside the plane spanned by \(e\) and the screen normal.

Denote the sequence of external transverse directions by \(X_0,X_1,X_2,X_3\). Write \(s_i=e\cdot X_i\). Each prism block occupies a fixed axial length \(3+\ell\), where \(\ell=g,g,d\) respectively. The segment in glass and the subsequent segment in air have nonnegative axial lengths summing to \(3+\ell\), including at weak limits. The projected transverse displacement through that block is therefore at least \(3+\ell\) times the smaller of the two projected slopes \(s_{i-1}/H_i\) and \(s_i/Z_i\). The initial displacement from source to first entry is \(6s_0/Z_0\), and the source projection is at least \(-5\sqrt2>-283/40\).

* If \(|X_1|\ge a\), choose \(e\) along \(X_1\). The global kick bound and the two one-sided bounds above give \(s_{0:3}\ge(91/200,23/25,3/5,9/50)\) componentwise. Since every component is positive, \(H_i\le9/5\), \(Z_i\le1\), \(3+g\ge5\), and \(3+d\ge53\) give

  \[
  e\cdot F>
  -283/40+6(91/200)+5(91/200)/(9/5)
           +5(23/25)/(9/5)+53(9/50)=8113/900>9.
  \]

* If \(|X_2|\ge a\), take \(e\) along \(X_2\). Then \(s_{0:3}\ge(-1/100,91/200,23/25,3/5)\). The beam satisfies \(Z_0>3/4\), since each native beam angle is less than \(30^\circ\) in magnitude. Through block 1 the negative lower slope uses \(H_1>83/100\) and the maximum length \(3+g\le18\). The second block contributes at least \(5(91/200)/(9/5)\).

  For the last block one can do better by using the measured screen location. Write \(v=X_2/H\), \(w=B/Z\), and \(p\) for its entry position. If \(f\ge0\) is its axial air flight, then \(fR/Z=d-u\cdot F>0\) for \(S\le32\) (the tilted-plane identity proved below). Thus \(R>0\). Since \(B-Zv=c(v+u)\),

  \[
  F-p=(3+d)v+f(w-v)=(3+d)v+(d-u\cdot F)\,\frac{c}{R}(v+u).
  \]

  Here \(R\le\sqrt{1+|u|^2}=\sqrt D\) by Cauchy–Schwarz. From \(\nu=Dc^2+2cR\le(c\sqrt D)^2+2c\sqrt D\) we get \(c/R\ge(n-1)/D\). Also \(e\cdot v\ge a/\sqrt{n^2-a^2}>59/100\). The product \((c/R)e\cdot(v+u)\) exceeds \(7/40\) for the full glass prior. For an exact check divide \([1.30,1.80]\) into 50 closed intervals \([l,l+.01]\). The script verifies for each interval

  \[
  a^2>\left[U+\frac{(7/40)(1+U^2)}{l-1}\right]^2[(l+.01)^2-a^2].
  \]

  Taking the positive square root bounds \(e\cdot v-U\) below by \((7/40)(1+U^2)/(l-1)\), and multiplication by the bound on \(c/R\) gives the asserted estimate everywhere between the endpoints. Summing the physical segments yields

  \[
  e\cdot F>
  -283/40-6(1/100)/(3/4)-18(1/100)/(83/100)
           +5(91/200)/(9/5)+53(59/100)+(7/40)(50-32U)=1198637/37350>32.
  \]

Since \(|F|\le S\), these are contradictions under their stated radius tests. For each excluded large direction, \(Z_i>\sqrt{1-a^2}>39/100\) and \(R_i\ge Z_i-U|X_i|>9/100\).

For prism 3 use its actual tilted exit point \(p_e\) and subsequent nonnegative axial flight \(B_f=d-u\cdot p_e\le3+d\). The exit-to-screen equation gives \(d-u\cdot F=(R/Z)B_f\). Hence, for \(S\le9\),

\[
 R/Z\ge (50-9U)/53> m=7/8.
\]

The minimum over all original distances is at \(d=50\), since \((d-9U)/(3+d)\) increases with \(d\). The equation \(\nu=Dc^2+2cR\) then gives

\[
 H=Z+c\le(1-m)Z+\sqrt{\nu+m^2 Z^2}.
\]

If \(Z\le1/4\), squaring yields \(Z_2^2=H^2-\nu \le [(1-m)^2+m^2]/16+2(1-m)(1/4)(38/25)<(39/100)^2\). Here \(\sqrt{\nu+m^2/16}<38/25\). This contradicts the prism 2 bound and proves the last row. The earlier [final-plane critical test](../theory/data_dependent_critical_margin.md) supplies the final-plane identity. The two upstream exclusions and the resulting axial improvement use the whole physical path.

## A time-domain consequence that can be checked on the raw record

At times \(k,k+h\) passing the radius-nine test, write \(\delta=\max_i|u_i(k+h)-u_i(k)|\). For \(\delta\le1/100\) one has

\[
 |F_{k+h}-F_k|_2\le L\delta,\qquad
 L=656056900604461273520/143574187313349.
\]

The constant is intentionally conservative. The bound compares actual endpoints, so it requires no physicality of interpolated times or hardware. The following recurrence derives \(L\) for fixed hardware across the two timestamps. All norms are Euclidean. Let \(x,p\) bound the incoming \(|\Delta X|/\delta,|\Delta p_{\rm entry}|/\delta\) (if \(\delta=0\), both optical evaluations are identical). Start with \(x=p=0\) and an entry position norm bound \(A=13\). At stages \(1,2,3\) use the triples \((T,\rho,z)=(18,.09,.39),(18,.09,.39),(203,7/32,.25)\), where \(T\) bounds \(3+\ell\), and \(\rho,z\) are the normal and axial bounds. Set \(H_*=83/100\) and compute

\[
\begin{aligned}
 v'&=3x, &
 c'&=((1+1/H_*)x+3/2)/(\rho-1/200),\\
 b'&=x+3/2+U c', & w'&=b'/z^3,\\
 h'&=(U p + A+T/H_*+T U v')/(3/5),\\
 p&\leftarrow p+T\max(v',w')+(1/H_*+1/z)h',\\
 A&\leftarrow A+T\max(1/H_*,1/z),\qquad x\leftarrow b'.
\end{aligned}
\]

The final \(p\) is \(L\). Primes in this display denote difference bounds divided by \(\delta\).

* For the direction update let \(\bar B,\bar Z\) be the two outgoing endpoint means. The unit lengths imply \(\bar B\cdot\Delta B+\bar Z\Delta Z=0\). Use \(\Delta B=\Delta X+c_1\Delta u+u_2\Delta c\), \(\Delta Z=\Delta H-\Delta c\), with differences from endpoint 1 to 2. The coefficient \(\bar Z-\bar B\cdot u_2\) is at least \(\rho-\delta/2\), since the two endpoint normals exceed \(\rho\) and \(|B_1|\le1\). Also \(|\Delta H|\le|\Delta X|/H_*\). These inequalities give \(c'\) and \(b'\).
* For fixed \(n\), the map \(X\mapsto X/\sqrt{n^2-|X|^2}\) has derivative norm \(n^2/H^3<3\) on the unit disk throughout the index prior. The outgoing slope map \(B\mapsto B/\sqrt{1-|B|^2}\) has norm bound \(z^{-3}\) on the disk containing both endpoints. This establishes \(v'\) and \(w'\) by convexity of those disks.
* Internal axial flight \(h_i\) satisfies \(h_i=3+u\cdot(p_{\rm entry}+h_i v)\) with internal slope \(v=X/H\). Taking its endpoint difference gives the terms \(U p\), \(A+T/H_*\) (exit-position norm), and \(T U v'\), with divisor \(1-u\cdot v>3/5\). The full update is \(p_{\rm entry}+h_i v+(3+\ell-h_i)w\), with outgoing slope \(w=B/Z\) and nonnegative weights summing to \(3+\ell\). This gives the \(p,A\) recurrences.

For a given lag \(1\le h\le199\), calculate \(D_h\) as the largest absolute observed component difference among radius-nine endpoint pairs, minus \(2\epsilon\). If \(D_h>0\), at least one speed of every compatible system satisfies

\[
 {\rm dist}\big(N_i,(20/h)\mathbb Z\big)
 \ \ge\
 \frac{20}{2(22/7)Uh}\min\{1/100,D_h/L\}.
\]

Indeed the instantaneous face-slope difference is at most \(2U|\sin(\pi hN_i/20)|\) and \(\pi<22/7\). If all three distances were smaller, the two records would differ by less than the required amount. This excludes open neighborhoods of entire simultaneous-return lattices, regardless of wedge signs, phases, rotor ordering, cancellations or critical behavior at intermediate times. One single frequency may lie exactly on a lattice point. A small excluded width need not usefully locate the remaining speeds.

## Exact replay and scope

From the repository root run the following command.

```powershell
python research/full18/global_2026_11_18/positive_radius.py
```

The script checks the rational inequalities in the proof and uses the 200 observed pairs and their clock from the archived [synthetic coupled-vector proof fixture](../certificate_engine/spotcheck/synthetic_fullvector_record.json). With component error \(10^{-5}\), the largest radius bound is below 8.672. All 200 samples pass. Every lag has a positive \(D_h\). For example, lag 20 excludes an open box of halfwidth \(2.56465\times10^{-8}\) Hz around every triple of integer speeds in the broad prior. The `--all-lags` option prints all exact rational widths. The archived generator's point-rounding enclosure is below \(2.7\times10^{-21}\). Its [point-forward certificate](../certificate_engine/spotcheck/point_forward_certificate.json) was replayed successfully. The supplied calibration establishes that this example has a physical explanation and plays no part in the exclusions.

On the separate [October six-decimal scan](../continuation_2026_10_13/roundtrip_demo/scan_input.json), 21 of 200 samples pass the radius-32 test at the recorded error \(1/2{,}000{,}000\); zero pass the radius-nine test. At those 21 times every full-prior explanation has \(R_2>.09\) and \(Z_2>.39\). The time-independent radius condition defines a whole class of records, including records that cannot identify the hardware (a centered stationary scan is one). Recovering accurate parameter ranges, proving uniqueness, or excluding all remote solutions still requires additional information from the moving trace.
