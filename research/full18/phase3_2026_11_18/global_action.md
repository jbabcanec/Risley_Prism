# Signed tests for global infeasibility in the three-prism scanner

Two timed inequalities exclude every setting in the original ordered eighteen-parameter prior. One uses a weighted frequency test on any regularly spaced run of readings. The other uses the known narrow range of the physical phases at absolute time zero. Both work directly with coordinate-error squares. Discovery searches maximal equally spaced runs, including runs inside an irregular, unsorted, or repeated clock. The rotating and binomial probes use positive spacing up to 1/20 second. The phase-origin test allows any positive spacing. A certificate cites the rows used in its proof. [Checker](global_action.py) · [Reproduction script](global_action_checks.py) · [Exact receipts and controls](global_action_results.json)

| Challenge, all 200 timestamps distinct | Component tolerance | Measurements used | Certified inequality | Search |
|---|---:|---:|---|---:|
| One reading changed in a moving radius-one circle, with time zero in the middle | 0.00001 | 199 | Minimum normalized gap 0.030077 across all geometry slabs | 0.228 s |
| 48-sample tapered burst on the archived small-radius scan, clock starting at zero | 0.00001 | 46 | Required 64.90477, whole-prior upper bound 64.36776 | 0.044 s |
| Quarter turns of radius 55 on the original clock | 0.1 | 142 | Required 54.9, whole-prior upper bound 52.24190 | 0.047 s |

The single changed reading comes from a second admitted scanner. Its dyadic transverse enclosure and the separate dyadic certificate for the original 200-point circle establish that either part alone is physically achievable at the specified tolerance. The combined record still yields NO at tolerance 1, with minimum normalized gap 0.008773. It is feasible at tolerance 102 using the included flat scanner. The 48-reading burst also yields a certificate when a time outside the burst is moved off the uniform grid. All three challenges pass the earlier coordinate-support, quarter-turn, and gridded spectral gates without a NO. Replaying the receipts in the same process took 0.006–0.010 s using cached geometry slabs. These timings exclude witness generation and comparison with the earlier methods. The negative result for the circle uses the phases at the physical origin of time. Replaying the receipt after translating the timestamps by five seconds fails.

The radius-55 experiment brackets the switch of its fixed 142-row probe between 1.7291942284362292 and 1.7291942284366194. The whole-record achievable tolerance has the wider enclosure $1.7291942284362292<\epsilon_\ast\le55$, with a flat witness at 55. Changing just $x_{97}$ by $3\times10^{-5}$ in the original six-decimal scan still escapes both signed tests at the recorded $5\times10^{-7}$ tolerance. These gates prove one direction of the decision problem. A negative search without a receipt leaves the remaining decision methods available. [Recorded cases](global_action_results.json)

## Path action bounds for endpoint-constrained rays

Let $g\in[2,15]$, $d\in[50,200]$, $T=15+2g+d$, $|b|\le B_s=283/40$, and $U=13/40>\tan(18^\circ)$. Suppose a selected spot has true screen radius at most $R$. In each slab $[g_l,g_h]\times[d_l,d_h]$, split the physical ray at its six interfaces. For segment $s$ write $h_s,L_s,n_s$ for axial length, physical length, and index. All transmitted flights have $0\le h_s\le L_s$. The Fermat action $V=\sum n_sL_s$ is minimized by the ray among all polygonal paths on those interface planes. The action is a convex sum of distances, and Snell tangency gives stationarity. Comparing with the path through all six nominal axial vertices gives
\[
0\le V-T\le \sqrt{36+|b|^2}-6 +3\textstyle\sum_j(n_j-1)+\sqrt{d^2+R^2}-d
\le E=10.5+\sqrt{d_l^2+R^2}-d_l .
\]
All $n_sL_s-h_s$ are nonnegative, so the same $E$ bounds the excess on every partial path. For its axial extent $z$, physical length $L$ and weight $A'=\sum L_s/n_s$ we have $L\le z+E$ and
\[
 z-E/1.3\le A'\le z+E .
\]
Indeed $h_s-L_s/n_s\le(n_sL_s-h_s)/1.3$ on glass where $n_s\ge1.3$, and the left side is nonpositive in air. In particular the total $A$ also obeys $A\ge T/1.8$ and $A\le V$. We take the smaller of two upper bounds for $A$, one from $T+E$ and one from the uncombined trial action above. [Fermat proof](../global_2026_11_18/fermat.md)

For a tilted exit at nominal axial distance $z_j$ from the source and transverse position $p$, its actual axial distance is $z'=z_j+u_j\cdot p$, with $|u_j|\le U$. The prefix satisfies $|p-b|^2+z'^2\le(z'+E)^2$. If $|p|>B_s$, squaring $|p|-B_s\le\sqrt{2(z_j+U|p|)E+E^2}$ and taking the larger root gives
\[
 |p|\le P_j=B_s+UE+\sqrt{E[2(z_j+UB_s)+E(1+U^2)]}.
\]
The same upper bound holds when $|p|\le B_s$. The nominal distances are $9,12+g,15+2g$. Positive upstream glass and downstream air flights give $-3\le u_j\cdot p\le g$ for the first two prisms and $-3\le u_3\cdot p\le d$. Intersect these bounds with $[-UP_j,UP_j]$. The prefix and suffix then have axial intervals from $z_j+u_j\cdot p$ and $T-z_j-u_j\cdot p$. In the latter, $T-z_j=d+(3-j)(3+g)$ avoids counting $g$ twice.

Write $B\le A\le M$, and $a_j\le\alpha_j\le b_j$ for the fraction of $A$ downstream of exit $j$. The implementation bounds both prefix and suffix weights by the partial-path inequalities and forms a direct interval for $\alpha_j$ and a second interval from $1-\mathrm{prefix}/A$. The first 6-unit air flight is included in every prefix. Its weight is at least 6. Two further prefix upper bounds are 30 and 120. The tilted final air flight has length
\[
 L_3=(d-u_3\cdot F)/(Z_3-u_3\cdot q_3)
 \ge\max(0,d_l-UR)/\sqrt{1+U^2},
\]
where $q_j,Z_j$ are the outgoing transverse momentum and positive axial cosine. Every suffix contains this flight. If its length lower bound $l$ is positive, $L_3(1-Z_3)\le E$ yields $Z_3\ge1-E/l$. Independently, its horizontal extent is at most $R+P_3$, and its axial extent at least $d_l-UP_3$. When the latter is positive their ratio bounds the final slope and gives a second floor on $Z_3$. [Plane identities and prefix bounds](../practical_2026_11_18/oscillation.md)

Write $K=93/200$ and let $H_j$ denote the glass axial momentum at the exit. Snell gives $q_j-q_{j-1}=(H_j-Z_j)u_j$, $H_j\le n_j\le1.8$, and $|q_j-q_{j-1}|\le K$. Thus each $Z_j\ge z$ implies
\[
 |q_{j-1}|\le\sqrt{1-z^2}+\min(K,U(1.8-z)).
\]
This propagates final-ray information upstream. Independent floors on $Z_1,Z_2,Z_3$ are $1/5,1/76,1/17500$. For $R\le9$ they improve to $.39,.39,.25$ and $R\le32$ still gives $Z_2>.39$. The resulting geometry tables cover 3 gap slabs and 30 distance slabs. The radius argument is rounded upward to a half unit to reuse identical tables. Square roots are enclosed on a $2^{-45}$ grid and every reported support number is rounded in the conservative direction. [Endpoint-dependent floors](../global_2026_11_18/positive_radius.md) · [Whole-prior floors](../feasibility_2026_11_18/feasibility_theory.md)

## Balanced signed observations

For fixed hardware write $e_j(t)$ for its unit rotor, with signed wedge absorbed into a possible phase flip. Summing the transverse segment displacements gives the exact identity
\[
 (F_i-b)/A_i=q_0+\sum_j \alpha_{ij}|r_j|(H_{ij}-Z_{ij})e_j(t_i) .
\]
The source $b$ and launch $q_0$ are common to every reading. Let $w_i$ be a balanced probe, $\sum w_i=0$. Let $H,D$ be nonnegative upper bounds on the positive and signed rotor sums $\sum[w_i\cdot e(t_i)\rbrack_+$ and $\sum w_i\cdot e(t_i)$, taking $D\le H$. Given $a_j\le\alpha_{ij}\le b_j$, $Z_{ij}\ge z_j$, the normalized contribution of prism $j$ is at most the smaller of
\[
 \begin{split}
 K\,[b_jH-(8/15)a_j(H-D)],\\
 U\,[b_j(1.8-z_j)H-(0.8/\sqrt{1+U^2})a_j(H-D)] .
 \end{split}
\]
For the first use the exact bounds $(n-1)/\sqrt{1+r^2}\le H_j-Z_j\le\sqrt{n^2-1}/\sqrt{1+r^2}$. For the second use $H_j-Z_j\le n-z_j$. Subtract the lower gain, fixed for a given prism, to isolate a constant times the signed sum. The rest has nonnegative coefficients and is bounded by the positive sum. The respective pre-wedge bounds $b_j\sqrt{n^2-1} H-a_j(n-1)(H-D)$ and $b_j(n-z_j)H-a_j(n-1)(H-D)/\sqrt{1+U^2}$ increase in the common index $n$. At $1.8$, $\sqrt{(n-1)/(n+1)}>8/15$. The wedge sine and slope are bounded by $\sin18^\circ$ and $U$. [Transmitted Snell gain identities](../practical_2026_11_18/oscillation.md)

For readings $y_i$ put $s_i=w_i\cdot y_i-\epsilon\Vert w_i\Vert_1$, $Y=\sum s_i$, and $C=\max_{b\in\lbrace\pm5\rbrace^2}\sum[w_i\cdot b-s_i\rbrack_+$. Write $S$ for the sum of the three normalized support bounds above. Since $B\le A_i\le M$,
\[
 \sum_i w_i\cdot(F_i-b)/A_i\ge Y/M-(1/B-1/M)C .
\]
This follows term by term from $s_i-w_i\cdot b$ and using denominator $B$ only on its negative part. Its accumulated correction is convex in $b$, attaining a maximum at some corner. Balanced weights cancel the constant launch from the exact normalized identity and the source from the sum of the $s_i-w_i\cdot b$. A feasible scanner must therefore satisfy $Y\le MS+(M/B-1)C$ in its own slab. Strict failure in all slabs yields NO. Signed observations can cross the source box.

For the rotating probe, convolve $p$ copies of a uniform box of $m$ coefficients with $4\mid m$ and rotate the output directions by one quarter turn per reading. Balance follows from the box polynomial vanishing at $i$. For a rotor with speed at most 3.5 Hz and step at most 1/20 second, the normalized Fourier bounds of one such box at the relative phase and its double are $\min(1,4.5/m)$ and $\min(1,2.25/m)$. Convolution raises both to power $p$. Calling these $D,D_2$, Cauchy–Schwarz bounds the positive part by $H=(D+\sqrt{(1+D_2)/2})/2$. Centered binomial differences of order $2p$ in a fixed direction have signed leakage at most $D=M_w(.53)^{2p}$ with mass $M_w=4^p/\binom{2p}p$, by the central-difference symbol and $\sin(7\pi/40)<.53$. Their positive part is bounded by $(M_w+D)/2$. Numerical scores rank possible windows and directions. The checker evaluates only rational expressions and outward root bounds. [Single-box geometric bounds](../practical_2026_11_18/oscillation.md)

## A single reading against symmetric neighbours of the phase origin

At $t=0$ each native rotor phase $\phi$ is within $18^\circ$ of zero or, after absorbing a negative wedge, of $\pi$. Therefore $|\sin\phi|<.31$ and $\cos 2\phi\ge0$. Take the vertical probe $w_0=1$ against the two-sided weights $-a_k$ at $t=\pm kh$, $1\le k\le m$, with $a_k=(m+1-k)/(m(m+1))$. Their total neighbour mass is one. For a rotor increment $\omega$, its weighted mean cosine relative to the origin is
\[
 C(\omega)=\sum_{k\ne0}a_{|k|}\cos(k\omega)
 =\frac{|\sum_{k=0}^m e^{ik\omega}|^2-(m+1)}{m(m+1)}\in[-1/m,1] .
\]
Hence the neighbour mean sine equals $C(\omega)\sin\phi$. Applying the same bound to $2\omega$, the second moment of the sines is $[1-C(2\omega)\cos2\phi]/2\le(1+1/m)/2$. Their mean absolute sine is at most its square root. Both facts hold for all signed frequencies. Translating the pulse away from physical time zero generally destroys the restriction on $\phi$.

The radius bound can now differ between the middle reading and all the neighbours. For each, use its own $B,M,\alpha$ and $Z$ bounds on the same closed geometry slab. Factor out the common $s=|r|/\sqrt{1+r^2}\le.31$. The remaining gain $G=\alpha\sqrt{1+r^2}(H-Z)$ lies between $\alpha_{\min}(n_l-1)$ and $\alpha_{\max}\min(\sqrt{n_h^2-1},\thinspace(263/250)(n_h-z))$ on the closed index interval $[n_l,n_h]$. Split $[1.3,1.8]$ into 25 closed cells of width .02. Denote the resulting middle interval by $[c_l,c_h]$ and the neighbour interval by $[q-v,q+v]$. In that cell each prism contributes at most
\[
 .31\left(.31\max(c_h+q/m,\ q-c_l)+v\sqrt{(1+1/m)/2}\right).
\]
Indeed the central minus mean-neighbour signal equals $s[(G_0-qC(\omega))\sin\phi-\sum a_{|k|}(G_k-q)\sin(\phi+k\omega)]$. The first term uses the bound on the absolute initial sine and the extrema of the possible $G_0-qC$. The second uses $v$ and the mean absolute sine. This argument also bounds the reversed vertical probe.

For each possible vertical source coordinate, bound every signed contribution $w_i(F_{iy}-b_y)/A_i$ below using the appropriate positive or negative denominator and its own radius class. This sum of minima of affine functions is concave in the one-dimensional source coordinate, attaining a minimum at one of $\pm5$. If the smaller lower bound exceeds the sum of the three maximum prism contributions in all geometry slabs, it certifies NO. The receipt records the smallest strict separation across the cover and the slab determining it. [Checker](global_action.py)

Run all three receipts, chart enclosures, older-gate comparisons, timestamp and receipt mutation checks, and the small-edit control with

~~~powershell
python -S -B research/full18/phase3_2026_11_18/global_action_checks.py
~~~
