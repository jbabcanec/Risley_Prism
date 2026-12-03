# A global data-only exclusion from positive optical flight lengths

For the archived October 13 coupled-vector scan, two individual vertical readings already rule out whole products of speed intervals at all allowed phases, indices, wedge magnitudes, beam settings and geometry. Over all pairs of readings, an exact integer calculation excludes at least **14.8040% of the three-dimensional folded-speed rectangle**. Including the forced sign of the vertical beam angle excludes at least **54.7360% of the original native parameter rectangle**, by Lebesgue volume. The latter denominator includes physically inadmissible parameters. These are deterministic lower bounds on an excluded set. They leave a substantial exterior unresolved.

## Positive optical weights

Use the three-prism model and native prior of REPORT.md, equations (2) and (B1). At a single time write \(X_0=q\) for the transverse incident unit direction, \(z_0>0\) for its axial component, \(u_i\) for the signed rotating exit-plane slope, and \(X_i,Z_i\) for the exiting transverse and axial unit-direction components. The flat entrance preserves transverse optical momentum. The tilted exit gives

\[
X_i=X_{i-1}+c_i u_i,\qquad c_i=H_i-Z_i
   ={n_i^2-1\over P_i+R_i}>0 .
\]

Let \(h_i\) be the internal axial travel and \(f_i=3+\ell_i-h_i\) the following external axial travel, with \(\ell=(g,g,d)\). Both are positive for the physical graph. The glass slope is \(X_{i-1}/H_i\), the external slope is \(X_i/Z_i\), and all axial denominators are positive. Sum the displacements along the actual path from the source \(b\) to the screen \(F\). Collecting the incident direction and each subsequent change in transverse momentum gives

\[
\begin{split}
F&=b+Tq+\sum_{i=1}^3 c_i S_i u_i,\\
T&=6/z_0+\sum_{j=1}^3(h_j/H_j+f_j/Z_j),\\
S_i&=f_i/Z_i+\sum_{j>i}(h_j/H_j+f_j/Z_j).
\end{split}
\]

In particular \(T>S_1\ge S_2\ge S_3\ge0\), also on the weak traversal closure. The ordering follows from \(S_i-S_{i+1}=f_i/Z_i+h_{i+1}/H_{i+1}\). This identity retains the tilted-surface intersection. It holds for unequal materials and arbitrary incident beam and source. It does not require dividing by a wedge, a speed difference, or a transmission derivative.

For any real covector \(e\), define the upper support of the source box \(B(e)=5(|e_x|+|e_y|)\). If every \(e\cdot u_i\le0\), an observed \(e\cdot y>B(e)+\epsilon\|e\|_1\) forces \(e\cdot q>0\). Likewise if every \(e\cdot u_i\ge0\), an observed \(e\cdot y<-B(e)-\epsilon\|e\|_1\) forces \(e\cdot q<0\). Both inequalities follow directly from the identity, since \(T>0\). The beam direction is shared across the record, so evidence forcing both signs excludes the hardware class. Zero wedges and zero projected slopes satisfy either weak sign condition. Equality at the data threshold does not force a strict beam sign.

## Eliminate all three initial phases for the vertical projection

Choose \(e=(0,1)\). For wedge sign \(s_i=\operatorname{sign}(\tan a_i)\), put \(v_i=s_i N_i\) and let \(\psi_i\) be the native initial phase in turns multiplied by the same sign. For a zero wedge take \(s_i=1\); its projected contribution is zero. The vertical slope is

\[
(u_i)_y=|\tan a_i|\sin 2\pi(kv_i/20+\psi_i),\qquad
|\psi_i|\le1/20 .
\]

The full prior on phase fits in the positive sine half-circle exactly when \(kv_i\bmod20\in[1,9]\), and in the negative half-circle exactly when it lies in \([11,19]\). Define \(A_h^-\) and \(A_l^+\) by these two periodic arc tests on \(v\in[-7/2,7/2]\), using the negative arc for \(h\) and positive arc for \(l\). Let \(H_\epsilon=\{h:y_{h,y}>5+\epsilon\}\) and \(L_\epsilon=\{l:y_{l,y}<-5-\epsilon\}\). The following set of folded-speed triples is excluded over the entire remaining native prior:

\[
 \bigcup_{h\in H_\epsilon,\;l\in L_\epsilon}
       (A_h^- \cap A_l^+)^3 .
\]

This union is itself an exact finite description for this test, with rational interval endpoints on the ideal \(k/20\) clock. For \(k>0\), each positive interval has endpoints \((20m+1)/k,(20m+9)/k\), and each negative interval has endpoints \((20m+11)/k,(20m+19)/k\); clip to the speed prior. The zeroth sample alone supplies neither full-phase sign. The three speeds may occupy different intervals. The construction chooses no frequencies or hardware labels from a fit.

When only a high witness exists on a speed box it excludes the half with \(\beta_y\le0\); a low witness excludes the half with \(\beta_y\ge0\). This follows from the native entrance convention, for which the sign of \(q_y\) is the sign of \(\tan\beta_y\). On each of the eight nonzero wedge-sign orthants the map \(N_i\mapsto v_i\) reflects individual axes and preserves volume. The boundary where any wedge is zero has measure zero; the sign proof itself covers that boundary.

## A two-reading certificate

On the archived six-decimal record, \(y_{1,y}=7.853643\) and \(y_{39,y}=-5.379191\). Consider the folded-speed intervals in Hz

\[
[-3.05,-2.85]\times[-2.53,-2.34]\times[-2.02,-1.83].
\]

At \(k=1\) all three projected wedges are nonpositive, and at \(k=39\) all are nonnegative, for every allowed phase. For example, \(39[-3.05,-2.85]=[-118.95,-111.15]\subset-120+[1,9]\). The other two scaled intervals lie in \(-100+[1,9]\) and \(-80+[1,9]\). Thus the two readings would force both signs of the same incident vertical direction for every \(\epsilon<0.379191\). This crosses the full ranges of the other fifteen coordinates in the folded chart. The example tolerates much larger error than the recorded allowance of \(1/2{,}000{,}000\) native units.

## Exact volume lower bounds and replay

The executable reads the six-decimal observation strings, timestamps and hard allowance from [the archived scan](../continuation_2026_10_13/roundtrip_demo/scan_input.json). It never reads its truth file, supplied parameter box, or earlier answer. The input SHA-256 is \(\mathtt{fe1a194df574aaa58dee8a1362781b439457f4333984b3f87297a4c5dc28e056}\). The file's provenance is a synthetic coupled-vector record with interval-validated rounding.

Divide \([-3.5,3.5]\) into 1,400 closed intervals of \(1/200\) Hz. At each time, mark only cells wholly contained in the relevant arc. For each pair of first and second cells, take the union of eligible third cells over common high timestamps and similarly over common low timestamps. Their intersection contains exactly the third cells excluded by both tests at this resolution. Count ordered triples, including coincident cells. Shared grid endpoints have zero volume. This computes a lower bound on the continuous union without any inference from grid centers.

| Exact coordinate allowance | High / low timestamps | Positive beam forced | Negative beam forced | Both signs forced |
| --- | ---: | ---: | ---: | ---: |
| \(1/2{,}000{,}000\) | 111 / 3 | 2,576,831,142 | 427,080,959 | 406,222,015 |
| \(1/4\) | 108 / 2 | 2,570,742,744 | 285,847,840 | 270,923,250 |

Each denominator is \(1{,}400^3=2{,}744{,}000{,}000\). For the declared noise allowance, the full-cylinder fraction is \(406222015/2744000000\). Adding the two forced counts and dividing by twice the denominator gives \(3003912101/5488000000\) for the full native rectangle. A cell forcing both signs is then counted exactly once at full volume, and a cell forcing one sign contributes half its volume. At allowance \(1/4\) the full-cylinder fraction is still above 9.87%.

From the repository root run

```powershell
python research/full18/global_2026_11_18/bridge_cone.py
python research/full18/global_2026_11_18/bridge_cone.py --speeds -3.05 -2.85 -2.53 -2.34 -2.02 -1.83
python research/full18/global_2026_11_18/bridge_check.py
```

The [checker](bridge_check.py) separately enumerates translated half-circles and Cartesian grid triples on a coarser partition, checks zero-width intervals and wraparound, reproduces the large count, and verifies loss of the strict two-reading witness at its exact noise endpoint. Neither the volume nor the remaining speed set measures a fraction of physical systems under any population distribution. A surviving box can still be entirely inconsistent. This filter certifies exclusion only and supplies no lower bound on the number of compatible systems.
