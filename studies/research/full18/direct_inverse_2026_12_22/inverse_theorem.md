# What a drawing determines about a Risley scanner

**Research theorem, December 22, 2026.** [Geometric proof](compression.md) · [Polynomial tests from the drawing](hierarchy.md) · [Window model](../window_inverse_2026_12_22/theory.md)

An ideal observation \(C\) is a compact subset of the calibrated plane with at least two points and empty interior. The error \(d_H\) is symmetric Euclidean Hausdorff distance in mm. The scan may start and stop anywhere. Its order, ends, tracing multiplicities and timing are absent. No smoothness or visibility of particular features of \(C\) will be assumed. The statement covers any continuous partial window of the model. A raster or a finite point set representing a continuous trace requires a resolution allowance. Arbitrary removal of interior strokes changes the observation model.

## 1. The physical family

Use the [December hardware prior](../proof_search_2026_12_03/TARGET.md) with the free observation window. Let \(\theta\) contain the three wedge tangent magnitudes and glass indices, detector distance, common gap, launch slopes and offsets, and one common camera translation. Write \(F_\theta(x)\) for the translated, coupled vector Snell spot at phase \(x\in\mathbb T^3\), in turns. Let \(g_\theta(x)\) be the least of the six signed **axial** lengths of travel, in mm, through each glass slot and the air immediately following it. Specifically, with entry position \(p\), transverse momentum \(q\), glass axial momentum \(h\), tilted face vector \(b\), and gap or screen distance \(G\), the two lengths are

\[
 \ell=(3+b\cdot p)/(1-b\cdot q/h),\qquad 3+G-\ell .
\]

The [angular bounds](../window_inverse_2026_12_22/extent.md) and [transfer proof](../realizability_2026_12_22/check_transfer.py) allow both functions to be evaluated on the compact phase and hardware domains even at zero or negative travel. For the angular bound one can apply the three successive bounds at the three physical slots regardless of activity. A tilted index-one slot has positive incidence and zero kick. Keep even optically redundant slots as specified when measuring clearance. A negative length is never accepted as physical.

An active wedge has tangent \(r_i>0\) and index \(n_i>1\), whether moving or stationary. Let \(\Theta_k\) allow at most \(k\) active wedges. It is closed, since inactivity is \(r_i(n_i-1)=0\) and there are finitely many choices of slots. It includes entirely inactive settings, which only give a single point. In a positive-count comparison, any such constant spot also has a strict one-active realization. Use a centered axial beam, place a stationary active wedge last, keep the earlier faces flat, and translate the camera to the required spot. Every intersection then has strictly positive axial travel. Thus including zero in the closed count ceilings does not change strict image feasibility or the infimal error for any ceiling at least one. Optical slot order is fixed. No permutation symmetry is assumed.

A finite scan has phase set \(A=\phi+[0,1]u\bmod\mathbb Z^3\). The motors have constant signed speeds. The duration is free and positive, so every finite \(u\) is possible by slowing the motion enough. A strict scan requires \(g_\theta>0\) everywhere on \(A\), hence a positive minimum. Weak scans allow equality. The weak convention will describe limits.

## 2. One test for exact and robust necessity

Define the *best clearance* for a count ceiling \(k\) by

\[
 \Gamma_k(C)=
 \max_{\theta\in\Theta_k,\ U,\ F_\theta(U)=C}
       \min_{x\in U}g_\theta(x),
 \qquad U=\phi+[0,1]w+H_V .
\]

Here \(V\) ranges over rational subspaces, \(H_V\) is their image in the torus, and \(w\in V^\perp\). Include \(V=0\). The empty maximum is \(-\infty\). This definition allows the signed analytic extension in the maximization. Define also the actual strict image distance

\[
 \Delta_k(C)=\inf_{\theta\in\Theta_k,\ A\ {\rm finite},\ \min_A g_\theta>0}
       d_H(C,F_\theta(A)).
\]

**Theorem.** Whenever the maximum defining \(\Gamma_k\) is nonempty it is attained by a single finite segment. The following table is exhaustive.

| Best clearance | Exact physical scan through \(k\) | Infimum of strict image error |
|---|---|---|
| \(\Gamma_k>0\) | Exists | Zero, attained |
| \(\Gamma_k=0\) | Impossible | Zero, unattained |
| \(\Gamma_k<0\), including \(-\infty\) | Impossible | Strictly positive |

In particular, assuming a strict three-slot realization exists, **three are necessary exactly when \(\Gamma_2\le0\)**. The necessity persists at sufficiently fine positive resolution **exactly when \(\Gamma_2<0\)**. A strict three-slot realization itself is equivalent to \(\Gamma_3>0\). The same statement compares any two consecutive count ceilings.

**Proof.** The [phase limit argument](compression.md) and its [converse](../window_inverse_2026_12_22/closure.md) identify all \(U\) with the closure of the finite phase sets. This is compact in the Hausdorff metric on nonempty compact subsets of the torus. All static settings except translation belong to a compact box. On any bounded-error family, translation is bounded by the target radius about the origin plus the error and the uniform bound on the untranslated spot. Consequently we can extract a convergent static subsequence as well. Uniform continuity gives convergence of image sets and of minimum clearances. The exact-image constraint is closed. Thus the maximum exists whenever there are candidates.

By [geometric compression](compression.md), a maximizing \(U\) contains a single finite segment with the same image on the same static optics. Its minimum clearance can only increase, and every finite segment was already eligible. This proves attainment and the strict criterion.

If strict scans have error tending to zero, take a limit as above. Every length is nonnegative there, so \(\Gamma_k\ge0\). Conversely, a finite weak scan can be made strict with arbitrarily small image error. Use the [optical transfer lemma](../window_inverse_2026_12_22/theory.md) at unchanged phases, scaling its three tangents by \(1-5\rho,1-32\rho,1-50\rho\) respectively, for \(0<\rho\le0.01\). Every length becomes positive, no new wedge is activated, and spot displacement is at most \(20000\rho\) mm. This gives \(\Delta_k=0\) and completes the proof. If \(\Gamma_k=0\), the clearance of **every** sequence of strict near-realizations tends to zero, by the same compactness argument.

### What can be certified from a blurred observation

If \(d_H(P,C)\le\delta\), every strict design through \(k\) has error on \(P\) at least \(\Delta_k(C)-\delta\). A three-wedge witness for \(C\) fits \(P\) at allowance \(e\ge\delta\). Thus a minimum of three is guaranteed whenever

\[
                 \delta\le e,\qquad e+\delta<\Delta_2(C).
\]

At equal observation and fitting tolerances \(\delta=e\), half the gap is sharp for worst-case Hausdorff perturbations, apart from equality. Indeed, for any \(e>\Delta_2(C)/2\), take a strict lower-count image \(S\) with \(d_H(C,S)<2e\). The compact set of midpoints of all pairs in \(C\times S\) at distance at most \(d_H(C,S)\) lies within \(d_H(C,S)/2\) of each set in both directions. Finite sufficiently fine samples of that midpoint set still fit both at allowance \(e\). This statement uses arbitrary bounded Hausdorff disturbances. A prescribed camera or raster can restrict the possible disturbances.

### Minimum count versus historical count

Let \(k_0\) be the smallest ceiling with \(\Gamma_{k_0}\ge0\), if any. The numbers of active wedges capable of approaching \(C\) arbitrarily closely by strict scans are **exactly** \(k_0,k_0+1,\ldots,3\). Below \(k_0\) the gap is positive. At \(k_0\) the weak finite realization above has exactly \(k_0\) active wedges by minimality. Contract it into strict scans. For each such finite scan, strict clearance is open in the static settings. Activate any required additional slots with arbitrarily small parameter perturbations, increasing a zero tangent or a unit index or both. By continuity the image error increases by arbitrarily little. This uses the actual prior, which allows arbitrarily weak active wedges.

The same perturbation works for any strict scanner with **slack** inside a positive fitting tolerance. It says nothing about adding a wedge while maintaining exact equality. The historical count at zero error is determined only if all exact strict realizations agree on it.

## 3. The full limiting inverse for static parameters

Let \(\mathcal B_k(C)\) be the set of static settings \(\theta\) of **finite weak** scans through \(k\) with image \(C\). Then

\[
 \mathcal B_k(C)=
 \bigcap_{\epsilon>0}
 \overline{\{\theta\in\Theta_k:\ \exists A\ {\rm finite},\
      \min_Ag_\theta>0,\ d_H(F_\theta(A),C)<\epsilon\}} .
\]

Indeed, extract a sequence of near-fits approaching the chosen static setting. Compactify the phases and compress on those very optics. The converse follows by the uniform contraction. The set is compact. This equality concerns all static settings simultaneously, including glass, launch and geometry. Compression can change the motor settings, so they require a separate statement.

## 4. What survives about the motors

Mark a scan by its static settings, start \(\phi\), finish \(\psi=\phi+u\) modulo one, compactified length \(b=\|u\|/(1+\|u\|)\), and direction \(D=u/\|u\|\). Very small errors on a nonconstant \(C\) preclude \(\|u\|\to0\) by uniform continuity. A continuous mark may ignore inactive motors. Their arbitrary phases and advances are retained here so the characterization is literal in the three-slot chart.

**Theorem.** The set of limits of marks of strict scans through \(k\) with image error tending to zero consists exactly of the following union.

- Every ordinary mark with \(b<1\) of a finite weak realization of \(C\).
- For every weak realization \(F_\theta(\phi+[0,1]w+H_V)=C\) with \(V\ne0\), all the marks

\[
 b=1,\qquad D\in V,\quad \|D\|=1,\qquad
 \psi=\phi+w+h,\quad h\in H_V .
\]

The last two choices are independent. Use the union over all representations, with \(w\in V^\perp\) throughout.

**Proof.** A bounded subsequence of advances gives a finite weak scan by continuity. For escaping advances use the lattice extraction in [the geometric proof](compression.md). The projection onto \(V^\perp\) converges to \(w\), so the limiting direction lies in \(V\). The remaining contribution to the endpoint lies in the closed group \(H_V\).

Conversely, lift \(h\) to \(h_0\in V\). Take an integer lattice basis \(b_1,\ldots,b_s\) of \(V\cap\mathbb Z^3\) and write \(D=\sum c_i b_i\). For integer \(n\to\infty\) choose

\[
 u_n=w+h_0+
 \sum_{i=1}^{s}\big(\lfloor n^{s+1}c_i\rfloor+n^i\big)b_i .
\]

Every arc is contained in the specified phase set, has the prescribed endpoint and has direction tending to \(D\). For any integral row not annihilating \(V\), its dot product with \(u_n\) diverges in absolute value. Either the leading term along \(D\) survives or the highest surviving lower power dominates the bounded rounding error. For rows annihilating \(V\) the dot product is fixed. The Fourier proof therefore gives Hausdorff convergence to the entire phase set. Contract the optics by a vanishing amount to make the arcs strict, leaving their marks of motion unchanged. The same contraction gives the finite part of the union.

Even perfect support data are unchanged under reversal \((\phi,u)\mapsto(\phi+u,-u)\). The rate vector \(u/T\) also varies with every admissible duration \(T\). Absolute rates in seconds and traversal orientation are therefore unavailable from support alone. An unordered axis of relative advances can be meaningful after quotienting reversal.

## 5. A sharp test for recovering any continuous scalar

Assume the limiting inverse is nonempty. Let \(f\) be any continuous real quantity on the compact region of relevant static settings or on the marked compactification above. For each small \(\epsilon>0\), range it over strict scans through \(k\) within \(\epsilon\) of \(C\). The infimum and supremum converge to the minimum and maximum of \(f\) on the corresponding limiting inverse. To see this, use nested compact closures of the feasible marks and take a subsequence of their extrema. Conversely every limiting value is approached by strict scans at arbitrarily small error.

The optimal deterministic worst-case absolute error of a single scalar estimate at that observation tends to

\[
                 \tfrac12(\max f-\min f).
\]

The midpoint attains the bound and the two extremes force it. Thus a quantity can be recovered stably in the vanishing-error limit **if and only if it is constant on the limiting inverse**. For observations \(P_j\) within \(\epsilon_j\to0\) of \(C\), each design fitting \(P_j\) within \(\epsilon_j\) is within \(2\epsilon_j\) of \(C\). The same upper limit holds, and \(P_j=C\) is an allowed worst-case observation. This is a statement about consistency under deterministic errors, without a convergence rate or a probability law.

These results characterize what geometry determines. The [polynomial hierarchy](hierarchy.md) gives a way to exclude lower counts using only finite constraints. An efficient general recovery algorithm, including exact contact for arbitrary noisy images, remains open.
