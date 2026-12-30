# A physical speed cover for finite timed scans

The construction covers all motor settings on the stated stock prior. Given any positive promised clearance in the closed screen bands, a finite search returns a scanner if such a scanner exists. The construction removes dependence on the size of the gaps in a family of clocks with a bounded number of coarse ticks and bounded timing offsets. Its cost still depends on the required angular accuracy. On the archived sparse scan the conservative optical bound is too expensive for exhaustive search.

## What the clock observes

Write the orientation of an active rotor at row \(i\), in turns, as \(\alpha+f(t_i-\tau)\pmod 1\). Here \(|f|\le F\) and the orientation at epoch \(\tau\) is free over a whole turn. The stock chart realizes this freedom using both wedge signs. Each active slot can choose its own orientation. The admissible box for the earlier restricted-phase model would require a separate argument to move the epoch.

If there are at least two distinct rational times, put \(g=\gcd_{\mathbb Q}\{t_i-t_0\}\). Two rates can induce identical orientations at every row after rephasing exactly when their difference belongs to \((1/g)\mathbb Z\). Indeed, removing the constant phase gives \((f'-f)(t_i-t_0)\in\mathbb Z\) for every \(i\). Divide all offsets by \(g\). The resulting integer offsets have gcd one, and their Bézout combination gives \((f'-f)g\in\mathbb Z\). The converse follows by substitution. At zero or one distinct time every rate can realize the same observed orientations. This criterion concerns the rotor orientations. Additional coincidences are possible when only screen positions are measured.

For any rational \(H>0\), compute exactly

\[
t_i=\tau+m_iH+e_i,\quad m_i\in\mathbb Z,\qquad
M=\max_i|m_i|,\ E=\max_i|e_i|,\ T=\max_i|t_i-\tau|.
\]

Round each timestamp relative to an anchor to the nearest coarse tick and recenter the tick and offset ranges. Repetitions, missing ticks, timestamp order and translations of the time axis do not affect the validity of the identity. The default \(H\) is the average gap between consecutive distinct sorted times. A specified \(H\) can expose a better cadence on incomplete clocks. The merit of a chosen \(H\) can be evaluated directly from the resulting counts.

Put \(u=Hf\bmod1\). Every physical rate induces the exact phase sequence \(\alpha+m_i u+e_i f\bmod1\). A virtual proposal consists of independently fitted coarse turns \(u\) and residual rate \(s\). The physical rates satisfying the coarse phase are \((u+k)/H\), restricted by the hardware cap. Clip the nearest integer to \(Hs-u\) to the admissible integer interval. With the resulting \(f\), the largest phase change is exactly

\[
\rho=\max_i\operatorname{dist}\big((f-s)e_i,\mathbb Z\big).
\]

This snapping requires a constant number of exact integer operations plus a pass over the rows to evaluate \(\rho\). If \(s\) is inside the cap and \(2FH\ge1\), \(\rho\le E/H\). The stronger \(E/(2H)\) bound holds when an unconstrained nearest integer is admissible. Open-ended fit heuristics can pass any proposed pair to this operation. They still need to infer useful rotor phases and distinguish the three physical stages from observed spots.

Several observed clock generators \(g_j>0\) can supply advance estimates \(m_j\) with half-widths \(w_j\). A physical rate at the edge of each phase band can spend the remaining optical tolerance even if the fitted centers are accurate. We can bound the global minimum of

\[
 \max_{j:w_j>0}\frac{\operatorname{dist}(g_j f-m_j,\mathbb Z)}{w_j}
\]

over the motor cap, imposing zero-width phase measurements exactly. For fixed windings \(k_j\), let \(C_j=(m_j+k_j)/g_j\) and \(a_j=w_j/g_j\). At fractional width \(s\) the intervals \([C_j-a_js,C_j+a_js]\) must have a common point within the cap. Comparing every lower endpoint with every upper endpoint gives the exact least \(s\) as the maximum of zero and \((C_i-C_j)/(a_i+a_j)\) over positive numerators. Include the lower and upper motor limits as extra lower and upper endpoints with zero slope. A known feasible assignment resolves any zero-denominator comparisons. Take a rate from the resulting interval at the least \(s\).

For the global optimum, start from any feasible rate. Test a smaller common scale with the simultaneous integer winding solver. An empty scaled box raises the global lower bound, and a feasible box supplies windings for the preceding exact calculation, reducing the upper bound. For precision \(b\), first test \(2^{-b}\) if necessary, then bisect. With an unlimited decision budget the absolute gap is at most \(2^{-b}\) after at most \(b+1\) scaled feasibility decisions. A deadline returns the best proved bracket and its physical incumbent. The default accelerators try this refinement only after the first physical chart fails replay. [Exact phase-band and minimax solvers](clock_winding.py)

## A certified speed net

**Proposition.** Let \(\eta>0\) be the maximum allowed turn difference at each row. For one rotor there exists a physical rate net of size at most

\[
\min\!\left\{
\max(1,\lceil FT/\eta\rceil),\
\max(1,\lceil 2M/\eta\rceil)
\max(1,\lceil 4FE/\eta\rceil)
\right\}.
\]

For the direct bound, partition \([-F,F]\) into equal intervals and use their midpoints. For the second bound, subdivide \([0,1]\times[-F,F]\) into equal rectangles of widths \(\Delta u,\Delta f\) satisfying \(M\Delta u+E\Delta f\le\eta\). For any two physical rates represented in the same rectangle the phase difference modulo one has distance at most this sum at every row. When one term vanishes the other can take the entire budget. This also covers a constant clock or a zero motor cap.

A closed rectangle \([u_0,u_1]\times[f_0,f_1]\) contains a physical rate exactly when

\[
\left\lceil H f_0-u_1\right\rceil
\ \le\
\left\lfloor H f_1-u_0\right\rfloor .
\]

For any integer \(k\) in this interval take the midpoint of \([f_0,f_1]\cap[(k+u_0)/H,(k+u_1)/H]\). All cell bounds are rational, hence so is the representative. The closed edge \(u=1\) represents the same coarse angle as \(u=0\) in the adjoining wrap. The calculation takes no loop over the windings even when the time span is enormous. Integer bit length still contributes to arithmetic cost. Each trial rate has a physical source and the proof covers every real rate including both endpoints. With \(k\) active rotors the rate part of the product cover uses the product of the \(k\) counts. No separation of motor speeds is required.

## From turn accuracy to a stock scanner

The coupled-vector Snell bounds in the previous stock analysis hold for independent rotor orientations at each exposure, for every geometry and signed wedge chart on the prior. With angles in radians the moving wedge-vector difference is bounded by its wedge slope times \(2\pi\eta\). The existing forward recurrence takes an angle bound of \(2\delta p_j\). Inserting the rational value \(\delta p_j=(22/7)\eta_j\) therefore bounds each screen coordinate and the radial displacement at every entrance and tilted exit face. An additional native phase parameter error can be added in the same slot. This does not require inverting an optical Jacobian. The recurrence also applies to the independent virtual phase sequence above, hence gives rigorous screen and aperture costs for snapping it to a scanner. [Stock optical recurrence](../yes_guarantee_2026_11_18/range_bound.py)

The native speed is \(v=\tan(\pi f/20)\). For a rational representative \(f\), bracket \(\tan(\pi |f|/20)\) by outward rational endpoints \(l,h\), and choose \(\operatorname{sgn}(f)\max(0,l)\). The inward choice respects the physical motor cap, including at the true endpoints. The realized rate is \((20/\pi)\arctan(v)\), so the phase error at every row is bounded by \((20/3)T(h-l)\). Increasing precision makes this smaller than the assigned positive budget. When all relative times vanish, zero native speed is sufficient.

For a blind stock proposal fitted at a rational epoch \(\tau\), the first chart retains each recovered Hertz value until this conversion. Rotate the represented fitted orientation by \(-\tau f\bmod1\) with outward rational sine and cosine bounds. Given the rotated signed unit vector \((X,Y)\), choose the wedge sign \(\sigma\) from the midpoint of the cosine and enclose \(p=\sigma Y/(1+\sigma X)\). Clamp a rational midpoint to the available phase chart \([-1,1]\), checking its absolute distance from both enclosure endpoints. The angular cost is at most twice that distance in radians. This rule terminates even at a chart seam. Split the rowwise turn budget between this epoch rotation and the inward native speed conversion using the maximum absolute observation time relative to controller zero. For \(f=4/3\) Hz and \(t=10^{16}\) s, passing the Hertz value and its tangent through binary64 would displace a sample by about \(0.359809\) turn. The precision-controlled chart passes an independent 512-bit rotor comparison on translated clocks as large as \(10^{35}\) s.

**Positive-margin corollary.** Assume some physical stock scanner has every measured coordinate within \(\epsilon-\delta\) of its target for a supplied \(0<\delta\le\epsilon\). Closed sampled aperture contacts are allowed. The previous stock interiorization lemma moves the geometry toward its strict reference at fixed optics. Affinity of the face and screen positions in the four geometry parameters gives positive rational lower bounds \(h\) on remaining screen clearance and \(a\) on remaining face clearance. The stock ray margins already handle travel and refraction over the whole prior. [Stock interiorization and uniform stage bounds](../yes_guarantee_2026_11_18/range_bound.py)

Apply the linear forward recurrence with \(\delta p_j=22/7\) in every active slot and all other differences zero. Call its screen bound \(L_s\) and its largest face bound \(L_a\). Set the total per-rotor turn budget to \(\gamma=\min(h/(4L_s),a/(4L_a))\). Spend \(\gamma/2\) on the net and \(\gamma/2\) on inward native rounding. Cover the two launch slopes, each active wedge magnitude and each initial phase parameter using their individual forward columns with a total screen budget \(h/4\) and a total aperture budget \(a/4\). Include true hardware endpoints by enclosing them outward and placing rational centers inward. The nonnegative linear majorant adds these budgets. Thus some stock center, at the interiorized geometry, retains at least \(h/2\) screen margin and \(a/2\) aperture margin.

The implementation visits blocks of this finite net. At each block it finds one native rate per rotor or proves the lifted block physically empty. Distances from this center to all represented leaf centers follow from the same phase bound, with allowance for native rounding at both ends. The stock affine geometry relaxation at the center, with screen bands enlarged by the resulting error, can exclude the whole block. Uncertain direction intervals keep the block in play. Every remaining leaf admits a terminating fixed-optics, four-variable geometry margin check. Any returned scanner must pass the existing all-row replay. This establishes a finite witness algorithm under the stated clearance promise, with no fixed cap on sample count. An exhausted or budget-limited search has the same inconclusive semantics as the existing margin search. The existing complete algebraic decision path remains available for exact contact. [Stock geometry solver](../yes_guarantee_2026_11_18/stock_search.py)

## Size on the saved clock

For the archived scan \(H=450\) s, \(M=21\), \(E=1/20\) s and \(T=189001/20\) s. The rational gcd gives an exact rotor alias period of 20 Hz, wider than the triple profile's whole 4 Hz speed interval. Nonetheless rates one coarse winding apart, \(1/450\) Hz, differ by at most \(1/9000\) turn over the rows after rephasing. This is an explicit poor-conditioning mechanism for rate readout. Producing any feasible scanner can tolerate a different winding if its physical replay passes.

At an illustrative accuracy of \(0.01\) turn, the direct bound is 1,890,010 rate cells per rotor. The rectangular bound is 168,000 and stays there under any increase in \(H\) with the same integer ticks and residuals. At an assumed **screen clearance** of \(0.001\) mm, the uniformly valid stock inequalities demand a far finer angular accuracy. The competing counts then become 1,996,207,614,694 and 187,409,886,172,749,207 per rotor. The smaller choice yields about \(3.25\times10^{91}\) optical centers across eight signed charts before pruning. Screen clearance here describes a hypothesis about a feasible scanner. A band width by itself does not establish that hypothesis. The global transfer is consequently a completeness bound, and the much smaller observed run times of candidate generation must be measured separately.

Reproduce the public bound and run the checks from the repository root.

~~~powershell
python research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/yes_guarantee_2026_11_18/sparse_clock_workpiece.json --stock-profile triple --bound 1/1000 --clock-cover --period 450
python research/full18/clock_recovery_2026_11_19/clock_theory_checks.py -v
~~~

Replacing the bound option with `--cover 1/1000` runs the fast proposal pipeline followed by the finite margin search on a miss. An optional `--max-nodes N` caps the cover search. The script tests exact cells against independent integer enumeration, covers nonuniform clocks of different sizes, compares native rate rounding with tighter enclosures and independently replays witnesses from both branches of the fallback. A separate three-wedge stress test uses 43 timed observations with \(10^{16}\)-second gaps and \(0.01\) mm component tolerance. The direct physical representative failed for all six seed assignments. The minimax phase refinement supplied an all-row verified scanner on the first assignment. This deliberately extreme schedule isolates a numerical failure mechanism. It does not establish a general blind discovery bound.
