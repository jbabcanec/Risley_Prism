# Blind witnesses for short coupled-Snell arcs

The frozen phase-two proposal missed two feasible 200-spot records, 11 and 15, with all 400 coordinate errors within $10^{-10}$ of the requested $\epsilon=10^{-5}$. The smooth-center estimator worked on 11 and rejected 15. Once supplied with accurately reconstructed centers, the phase-two profiled optical search still missed both. Each stage of the new proposal uses only times, observed coordinates and the tolerance. All eighteen scanner coordinates are free.

## A short-memory global minimization

For a sorted clock and a moving window of $b$ points, let $D_i$ be its highest divided-difference row, normalized to Euclidean norm one. Its entries are proportional to $1/\prod_{k\ne j}(t_j-t_k)$. It annihilates every polynomial of degree at most $b-2$ on the window, including at irregular times. For the observation model $y_j=f(t_j)+a s_j$ with $s_j\in\lbrace-1,1\rbrace$, the decoder minimizes

$$
  \sum_i \bigl[D_i(y-a s)\bigr]^2
$$

over all signs at fixed trial radius $a=\epsilon$. Every summand depends on $b$ consecutive signs. The previous $b-1$ signs define a sufficient dynamic-programming state. For a given next state only two predecessors compete, so taking the cheaper predecessor retains a globally minimal path. Backtracking recovers a minimizing sign vector. Time is $O(N b 2^b)$ and stored predecessors occupy $O(N 2^{b-1})$. Each coordinate has its own signs. A ten-row irregular-clock test exhaustively enumerates all 1,024 sign vectors and obtains the same optimum.

Let $P$ project off the degree-22 clock polynomials. The common least-squares radius for the selected signs of both axes is $a=\langle Ps,Py\rangle/\langle Ps,Ps\rangle$. The code gates on this radius and on the measured smooth residual. Width seven yielded smooth residuals $1.93\times10^{-14}$ and $2.41\times10^{-14}$ on records 11 and 15. The minimizer is global for the specified sign objective. General noise inside a measurement band need not have this form. The inferred centers and all subsequent projections are numerical proposals.

## Optical structure and correction

1. Two slow complex tones have time derivatives $m_k=i^{-k}d^k z/du^k$ that satisfy a real order-two recurrence for $k\ge1$. We estimate the recurrence at three locations on the normalized time interval. Its roots supply a clock scale. Higher optical harmonics and a third rotor can perturb these roots.
2. Within this scale, sample signed frequency triples. At each triple the paraxial DC and complex amplitudes are linear least-squares variables. Retain diverse clock cells because the paraxial residual can favor a harmonic with small amplitude over a near-coincident physical rotor. Enumerate all six prism orders for each retained triple. Prism order affects the full Snell trace.
3. Project the smooth workpiece onto Chebyshev coefficients on its observed interval. Evaluate full vector Snell at 26 quadrature times and differentiate all eighteen coordinates. For every bounded Newton predictor, compute the predicted first twelve scalar moment residuals. Apply nonlinear bounded corrections to restore those actual low moments to the predictor's target. This lets weak directions move while the most observable coordinates stay fitted. At a regular point, the level set of twelve independent low moments has local dimension six by the implicit function theorem. The numerical search does not assume rank twelve.
4. If the first eight batches exhaust their proposals, explore perturbations in the low-moment Jacobian's kernel, changes of prism order, and changes of glass and geometry preserving first-order wedge amplitudes. Refine each through the same bounded corrector. Search time depends on conditioning and computing hardware. The loop always has a finite evaluation budget.
5. Screen candidate charts on the original 400 measurements. The dyadic replay checks the full prior, all six transmitted-path guard minima, and the original coordinate bands at the supplied rational times. Only that outward replay establishes YES. The research routine returns an empty proposal if it exhausts its budget.

## Reproduction

The frozen proposer returned six scanners across four previously studied systems. All six passed an 80-bit outward replay. Times below are elapsed wall seconds from this machine, with independent jobs also active. Slack is the requested tolerance minus the certified upper bound on the largest component error.

| Record | Clock | Search seconds | Replay seconds | Certified slack |
|---|---|---:|---:|---:|
| 11 | Uniform | 25.50 | 0.125 | $9.3964\times10^{-11}$ |
| 15 | Uniform | 20.17 | 0.148 | $9.9959\times10^{-11}$ |
| 3 | Uniform | 7.28 | 0.158 | $8.0073\times10^{-11}$ |
| 7 | Uniform | 5.25 | 0.088 | $9.6969\times10^{-11}$ |
| 11 | Shifted, jittered and reordered | 25.10 | 0.141 | $9.6923\times10^{-11}$ |
| 15 | Shifted, jittered and reordered | 8.02 | 0.167 | $8.7021\times10^{-11}$ |

From the repository root these commands generate the uniform and irregular-clock records. The code was frozen before a separately managed new-system holdout run. Cases 11 and 15 are development results. The alternate clock reuses their hardware and changes the observations. Cases 3 and 7 were previously studied.

```powershell
python research/full18/phase3_2026_11_18/slow_checks.py 11 15 3 7
python research/full18/phase3_2026_11_18/slow_checks.py 11 15 --irregular --name slow_irregular_results.json
```

Each saved result contains search diagnostics, timing and the outward receipt for successful charts. The fixture keeps its generating scanner private from the proposer. It uses the coupled-vector model and has no connection to the independent-axis solver battery.
