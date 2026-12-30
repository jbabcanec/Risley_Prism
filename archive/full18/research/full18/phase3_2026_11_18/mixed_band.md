# Short-arc fitting with interior and mixed measurement errors

Three of four known-feasible 200-spot development workpieces produced verified scanners at coordinate tolerance \(10^{-5}\). The successful workpieces include continuous interior errors, partially saturated bounds and correlated jitter. The search accepts arbitrary signed errors in the supplied coordinate bands. Every returned rational chart is traced again at the original exact timestamps with outward arithmetic. [Search](mixed_band.py) Â· [Exact scanner charts and timings](mixed_results.json)

| Workpiece | Error structure | Result at \(10^{-5}\) | Search through first physical verification |
| --- | --- | --- | ---: |
| Short-arc scanner from case 3 | Independent uniform interior readings between \(-0.98\epsilon\) and \(0.98\epsilon\) | YES, error below \(9.9917420\times10^{-6}\) | 5.73 s |
| Short-arc scanner from case 7 | Independently chosen partially saturated readings, remaining errors between \(-0.85\epsilon\) and \(0.85\epsilon\) | YES, error below \(9.9999011\times10^{-6}\) | 5.10 s |
| Independently specified scanner | Same mixed error design, irregular clock | No scanner found by this search | 34.05 s |
| Short-arc scanner from case 7 | Different biases by axis, jitter correlated in time, irregular clock | YES, error below \(7.4916566\times10^{-6}\) | 4.80 s |

The partially saturated design selects each coordinate independently with probability 0.22 and adds a displacement of magnitude \((1-10^{-5})\epsilon\) to each selected coordinate. Its remaining \(10^{-10}\) of generating-scanner margin includes a display-rounding error below \(5\times10^{-15}\). Each fixture is generated and verified separately from proposal search. Cases 3 and 7 refer to previously approved development scanner charts; their observations and noise sequences were generated anew. The additional scanner is specified directly in the fixture code. These are development measurements. [Generators, independence boundary and replay](mixed_checks.py)

## Working with the measured bands

The prior Phase 2 proposer exhausted its candidates on all four workpieces, taking 15.85–37.74 s each. The Phase 3 common-wall decoder declined all four. Those failures and the three subsequent full-model certificates were measured on the same observations and tolerance. [Earlier proposer timings and decoder controls](mixed_previous_results.json)

On normalized time \(u\in[-1,1]\), form the Chebyshev matrix \(B_{ik}=T_k(u_i)\). For each coordinate and degree, solve

\[
 \min_{c,t} t\qquad |B_i c-y_i|\le t\epsilon .
\]

Starting at degree four, increase the degree until the sampled bands admit a polynomial to numerical resolution, then add two terms to reduce truncation bias near a cutoff. Each LP uses all 200 readings. If many observations almost attain the measured allowance, a separate fit tests whether only those rows share a common displacement. This can sharpen a temporal target when a minority of data sit on the walls. The original polynomial estimates remain available for columns that fail the common-displacement check.

Frequency proposals and the bounded coupled-Snell solver fit the temporal target to approach a physical basin. The optimizer checks the original-coordinate maximum throughout and polishes the largest violations over all rows. For a near miss with current physical ray \(f\), another LP finds a smooth correction \(Ba\) by minimizing a weighted sum of \(|a_k|\) subject to \(|f_i+B_i a-y_i|\le\epsilon\). Penalizing high-degree changes more heavily preserves temporal detail from the current physical scanner. A bounded optical predictorâ€“corrector attempts that adjustment and the original maximum is evaluated again. The full point checker accepts only an actual transmitted ray satisfying every supplied band. Exhaustion of these proposals leaves the decision open.

~~~powershell
python -B research/full18/phase3_2026_11_18/mixed_checks.py
python -B research/full18/phase3_2026_11_18/mixed_checks.py --baseline
python -S -B research/full18/phase3_2026_11_18/mixed_checks.py --replay research/full18/phase3_2026_11_18/mixed_results.json
~~~
