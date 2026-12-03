# Verified synthetic round trip: scan to eighteen parameters

October 13, 2026. A concrete test of the coupled-vector local inverse on a
new, noncenter synthetic parameter vector inside the unchanged certified
box. The user has no physical setup; all length values are model units.

**PASS:** all eighteen recovered parameters agree with the held-out generator
values to within .001. The largest actual error is **0.000002982799**, in gap,
and every reconstructed observation fits its declared rounding allowance.

This tests **local refinement given the correct small box**. It does not
solve discovery of that box from the full original prior or global uniqueness.
Knowing this box already gives .001 accuracy by reporting its center for any
truth inside it. The meaningful additional tests here are recovery well below
that radius and an independently verified fit to every observation.

## What the inverse received

- 200 timed x,y positions, at exact times k/20 from 0 to 9.95 seconds.
- Each position rounded to **six decimal places**, giving hard error at most
  **0.0000005** per coordinate.
- The exact coupled-vector model and the original native plus/minus .001
  parameter box, with its previously frozen observation projection.
- A deterministic starting point at alternating +.8 and -.8 in normalized
  box coordinates, different from both the center and the hidden truth.

The solver stage reads [scan_input.json](scan_input.json) and the frozen C;
it does not read [truth.json](truth.json). Its center and physical model are
prior information. The three CLI stages `generate`, `solve`, and `compare`
are separate: truth is only read by the final comparison stage. The generator
uses 80-digit interval unit-ray optics to establish the stated six-decimal
rounding bound. This internal arithmetic does not expose extra digits to the
inverse.

The first input samples are below; the entire record is in
[scan_input.csv](scan_input.csv). Decimal positions are the exact supplied
values, while the exact rational time column defines the sample clock.

| Time (seconds) | x input | y input |
| ---: | ---: | ---: |
| 0.00 | 61.306377 | 2.000061 |
| 0.05 | 58.525545 | 7.853643 |
| 0.10 | 52.296629 | 10.353703 |
| 0.15 | 46.464417 | 8.791385 |
| 0.20 | 43.804435 | 4.682650 |

## The original system and the recovered answer

Angles are degrees, speeds are Hz, indices are dimensionless, and geometry
uses native length units. Displayed values below are rounded; exact decimal
truth and exact stored binary64 outputs are retained in the linked JSON.

| Parameter | Original generator input | Recovered from scan | Actual absolute error |
| --- | ---: | ---: | ---: |
| N1_Hz | 0.0501700000 | 0.0501699998 | 1.736e-10 |
| N2_Hz | 0.3497700000 | 0.3497699999 | 1.107e-10 |
| N3_Hz | 2.4503100000 | 2.4503100000 | 1.604e-11 |
| a1_deg | 5.7388904773 | 5.7388885968 | 1.88e-06 |
| a2_deg | 5.7393604773 | 5.7393590159 | 1.461e-06 |
| a3_deg | 5.7390604773 | 5.7390596732 | 8.04e-07 |
| phi1_deg | 0.0002100000 | 0.0002106844 | 6.844e-07 |
| phi2_deg | -0.0001600000 | -0.0001601136 | 1.136e-07 |
| phi3_deg | 0.0002700000 | 0.0002700855 | 8.551e-08 |
| n1 | 1.4578679737 | 1.4578681019 | 1.282e-07 |
| n2 | 1.3651038533 | 1.3651039389 | 8.568e-08 |
| n3 | 1.6125415497 | 1.6125416388 | 8.918e-08 |
| beta_x_deg | 18.4347288229 | 18.4347287641 | 5.884e-08 |
| beta_y_deg | 0.0001400000 | 0.0001398651 | 1.349e-07 |
| b_x | 1.0002600000 | 1.0002582664 | 1.734e-06 |
| b_y | 1.9997100000 | 1.9997102666 | 2.666e-07 |
| g | 3.0003200000 | 3.0003229828 | 2.983e-06 |
| d | 99.9997600000 | 99.9997603416 | 3.416e-07 |

The full machine-readable comparison is in
[parameter_comparison.csv](parameter_comparison.csv) and
[comparison.json](comparison.json).

![Supplied scan, reconstruction, and coordinate residuals](scan_roundtrip.png)

## What was actually computed

Nine clipped projected corrections produced a local proposal. Its maximum
full-record residual was about .0000317195, larger than the observation
allowance: a projected fixed point alone is insufficient. One bounded local
minimax linear-programming correction then produced the saved full-data fit.
No truth values were used to choose this correction; it uses the supplied
observations and model Jacobian only. There was no global search.

The solver phase took about .13 seconds in this run, excluding generation,
precomputed certificate construction, plotting, and independent audits.
This is a single local timing, not a full-prior recovery benchmark.

## Independent verification

[audit_roundtrip.py](audit_roundtrip.py) implements a separate scalar Q-scaled
interval Snell circuit at 80 decimal digits. It treats every supplied decimal
and every recovered binary64 parameter exactly, and verifies:

- All 400 input rounding errors are at most .000000498431164, below .0000005.
- All 400 reconstructed residuals are at most **.000000484944052**, also
  below .0000005.
- Both systems satisfy the original parameter prior and every strict
  transmission and forward-traversal guard at all 200 samples.
- All eighteen actual parameter differences are below .001, with maximum
  **.000002982799**. These comparisons use exact rational arithmetic.
- Another 800 checks agree with the independent unit-ray formulation.

These rounded-up summaries are backed by exact endpoint values in
[audit_roundtrip.json](audit_roundtrip.json). This is one reproducible
synthetic example, not a population success-rate estimate, global uniqueness
proof, or validation against real hardware.

### A certificate for the actual finite returned answer

[audit_recovery_certificate.json](audit_recovery_certificate.json) additionally
certifies the stored finite estimate without using the held-out truth in its
bound. For **every physical system in the original box** compatible with this
reported scan at allowance .0000005, each native coordinate lies within
**.000574556** of the returned estimate. The largest bound is in distance d.
The actual observed error of .000002982799 and this larger worst-case bound
are different quantities.

For the observed y, let r enclose `|C(y-F(theta_hat))|`, using an independently
evaluated interval residual. The saved derivative majorant K and exact row
noise norm L give, for every compatible in-box x,

    |x_hat-x| <= K|x_hat-x| + r + epsilon*L.

The exact rational inverse of `I-K` yields native error bound
`(I-K)^(-1)(r+epsilon*L)/1000`. This charges the finite returned estimate's
remaining projected residual; the estimate is not assumed to be an exact
projected fixed point. The audit also checks exact box membership and a
separate fixed-point interior test. These statements use the new reported
record directly; the old nominal-record perturbation allowance is not
silently reused.

## Reproduce

From the repository root, run each stage separately:

```powershell
python research/full18/continuation_2026_10_13/roundtrip_demo/demo.py generate
python research/full18/continuation_2026_10_13/roundtrip_demo/demo.py solve
python research/full18/continuation_2026_10_13/roundtrip_demo/demo.py compare
python research/full18/continuation_2026_10_13/roundtrip_demo/audit_roundtrip.py
python research/full18/continuation_2026_10_13/roundtrip_demo/audit_recovery_certificate.py
python research/full18/continuation_2026_10_13/roundtrip_demo/plot_result.py
```

The solver records its data/projection/source hashes. Runtime fields can vary
across reproductions. Regenerate audits after rebuilding result files so that
their saved hashes refer to the current artifacts. Original certificate files
and imported scientific evidence are not modified.
