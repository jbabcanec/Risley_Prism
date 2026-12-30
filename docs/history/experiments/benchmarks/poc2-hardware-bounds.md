> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/POC2_HARDWARE_BOUNDS.md)

# Deterministic two-prism hardware and noise guarantee

For every true configuration in a specified hardware tolerance box and
every measurement error within the stated hard bound, the new solver
returns all fourteen parameters within 0.001 in their respective native
units. This is a uniform interval proof, conditional on the exact optical
model and the documented arithmetic assumptions. It is not a frequency
of success measured on test cases.

The hardware box must be known independently. A box drawn around a
fitted answer is not evidence that the true hardware belongs to it.
This result does not establish 200-sample recovery over the full original
fourteen-dimensional prior. The broader long-record result remains
[Theorem J1](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/J_assembly.md).

## Two proved example regimes

Each entry below is nominal value +/- allowed variation. All fourteen
coordinates vary independently; prism order is the physical order.
The exact binary64 centers/radii used by the verifier are stored in the
result files. Angles are degrees, speeds are Hz, indices dimensionless,
and lengths use the canonical forward model's length units.

| Parameter | Profile A (`wide`) | Profile B (`edge`) |
|---|---:|---:|
| N1 | 1.4 +/- 0.000025 | 1.4 +/- 0.000025 |
| N2 | -1.7 +/- 0.000025 | -1.7 +/- 0.000025 |
| ax1 | 16 +/- 0.0125 | 17.96875 +/- 0.03125 |
| ax2 | -14 +/- 0.0125 | -17.96875 +/- 0.03125 |
| ay1 | 7 +/- 0.0125 | 7 +/- 0.0125 |
| ay2 | -11 +/- 0.0125 | -11 +/- 0.0125 |
| n1 | 1.46 +/- 0.00075 | 1.35 +/- 0.00075 |
| n2 | 1.67 +/- 0.00075 | 1.4 +/- 0.00075 |
| d | 137 +/- 0.25 | 112 +/- 0.25 |
| gap | 7 +/- 0.075 | 11 +/- 0.075 |
| beta_x | 4 +/- 0.0075 | 0.5 +/- 0.0075 |
| beta_y | -6 +/- 0.0075 | -0.3 +/- 0.0075 |
| px | 1.2 +/- 0.0075 | -3 +/- 0.0075 |
| py | -2.1 +/- 0.0075 | 2 +/- 0.0075 |

These are small calibration/manufacturing tolerance boxes. In particular,
their speed and glass-index priors are already narrower than the requested
0.001 error. Profile B includes the +18 and -18 wedge endpoints, but the
two profiles together do not cover the full signed wedge range.

Both use 200 samples at exact times k/20, k=0,...,199 (9.95 seconds from
first to last). The error target is 0.001 Hz for speed, 0.001 degrees
for angles, 0.001 for indices, and 0.001 model length units for distances.

| Verified bound | Profile A | Profile B |
|---|---:|---:|
| Uniform contraction factor, rounded upward | 0.164629 | 0.416131 |
| Sufficient hard noise allowance, rounded downward | 1.33e-7 | 3.23e-8 |
| Sufficient projected iterations | 6 | 13 |
| Guaranteed error in every coordinate | <0.001 | <0.001 |

The noise allowance bounds each x and y sample individually, in model
length units; it is not RMS or a standard deviation. For example, a total
allowance of **1e-7** is safely within Profile A's bound. All perturbations
must fit within that total budget. If ideal nearest-level quantization
were the only measurement error, a quantization step <=2e-7 would suffice
for this conservative 1e-7 example. Other errors consume the same budget;
unbounded model or timing errors are not covered.

These are sufficient thresholds, not proved maximum tolerable noise.
The interval calculation also certifies physical branch margins over
every point of each hardware box at every sample.

## Reproduce or specify hardware

Run from the repository root:

```powershell
python experiments/poc2_hardware_bounds.py --checks --output experiments/results/poc2_2026_09_29/uniform_wide.json
python experiments/poc2_hardware_bounds.py --profile edge --checks --output experiments/results/poc2_2026_09_29/uniform_edge.json
python experiments/poc2_hardware_bounds.py --hardware hardware.json --samples 200 --epsilon 0.001 --output bounds.json
```

The custom hardware JSON contains `center` and `radii`, each a fourteen
element array in this order:

```text
N1 N2 ax1 ax2 ay1 ay2 n1 n2 d gap beta_x beta_y px py
```

`results/poc2_2026_09_29/hardware_wide.json` is a saved Profile A declaration.

A failed bound returns `certified: false`; it does not prove that recovery
is impossible. Larger hardware boxes can require a different global
argument even when local inversion is well conditioned.

To recover supplied data under a proved hardware declaration:

```powershell
python experiments/poc2_hardware_bounds.py --hardware hardware.json --input scan.csv --noise 1e-7 --output recovered.json
```

The CSV has `x,y` or `t,x,y` columns and exactly the declared number of
samples. If present, timestamps must represent k/20 starting at zero.
Phases in the hardware declaration refer to this origin. The program
treats the grid as exact; timestamp validation is a file-format check,
not a certificate on a physical sampling clock.

The saved synthetic `results/poc2_2026_09_29/scans/hardware_box.csv` was
read through this entry point with that separate declaration and eta=1e-7.
`uniform_csv_roundtrip.json` records a maximum parameter enclosure radius
0.000416 (rounded upward) after four steps.

The result bounds the distance from the returned vector to every
noise-compatible configuration inside the hardware box. The returned
vector need not itself fit every sample within the measurement allowance.
Outside configurations are not excluded. With arbitrary incompatible
data, the guarantee's existence-of-compatible-truth premise does not hold.

## Why this is deterministic

Second-order interval automatic differentiation encloses the complete
hardware box, retaining cancellation in the preconditioned Hessian.
It proves a matrix bound B >= |I-C J(theta)| throughout that box and a
positive weighted norm in which B contracts. Projection onto the box
then gives a convergent inverse starting from the declared nominal
hardware, with explicit worst-case measurement and arithmetic error
budgets. No optimizer basin, random start, or Gaussian-noise assumption
enters the guarantee.

[Q_uniform_hardware_guarantee.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Q_uniform_hardware_guarantee.md)
contains the proof and formulas. Binary64 computations assume the
documented `ivx` A-fp, A-libm and A-blas contracts. When necessary, an
arbitrary-precision fallback additionally assumes mpmath's outward
interval containment. This is a computer-assisted result under those
contracts, not a fully machine-checked end-to-end proof of the math library.

The saved `--checks` controls exercise independent derivatives, two
deterministic noise patterns at three unknown hardware points, precision
fallback, and rejection of above-threshold noise or a mismatched
preconditioner. Those controls check the implementation; the whole-box
inequality is what proves the universal claim.
