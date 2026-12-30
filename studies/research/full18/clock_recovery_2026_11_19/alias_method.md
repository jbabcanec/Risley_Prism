# Recovering integer turns from a fitted optical residual

A scanner can be close to the target on every coarse tick and still miss tight spot tolerances at the actual observation times. One residual from the coupled ray trace can estimate how many full turns each shaft gained or lost between ticks. This gives a second route when a spectral proposal has reached an incorrect speed alias.

## Exact sampled identity

Write each time as `t_i = t_0 + n_i P + u_i`, with integer `n_i` and positive cadence `P`. Take one recorded time `t_e` as the epoch of each rotor phase. Changing a physical speed from `f_j` to `f_j + m_j/P`, with integer `m_j`, and fixing its phase at that epoch changes its angle at row `i` by

```
2π m_j (u_i − u_e)/P                  modulo 2π.
```

This identity holds for arbitrary offsets and missing ticks. The cadence estimator in `alias_correction.py` uses a median-gap integer fit and rejects schedules whose largest residual exceeds a quarter period. Small offsets make the optical response smooth even across several integer turns. If all offsets coincide, the recorded rows give identical optical phases at every one of these aliases.

## One joint optical update

Let `F_0` contain the two predicted coordinates at each row of the current scanner. The matrix `J` differentiates those predictions in continuous nuisance directions, including ordinary speed corrections, phase, wedge, launch and geometry. The stock model fixes the refractive index. The derivative of the continuously extended turn variable at zero is

```
E[i,j] = (2π/P) (u_i − u_e) ∂F_i/∂φ_j .
```

Here `i` denotes one sampled ray, so each entry on the right is a two-vector. The phase derivative comes from the coupled vector-Snell equations and includes interactions among prisms. Let `Q` be the orthogonal projector off the retained columns of `J`. Solve `Q E s ≈ Q (z − F_0)`, where `z` is the midpoint of each observation band after duplicate times are intersected. Round each component of `s`, add those windings to the physical shaft speeds, and fit the stock scanner at the original times. A sharp singular-value cutoff is a numerical choice for this proposal. Each output still receives the existing independent stock, all-row and aperture replay.

For a fixed shaft count, building and factoring these tall matrices takes linear work in the sample count per iteration. The number of motor speeds admitted by aliasing does not appear in the linear solve. Finding a starting chart and reaching a fitting basin remain separate costs. The public fallback spends at most one starting chart and three corrective updates, and stops at the first verified scanner.

## A sufficient condition for rigorous integer recovery

Consider a specified tile around the scanner. Let `h` be its continuous displacement and `m` its integer winding displacement, with componentwise bounds `|h| ≤ H` and `|m| ≤ M`. Suppose interval optics throughout that tile establish

```
F(h,m) = F_0 + J h + E m + r,         |r| ≤ η .
```

For any left estimator `L` and any feasible scanner in the tile, the observed center `z` and its band half-width `w` then imply, entry by entry,

```
|m − L(z − F_0)| ≤ |I − LE| M + |LJ| H + |L|(η + w).
```

This follows by inserting the optical expansion and using `|F(h,m) − z| ≤ w`. If each resulting interval contains a single integer, all feasible scanners in the tile share that winding vector. A missing integer in any interval excludes the entire tile. The proof permits a rational approximation to the projected inverse as `L`. With `LE = I` and `LJ = 0`, the right side simplifies to `|L|(η+w)`. A bound strictly below one half suffices for rounding when the tile contains a feasible scanner. These claims require validated bounds throughout the tile. The numerical implementation computes a proposal and relies on witness replay. It does not currently construct the optical remainder enclosure.

## Reproduction and scope

From the repository root run `python -B research/full18/clock_recovery_2026_11_19/alias_checks.py` for tests and append `--sweep` for the twelve generated workpieces. The saved sparse miss gives one turn correction on the first chart. The sweep changes shaft rates, orientations, geometry, active placements, cadence and timing offsets. Each generated case has 60 distinct times, catalog glass and nominal stock wedge magnitude. Two rows at each time leave an effective half-width of 0.001 mm. The generator checks a physical positive witness, then passes only the observations to the search.

With at most three ordinary charts and repair on the first chart, four workpieces pass without a correction and seven pass on the first integer update. The remaining workpiece (seed 8) has alternating gaps of 499.7 s and 500.3 s. Its first chart suggests approximately one sixth of a turn on one shaft, which rounds to zero. A fifth ordinary chart certifies this pattern. A nearly singular projected derivative, optical curvature across a winding change or an incorrect assignment of rotor modes can each invalidate the local estimate. No uniform speed guarantee follows from these counts.

## Closing the actual measurement bands

Even exact recovery of the clock branch leaves a separate issue. A least-squares fit to centers, or an attempt to put every spot inside 80% of its band, can miss a feasible scanner. This happens when different rows push the solution toward opposite walls of their respective bands. Write `z_i` and `w_i > 0` for each component's band center and half-width. The physical screen criterion is

```
max_i |F_i(x) − z_i| / w_i ≤ 1 .
```

The shared stock routine `../yes_guarantee_2026_11_18/closed_band.py` locally minimizes this maximum. At a nearby physical chart it linearizes every selected row of the full Snell model, bounds the hardware changes, and solves a linear program for the smallest predicted maximum. It measures the actual maximum across all observations before accepting a step. Large refinements use the most violated rows and dispersed rows to form each linear program, while all observations participate in every step check. Original rational replay includes all sampled apertures. This is a feasible-point accelerator on positive-width bands. The exact decision and fixed-optics search still handle their original domains.

`torus_checks.py --public-sweep` runs the blind public path on 16 random stock scanner and sparse-clock combinations. Each coordinate is displaced toward a different randomly selected wall, leaving approximately 0.000001 mm of clearance for the source. Use `--public-before-sweep` to disable this one numerical proposal and repeat the public search on identical observations. The unprefixed `--sweep` and `--before-sweep` isolate the two-generator spectral proposal for the same records.
