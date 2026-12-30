# Recovering a scanner from the phases its clock observes

The November 18 search missed a feasible three-wedge workpiece with 43 distinct exposure times spanning 18,900 seconds. Its fast path tried 36 physical scanner charts. The current public command reads the same observations and returns a scanner on its first phase-based proposal. Independent replay checks both coordinates of all 86 readings, the motor and optical ranges, and all six sampled clear apertures. A 160-bit retrace of the saved scanner bounds its worst coordinate error by 0.009000000726 mm against the requested 0.010 mm. [Workpiece](../yes_guarantee_2026_11_18/sparse_clock_workpiece.json) · [Recovered scanner and certificate](recovered_sparse.json)

## What the miss reveals

Suppose the measured time is `tᵢ = τ + H nᵢ + eᵢ`. Here `nᵢ` is an integer, `H` is a nominal time step and `eᵢ` is the measured offset. A motor at `f` Hz advances at that row by

```
nᵢ a + eᵢ f     turns modulo one, with a = H f modulo one.
```

This is an identity at every row, including irregular or missing exposures. On the archived clock, choosing H = 450 s gives |nᵢ| ≤ 21 and |eᵢ| ≤ 0.05 s after centering. Two rates separated by 1/450 Hz differ by at most 1/9000 of a turn on those rows after rephasing. Yet the *exact* rate alias period for the entire schedule is 20 Hz, wider than the 4 Hz motor range. The difficulty is distinguishing nearly identical motions through the screen coordinates.

The solver fits the recorded advance and the residual rate as separate quantities in the **coupled vector-Snell model**. At the end, one integer per motor gives an allowed physical rate with the fitted advance. If the nearest winding lies inside the motor cap, the change from this projection is at most max|eᵢ|/(2H) turns at each row. If the nearest admissible winding is at the cap, max|eᵢ|/H suffices when 2FH ≥ 1 and the residual rate was within ±F. These are orientation bounds. The stock calculation also bounds movement at the screen and apertures. Every practical YES still goes through physical replay. [Fast fit](phase_lift.py) · [Rate projection and optical bound](clock_theory.md)

Even offsets with unrelated rational denominators can be fitted directly. For every trial advance a and residual rate s the spectral atoms factor as `exp(2πi nᵢ a) exp(2πi eᵢ s)`. A matrix product scores a small two-coordinate grid. On wider grids, integer tick indices permit one FFT across all coarse advances for each residual rate, processing blocks to bound memory. Joint refinement and Snell fitting then link the rotors. Grid sizes grow with the span of the integer indices and with the product of motor bandwidth and timing-offset span. The number of whole shaft turns during the nominal gap is absent. Two different shafts can have exactly the same coarse advance and separate only through the offsets. The original-prior regression includes such a pair, whose rates differ by exactly 5 Hz on a 50-second cadence. [Irregular-offset estimator](offset_spectrum.py) · [Exact coarse collision and blind optical replay](phase_lift_checks.py)

## Several timing intervals

More generally, write the elapsed times as integer combinations of rational intervals, `tᵢ − τ = Σⱼ Aᵢⱼ gⱼ`. One rotor has generator phases `uⱼ = gⱼ f mod 1`. If a fit places each phase in a closed interval [lⱼ,hⱼ] modulo one, the following is an **exact decision about that motor**. There must be integers kⱼ for which

```
max(f_min, maxⱼ (kⱼ+lⱼ)/gⱼ) ≤ min(f_max, minⱼ (kⱼ+hⱼ)/gⱼ).
```

Taking every lower endpoint against every upper endpoint gives linear inequalities in the integer windings. A satisfying choice yields a rational physical rate by intersection. For exact phase values a Bézout calculation recovers the single rate class modulo the rational clock's alias period. Both constructions allow exact contact with a hardware cap. They avoid forming a list of admissible winding tuples. Integer feasibility with bands can itself take time. A proposal budget expiring leaves the phase box undecided.

Two physical rates realized in the same generator-phase box differ at row i by at most `Σⱼ |Aᵢⱼ| (hⱼ−lⱼ)` turns modulo one. Short integer coordinates and few generators therefore matter more than the wall-clock duration. Fitting the phase boxes from screen observations is the separate nonlinear optical problem. An empty box suggested by a numerical fit supplies no global optical exclusion. [Exact winding decoder](clock_winding.py) · [Closed-interval and large-integer checks](winding_checks.py)

For repeating groups of exposures the solver estimates shared coarse modes using a block-Hankel singular value decomposition, fits each group's phase in the actual optics, and applies the winding decoder. For nonrepeating schedules that admit two short integer coordinates, a two-dimensional Fourier transform estimates the advances on those coordinates. Nearly coincident advances in one coordinate can separate in the other. The source, phases and optics are then refitted together. The original chart search also has a local correction which projects the optical residual off the continuous parameter directions and estimates an integer change in all shafts jointly. [Interleaved clocks](coset_recovery.py) · [Two-dimensional clock fit](torus_recovery.py) · [Local correction and its sufficient condition](alias_method.md)

## What is guaranteed

Over the named stock profiles, every scanner achieving a **positive screen margin** is represented to sufficient accuracy by a finite physical search. Holding the tick indices, residual timing offsets, motor cap and required accuracy fixed bounds the *number of speed cells* even as the nominal interval H grows without limit. Computing large rational times and encoding the motor chart still costs precision. The complete workpiece decision also covers zero margin. Neither result supplies a useful uniform time bound. For the archived clock at a hypothetical 0.001 mm clearance, the conservative optical search still permits about 3.25 × 10⁹¹ centers across all signed charts before pruning. [Proof and reproducible counts](clock_theory.md)

The public original full18 path uses the same coarse-phase construction with each glass index and wedge magnitude free. It enforces the original phase prior at time zero and fits the four affine geometry variables at fixed optics. A verified full18 scanner establishes existence within the original prior. The 0.001 mm cover count and the sampled aperture guarantee above are specific to the named stock hardware. [Full18 prior and verifier](../total_decision_2026_11_18/README.md) · [Blind full18 controls](phase_lift_checks.py)

## Stress results

With the archived timestamps and optical settings fixed, the public solver found verified scanners at effective halfwidths of 10⁻⁸, 10⁻¹⁶ and 10⁻³² mm. Each used the first projected chart. The narrower bands used higher-precision optical correction. These synthetic tests exercise numerical accuracy. They do not represent measured bench precision.

Near a band edge, minimizing average position error can still leave one spot outside tolerance. The stock search can now minimize its **largest normalized coordinate error** using trust-region linear programs on the physical model. The original checker tests the resulting chart. Sixteen seeded stock workpieces placed the generating scanner about 10⁻⁶ mm from an observation wall with 0.001 mm effective halfwidths. With this single correction disabled the public fast solver missed all sixteen. With it enabled all sixteen produced independently verified witnesses. Under the original full18 prior, eight seeded scans with independently drawn glass indices, wedge magnitudes and signed speeds also produced verified witnesses. These are finite blind tests. [Minimax correction](../yes_guarantee_2026_11_18/closed_band.py) · [Stock boundary generator](torus_checks.py) · [Full18 parameter generator](phase_lift_checks.py)

In a separate clock-dilation test, 47 nominal ticks had nonrepeating offsets with different rational denominators. Two observations per tick left a 0.001 mm effective halfwidth. Holding the scanner fixed and scaling both the nominal step and the offsets isolated the remaining bandwidth cost. The 20.09 s and 200.91 s offset spans returned verified scanners on the first projection, in about 0.16 and 0.33 seconds respectively in one warm run. The latter used a blocked FFT. At a 20,090.72 s offset span the 280 × 482,179 grid exceeded the numerical filter's work budget, all other fast proposals missed, and the generating scanner independently verified the record. This is a limit of the implemented fast path. [Generator and complete fast-search replay](clock_stress.py)

## Reproduce

From the repository root, discover a scanner and replay the saved result in a separate invocation.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/yes_guarantee_2026_11_18/sparse_clock_workpiece.json --stock-profile triple --yes-only --output recovered.json
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/yes_guarantee_2026_11_18/sparse_clock_workpiece.json --stock-profile triple --verify recovered.json
~~~

Omit `--yes-only` to continue a fast miss to the existing complete decision. The numerical search reads only the observations. Increasing the number of exposures changes the data and the replay cost. Every original row is checked.

~~~powershell
python -B research/full18/clock_recovery_2026_11_19/phase_lift_checks.py
python -B research/full18/clock_recovery_2026_11_19/phase_lift_checks.py --random-full18 8
python -B research/full18/clock_recovery_2026_11_19/winding_checks.py
python -B research/full18/clock_recovery_2026_11_19/torus_checks.py
python -B research/full18/clock_recovery_2026_11_19/torus_checks.py --public-sweep
python -B research/full18/clock_recovery_2026_11_19/torus_checks.py --public-before-sweep
python -B research/full18/clock_recovery_2026_11_19/alias_checks.py
python -B research/full18/clock_recovery_2026_11_19/clock_theory_checks.py
python -B research/full18/clock_recovery_2026_11_19/clock_stress.py --irregular
~~~
