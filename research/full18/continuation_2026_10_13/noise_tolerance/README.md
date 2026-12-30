# Hard measurement-error tolerance on the unchanged box

October 13, 2026. This study varies the hard input error instead of assuming
the earlier test allowance `1e-8`. It uses the same exact coupled-vector
record `y0=F(theta0)`, the same 200 ideal sample times `k/20`, the same full
native prior, and the same prescribed native **plus/minus .001 box in all
eighteen parameters**. No smaller proof domain is substituted.

**The improved local certificate supports `eta=0.00000098` per measured
position coordinate: 98 times the earlier allowance. However, at
`eta=0.000002154`, two rigorously validated physical systems fit the same
record and cannot both be estimated to .001 native accuracy.** The exact
optimal tolerance is not established. Complete global exclusion at the
smaller allowance remains unresolved.

All errors here are deterministic, componentwise worst-case allowances.
They are not standard deviations, decimal rounding assumptions, or errors
in the recovered parameters. Lengths are native model units; the project
does not identify them with millimetres. The user confirmed that there is
no physical setup: this is a theoretical study of synthetic observations.

## Results and what each number means

| Method or obstruction | Position-error allowance | Meaning |
| --- | ---: | --- |
| Earlier test | `0.00000001` | An assumed benchmark, not a proved necessary input precision |
| Original frozen corrector, original direct self-map proof | about `0.0000000336180` | Largest allowance satisfying its saved scalar self-map bounds |
| Original projection, correction steps clipped to the same box | about `0.0000000753690` | Stronger sufficient bound using the saved derivative majorant |
| New noise-oriented projection, clipping to the same box | **`0.00000098`** | Verified convenient allowance; the saved resolvent threshold is about `0.000000982242` |
| Two physical alternatives fitting the nominal record | **`0.000002154`** | .001 accuracy across the full compatible set is impossible at this allowance or above |

The last two rows are different statements: a **local positive certificate**
and a **global impossibility witness**. They do not bracket a completed
global-recovery guarantee. There can still be exterior solutions at the
smaller allowance that this work has not excluded.

The certificate threshold is sufficient, not a claim of the best possible
projection or proof. Its limiting coordinate is screen distance `d`. The
new weighted contraction factor is less than `0.667702`. At the convenient
allowance `9.8e-7`, the largest certified native error is below `.000997718`.

## Why the better certificate works

Let `x=1000*(theta-theta0)`, `B=[-1,1]^18`, and `f(x)=F(theta0+x/1000)`.
For a frozen observation projection C, write

    Phi_h(x) = x + C[y0+h-f(x)].

The earlier proof required this map to send the entire original box back
into itself. That requirement sacrifices much of the available noise
allowance. Instead use

    T_h(x) = clip(Phi_h(x), -1, 1),

where clipping acts on each coordinate of the **same original box**.
No derivative cache, physical guard, coordinate scale, or domain is reduced.

The saved whole-box interval calculation gives a nonnegative matrix K
bounding `|D Phi_h|`. It charges the full center inverse defect, signed
projected derivatives through order four, and the fifth-order remainder on
the entire original box. Exact rational arithmetic verifies

    K w <= q w,     w>0,     q<1.

Coordinate clipping is nonexpansive in every positive weighted infinity
norm. Thus T is a contraction of B for every h and has a unique fixed point
reachable from every starting point in B in exact arithmetic.

Let `L_i=sum_m |C_im|`, evaluated exactly for the stored binary64 matrix, and
solve over exact rationals

    M = (I-K)^(-1) L.

Since `Phi_0(0)=0`, the clipped fixed point obeys

    |x_h| <= eta L + K |x_h| <= eta M.

If `eta < 1/max_i M_i`, it lies strictly inside B. Clipping is therefore
inactive at the fixed point: it is an actual fixed point of Phi. The closed
threshold is also valid by taking the continuous limit of fixed points for
`t*h` as `t` increases to one. The threshold does **not** certify unclipped
iteration from arbitrary box points; the implementation must retain clipping.

Every full-data solution in B for that h is this fixed point. Every system
in B satisfying `||F(theta)-y0||inf<=eta` obeys the same native bound
`eta*M/1000`. A projected fixed point alone need not fit all 400 data
coordinates. A particular perturbed record can have no full physical fit.

The new C was proposed by eighteen small linear programs minimizing row
noise amplification subject to a numerical center left-inverse condition.
All optical proof bounds were then recomputed for the frozen matrix using
the existing validated caches. The proposal's floating equalities are not
assumed exact. Three projection blends were checked; this is not an
exhaustive optimization. A separate curvature-weighted proposal was stopped
and is not used in the final certificate.

The original fixed-C deductions are saved in
[tolerance_certificate.json](tolerance_certificate.json). The improved
certificate and its optical/projection hashes are in
[projection_certificate.json](projection_certificate.json). The original
October 12 certificate and all imported scientific sources remain unchanged.

## A real information limit, not just a failed proof

We constructed two nearby alternatives with screen distances

    d_minus = 99.998999...
    d_plus  = 100.001001...

Their other parameters differ slightly to compensate for the distance
change. In particular, gap changes in the opposite direction by about
`.00050102`. Both systems satisfy every original parameter bound and every
strict refraction and forward-traversal guard at all sampled times.

Outward interval evaluation of their exact dyadic parameters proves that
their full records differ from the **same original nominal record** by at
most, respectively,

    0.000002153698582   (minus)
    0.000002153675994   (plus)

(These displayed numbers round upward.) Thus both are compatible when the
allowance is `.000002154`. Their exact distance separation exceeds `.002`.
No single distance estimate can then be within `.001` of both. Consequently
no algorithm can guarantee the requested accuracy for all compatible
systems at this allowance, even with unlimited computation.

These points lie just outside the prescribed box in d. They do not invalidate
the smaller-noise local certificate, and do not establish the exact earliest
noise level at which global ambiguity appears. They show that allowing much
larger measurement errors cannot be achieved merely by improving the solver.
The independent-axis model and its earlier noise studies are not used here.

The proposals used eighteen small linear minimax problems and four bounded
local continuation fits. Their optimization scores are not proof evidence.
[ambiguity_certificate.json](ambiguity_certificate.json) stores the validated
two-point result; [ambiguity_replay.py](ambiguity_replay.py) checks all 800
residual inequalities, exact priors, strict saved guard bounds and hashes.
Independent review also re-evaluated both points and matched their saved
optical enclosures in [audit_ambiguity.json](audit_ambiguity.json). A separate
80-digit interval unit-ray formulation passed 1,200 coordinate containment
checks and 800 direct compatibility checks, as recorded in
[ambiguity_unit_ray_audit.json](ambiguity_unit_ray_audit.json).

## Interpretation for this theoretical study

The positive theorem concerns perturbations from the exact nominal record
of this synthetic witness. If a different reported record y is used with
measurement allowance epsilon, nominal-centered compatible-set bounds must
charge `||y-y0||inf + epsilon`. These are two distinct quantities. If each
is only known to be at most epsilon, the sufficient total bound is
`2*epsilon`. For two compatible systems already known to lie in B, their
pairwise native difference is bounded by `2*epsilon*M/1000` directly.

At `eta=9.8e-7`, the allowance is about one part in 37 million of the nominal
x-coordinate span (about 36 model units). This comparison describes the
error scale; it is not a camera bit-depth or statistical averaging claim.
If one native length unit means one millimetre, the allowance would be
**0.98 nanometres**, and the explicit ambiguity already occurs at an
allowance of **2.154 nanometres**. That physical conversion is conditional:
no hardware unit or sensor error was supplied for this benchmark.

There is no physical setup to assess. The relevant result is the very small
error allowance relative to the synthetic scan's size, together with an
explicit ambiguity at a nearby error scale. This does not establish
practical robustness for ordinary experimental data. Substantially larger errors would require
more informative observations, independent parameter information, or a
less stringent recovery target. Which modification works must itself be
tested and certified; none is silently assumed here.

## Replay

Run from the repository root:

```powershell
python research/full18/continuation_2026_10_13/noise_tolerance/tolerance_certificate.py --verify
python research/full18/continuation_2026_10_13/noise_tolerance/audit_noise_thresholds.py --verify
python research/full18/continuation_2026_10_13/noise_tolerance/projection_certificate.py --verify
python research/full18/continuation_2026_10_13/noise_tolerance/audit_optimized_tolerance.py --verify
python research/full18/continuation_2026_10_13/noise_tolerance/ambiguity_replay.py
python research/full18/continuation_2026_10_13/noise_tolerance/ambiguity_unit_ray_audit.py
```

The improved certificate reuses full-box optical arrays; there is no
subdivision or global search. Exact rational replay validates the final
algebraic inequalities, while optical arrays retain their documented
validated-arithmetic contract. The algorithmic convergence theorem is in
exact arithmetic; a deployed finite-precision iteration needs a separately
charged numerical error budget. This work adds no Lean formalization and
no global exclusion certificate at the enlarged noise allowance.
