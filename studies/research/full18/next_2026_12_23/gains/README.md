# Uniform gain bounds for one active Snell wedge

The five scalar hypotheses formerly supplied to [OvalBounds.lean](../../count_frontier_2026_12_23/rank/OvalBounds.lean) now follow in Lean from [Optic.Prior](../optics/Optic.lean). The argument covers the whole real angle axis, including partial observed turns and a stationary motor. It uses the December parameter box and at most two downstream flat plates.

| Quantity | Uniform bound | Lean result |
|---|---:|---|
| \(g\) | \(\ge 0.819\) | `gain_g_lower` |
| \(|g'|\) | \(\le 0.217\) | `gain_g` |
| \(|g''|\) | \(\le 0.236\) | `gain_g` |
| \(|j'|\) | \(\le 0.739\) | `gain_j` |
| \(|j''|\) | \(\le 0.787\) | `gain_j` |

[GainJet.lean](GainJet.lean) proves addition, product, reciprocal and shifted square root rules on periodic functions with bounds on their actual first and second derivatives. [GainKick.lean](GainKick.lean) differentiates the Snell quotient and cancels its shared denominator to get \(K'=Krc'/S\). [GainField.lean](GainField.lean) propagates those estimates through the exit displacement, outgoing axial roots and rationalized secant factors. [GainBounds.lean](GainBounds.lean) combines both plate weights before rounding and constructs `snell_oval_gains`. All decimal bounds in the proofs are exact rationals.

The theorem `snell_gain_support` takes the reduced optical prior and an arbitrary trace parametrized by the normalized formula up to translation and positive scale. It gives a supporting line through every trace point. [SnellScreen.lean](../optics/SnellScreen.lean) supplies the separate physical screen identity. This directory establishes the one-active lower-bound argument. It does not verify a particular experimental fit, identify a unique optical prescription or decide every tolerance boundary.

## Source and slope

[Launch.lean](Launch.lean) proves the normalized momentum bound, the nominal-plane position bound from an axial displacement coefficient no larger than \(45/0.998\), and the wedge slope bound from the algebraic slope cap. [LaunchAngles.lean](LaunchAngles.lean) handles the actual angle ranges of two degrees in either launch coordinate and eighteen degrees of wedge. [LaunchGuard.lean](LaunchGuard.lean) also proves the required launch slope estimate directly from the degree-44 Horner guard in [equations.py](../../window_inverse_2026_12_22/equations.py). It proves the implication used here. Equivalence of the full SMT encoding with the optical model remains separate.

## Reproduction

Run both commands from the project root with the pinned Lean 4.33.0 toolchain. Both scripts accept `--mathlib-root` for an alternate prepared Mathlib project.

    python -B research/full18/next_2026_12_23/gains/verify_gains.py
    python -B research/full18/next_2026_12_23/gains/verify_launch.py

The scripts use the existing pinned checker to rebuild each dependency in a clean directory, verify that the source bytes remain unchanged, and reject placeholders, missing reports, unexpected diagnostics and dependencies outside the standard three Lean axioms. The transcripts are [GainBounds.log](GainBounds.log) and [Launch.log](Launch.log).
