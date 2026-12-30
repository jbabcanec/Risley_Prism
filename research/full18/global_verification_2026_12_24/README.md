# What nine timed positions determine

**Lean verification record · December 24, 2026**

For a generic three-prism scanner in the coupled vector Snell model, the first
nine exact positions on a calibrated uniform clock exclude every admissible
one- and two-prism scanner in the comparison class. They identify the original
scanner locally and leave only finitely many 18-parameter vectors in the
specified comparison window. A finite set can contain several distinct
three-prism scanners. The proof gives neither its size nor a procedure for
listing it.

The [combined theorem](NineReadings.lean), `Wedge.ShortStacks.nine_readings`,
places these conclusions on the same open dense set. The separate
[17-position argument](GlobalReduction.lean) still depends on a geometric
hypothesis. Neither the 17-position global theorem nor optimality of a
freely timed tenth position has a complete Lean proof here.

## Experiment and comparison class

At any fixed known sampling frequency $s>0$, the times are $k/s$ for
$k=0,\ldots,16$. Each reading gives two calibrated screen coordinates.
All instruments must transmit strictly and have positive forward travel at
**all 17 ticks**. Only the positions for $k=0,\ldots,8$ must agree.
Admissibility between exposures is unnecessary. An experiment for which
transmission is known only at nine ticks has a different domain.

| Quantity | Scope of the result |
|---|---|
| Original scanner | Three ordered 3 mm prisms, common gap, one screen. All 18 native parameters are unknown. Each index exceeds one. Signed wedge and launch angles lie strictly between $-\pi/2$ and $\pi/2$. |
| Generic | Open and dense in the strict chart `allowedAt s`. The result does not give an exceptional-set dimension bound or certify a specific instrument. |
| Competitors | One, two or three stages with the same optical equations, principal angles, initial phases in $[0,2\pi)$, rates $\lvert N_j\rvert< s/2$ and indices at least one. Each competitor may choose its own launch, entrance point, distances and rotor settings. |
| Finiteness | Counted in native coordinates inside the comparison window. When the original also lies in that window, it belongs to the finite set. Signed angles may give more than one representation of the same optical face. |
| Data | Exact, ordered, calibrated positions of constant-speed rotors. No conclusion about noisy samples, unlabelled pictures, unknown timing or programmable motion follows. |

[SamplingClock.lean](SamplingClock.lean) proves equality of the ray snapshots
after rescaling all three rates by $20/s$. The sufficient rate bound in the
written global argument is $B(s)=7s/40$ Hz, equivalent to 3.5 Hz at the
20 samples/s reference rate. It gives 140 Hz at 800 samples/s and 350 Hz at
2,000 samples/s. The wider strict half-sampling window above is used for
**finiteness and wedge count**. It supplies no stronger uniqueness guarantee.

## How the proof works

1. **Local identification.** The [original proof](../passive_uniqueness_2026_12_13/lean/WitnessTheorem.lean)
   establishes generic ranks 18 and 33 on the reference chart.
   [NativeTransport.lean](NativeTransport.lean) transfers local injectivity
   from the first nine positions to every positive sampling frequency.
2. **Distant alternatives.** The eighteen real measurements in the first
   nine positions are algebraically independent at the generic point.
   The [physical graph](Graph.md) is algebraic over eighteen hardware
   generators. Consequently each graph coordinate satisfies a polynomial
   over the measurement field. [Specialization](SpecScope.md) clears the
   denominators, preserves a nonzero coefficient on an open dense set and
   extends the identities to admissible competitors by continuity.
   [FiniteCandidates.lean](FiniteCandidates.lean) unwraps each angular
   coordinate on its comparison interval.
3. **Every matching stage is active.** A [flat face](ActiveWedges.lean)
   permits arbitrary phase changes. With [unit index](ActiveGlass.lean),
   the output is independent of the face while transmission remains strict.
   In either case a whole interval of phases would give infinitely many
   matching vectors, contradicting finiteness.
4. **A shorter instrument cannot match.** [ShortStacks.lean](ShortStacks.lean)
   prepends a plane plate of index one. Moving the entrance point back along
   the incoming ray exactly compensates for the added distance. All original
   interface rays and the screen position remain unchanged. A two-prism
   match would therefore give an impossible three-stage match with a flat
   first face. [MinimumThree.lean](MinimumThree.lean) applies the construction
   twice for a single prism. No restriction on the entrance offset is needed.

## Where the global argument stops

[LocalBranch.lean](LocalBranch.lean) constructs a differentiable choice of
matches at a persistent regular alternative. [NativeTransport.lean](NativeTransport.lean)
proves that the phase and rate differentials have the same invertible
three-by-three change of coordinates. This is a first-order constraint.

[GraphLift.lean](GraphLift.lean) builds a finite field extension over all
34 scalar measurements, with 510 internal entries from 17 times, three
stages and ten scalar entries per stage. [ScreenLink.lean](ScreenLink.lean)
proves that every pair of embeddings fixing the measurements agrees on every
screen position. [SensorLink.lean](SensorLink.lean) links the stage table
to the 21 scalar quantities used to recover the instrument.

The open step is `OpticalSlices` in [GlobalReduction.lean](GlobalReduction.lean).
For each pair of distinct embeddings, one must construct the rotating
one-variable families and prove their independence and radical properties
at ticks 0 and 1. These two ticks are used to read out the parameters from
a field constructed with **all 17 positions**. Equal spot coordinates alone
do not supply those families. The theorem `remaining_implication` proves
the implication from this premise to the stated generic identification
result on the reference chart, with the indicated physical restrictions.
The [written proof](../passive_uniqueness_2026_12_13/README.md) goes further
than the formal development.

## Reproducibility

| Fresh Lean 4.33.0 runs | Inputs | Dependency reports | Trust boundary |
|---|---:|---:|---|
| [Reference ranks and local identification](Native.log) | 51 | 240 | Standard axioms only |
| [Extensions in this directory](Extensions.log) | 32 | 104 | Standard axioms only |
| [Separate drawing and example proofs](Panels.log) | 43 | 234 | Twelve compiled numerical decisions |

The 344 timed-proof reports use only `propext`, `Classical.choice` and
`Quot.sound` or a subset. Counts measure printed dependency reports.
An implication with an unproved hypothesis also passes the axiom check.
No proof placeholders, custom axioms or compiler-based decisions were
accepted in the timed chain.

The [drawing study](../end_to_end_2026_12_23/README.md) concerns twelve
decoded masks with programmed motion under its own comparison conditions.
The build includes the five synthetic examples. Its twelve compiled Boolean
checks depend on the Lean compiler and runtime. This evidence does not
certify image extraction, physical fabrication or the numerical fit tables.

From the repository root, check the saved source hashes, generated rank
instance and recorded outputs without invoking Lean.

```sh
python -B research/full18/global_verification_2026_12_24/verify.py
```

For a fresh compilation, set `MATHLIB_ROOT` to an external prebuilt Lake
directory at revision `db584cd6d46c92f209a44c0f1c829460d327499d`. Its
`.lake/build/lib/lean` must contain `Mathlib.olean`. The command below uses
PowerShell. Omit `--panels` for timed proofs alone. Use `--lean` to specify
a Lean 4.33.0 executable for the timed chain if elan is unavailable.

```powershell
python -B research/full18/global_verification_2026_12_24/verify.py --mathlib-root "$env:MATHLIB_ROOT" --jobs 2 --panels
```

[verify.py](verify.py) creates a fresh temporary directory for compiled
files. [verification.json](verification.json) records the source and log
digests. The [reference manifest](../passive_uniqueness_2026_12_13/lean/verification.json)
pins the original sources. The three records above come from separate
compilations. The short command verifies their consistency without repeating
the builds.
