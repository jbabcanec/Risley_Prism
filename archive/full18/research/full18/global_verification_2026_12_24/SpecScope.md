# From a generic field identity to a physical record

All results here use the coupled vector-Snell model. The clock has 20 samples per
second. A recorded position consists of two real numbers.

## Finiteness from nine exact positions

[SpecNine.lean](SpecNine.lean) proves `Wedge.Specialization.finite_nine`. On an
open dense subset of the connected strict chart `allowed`, the first nine
positions restrict each coordinate of `physicalGraph` to a finite set.
The competing scanner may have singular Jacobian or glass index equal to one.
It must be admissible at all 17 exposure times, even though **only the first
nine positions have to agree**. The graph stores angular parameters through
their sines and cosines, so recovering ordinary parameters also requires
injectivity on the chosen angular windows.

1. [SpecModel.lean](SpecModel.lean) constructs a field evaluation faithful on all
   real-analytic complex-valued functions on the connected chart. Nonzero
   analytic functions form a multiplicative set by the identity theorem.
   A prime ideal avoiding that set yields the evaluation into a fraction field.
2. [SpecLink.lean](SpecLink.lean) identifies its polynomial kernel with the
   physical graph relations. [GraphFinite.lean](GraphFinite.lean) proves
   algebraicity of every graph coordinate over the field of the first
   eighteen scalar outputs.
3. [SpecFraction.lean](SpecFraction.lean) clears a common denominator of any
   finite family of rational coefficients. [SpecFinite.lean](SpecFinite.lean)
   turns a nonzero algebraic equation into a pointwise polynomial in the
   candidate value. A distinguished coefficient remains nonzero on the
   chosen open dense set. Each competing value is a root of the same
   nonzero complex polynomial, which has finitely many roots.
4. [SpecNative.lean](SpecNative.lean) places every strict competitor with
   indices at least one in the closure of `allowed`. The proof uses a small
   simultaneous shift of the real coordinates. Strict admissibility persists
   by openness. Continuity extends the cleared polynomial identities there.

The proof supplies no numerical bound on the fiber size, enumeration algorithm,
noise tolerance or guarantee of a single remaining candidate.

## Conditional global identification from seventeen positions

[SpecNative.lean](SpecNative.lean) also proves `native_from_slices`. Its explicit
inputs include a finite extension carrying the three-stage optical ticks, a
map matching its invariants to the actual scanner and a `SliceWitness` at
each tick for every distinct pair of observation-preserving embeddings.
These last geometric data still have to be constructed.

Under those hypotheses, [SpecOptics.lean](SpecOptics.lean) uses
`OpticalDescent.descend17` to recover the 21 scalar readouts in the
observation field. [SpecTransfer.lean](SpecTransfer.lean) produces one
nonvanishing output-polynomial denominator on an open dense subset and
extends the cleared identities to continuous competitors in the closure.
[SpecScanner.lean](SpecScanner.lean) proves analyticity of the actual
record and readouts. The readout theorem then gives equality of the
18 native coordinates for a physical active scanner and an admitted
competitor, including initially flat or singular competitors.

The conditional result leaves the geometric slice hypotheses, the sharper
dimension bound on the exceptional set and the separate ten-exposure theorem
open. Its open dense set is taken in a signed analytic chart. Restricted
or lower-dimensional hardware ensembles need their own genericity argument.

## Combined statements

[NineReadings.lean](NineReadings.lean) completes angular unwrapping and
clock rescaling and compares genuine one- and two-stage scanners.
[GlobalReduction.lean](GlobalReduction.lean) instantiates the finite extension
and its physical readout. [ScreenLink.lean](ScreenLink.lean) supplies equality
on the screen under every pair of embeddings. The resulting implication
requires optical slice witnesses at ticks 0 and 1. Its observation field
still uses all seventeen positions. See the [proof index](README.md).
