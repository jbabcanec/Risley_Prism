> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/screen_README.md)

# Last-screen geometry from the actual record

This continuation proves a strictly positive last propagation distance at
every axis and sample of the frozen200-point independent-axis record. It
does not assume sequential travel. All18 native parameters remain free over
their original prior. It has not narrowed their certified envelope or proved
global recovery.

## Derivation and prior scope

Let P be the third tilted-exit position, m the actual face slope, T the
outgoing air slope, d the screen distance, and Y the exact screen coordinate.
Set q=x/B for the incoming glass slope, A for the prism transfer gain, and
L=d-mP for the last free propagation distance. The source equations give

    Y=P+L*T,
    H=1-m*T=A*(1-m*q),
    K=d-m*Y=L*H.

The existing rational angular outer prior gives |m|<=1/3, |q|<=6/5 and
50<=d<=200. The independently verified all-prism theorem from September27
gives0<=A<=11/8. Therefore0<=H<=77/40. On a compatible point with coordinate
allowance eta, R=|observed|+eta bounds |Y|, so

    K>=50-R/3,
    L>=(50-R/3)/(77/40), whenever R<150.

Positivity follows from K>0 and H>=0 in the exact identity L*H=K; no sign
assumption about L is inserted. This constrains only the final leg. The
earlier two propagation distances retain all original possibilities.

The supplied record has max R=95.24035990656135 approximately. Exact
fractions give the uniform lower bound

    L >= 82750428477203023619596655/8726933260343104354910208
      > 9.48218876076859.

Per-port bounds are retained in the certificate. These statements apply
also to the older coarse angular outer prior; they do not use the separate
native18-degree wedge/25-degree beam sharpening. No observation recentering
is performed. The record's exact stored eta is retained.

The earlier output-transmission margin theorem already derives positive
terminal exit roots when R<150. It does not provide this explicit positive
last-step node bound or the added cancellation-preserving screen equation.
The only newly derived theorem here is the geometric consequence above;
the all-prism gain theorem is reused and its three-cell exact Bernstein
certificate is replayed.

## Implementation and checks

`screen_step.py` exposes `derive(record)`, `replay(record,certificate)` and
`attach(query,record,certificate)`. Attachment rebuilds the canonical native
optical query and compares every definition, guard, enclosure, output and
source hash before changing any bounds. It then retains all original nodes,
tightens each terminal step, and appends the exact relations

    L*H=K,
    H=A*(1-m*q).

For the native DAG, D is scaled by norm=sqrt(1+a^2) while E is normalized.
Accordingly A=B*norm*E/(t*D), and H=norm*E/(Q*t). Every divisor is positive
from the existing source-prior and record-derived node margins. No new
physical unknown or auxiliary decision variable is introduced.

`check_screen_step.py` checks two exact symbolic identities, all three gain
Bernstein cells, all400 record ports and nine tamper controls. It exports
the12-selected-sample and full200-sample graphs. The saved observation-only
candidate is read only by the existing exporter to define the accuracy
target and by the interval point control. It supplies no cut and does not
narrow a competitor prior. Generating parameters are never read.

The peer algebra audit checked native normalization, gain bounds, positive
denominators, record binding and preservation of earlier travel branches.
This is a mathematical/source audit, not a Lean proof of the interval
backend.

## Actual bounded results

All400 initial terminal-step node intervals allowed negative values, with
lower bound approximately-89.49653. The new cut makes all400 positive.

The full200 compatible-point interval control passes in0.113seconds after
setup, with maximum output interval radius5.90e-12. This is a retention
control; the pre-existing independent ideal-clock point certificate remains
the physical-existence evidence.

Full200 HC4 contraction over the original broad prior leaves all18 ranges
unchanged. On exactly the same31 saved frontier cells, one stateless3BCid
pass takes0.839seconds and produces bit-for-bit identical contraction events
to the prior baseline:10 excluded,21 surviving, no additional contractions.
Those ten exclusions predate this cut and are not new progress attributable
to it. The new constraint removes an internal branch allowed by loose node
bounds, but this test demonstrates no additional physical-prior exclusion.

The optical probes trust the pinned IBEX interval implementation. Source,
binary, graph and record bindings are stored with the results. All tests
have stopped. No global SOLVED label is justified.

`screen_SUMMARY.json` and `screen_MANIFEST.json` summarize and inventory this
continuation separately from the preceding joint-root artifacts.
