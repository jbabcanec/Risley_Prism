> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_HARMONIC_SOURCE_V18_2026_09_27.md)

# Original-source binding for the sharper terminal harmonic constraint

September 27, 2026. The v17 harmonic theorem had a generic correlation-DAG
interface. This version reconstructs that correlation from the authenticated
original optical source, exact clock, flat-terminal reference and unit rotor.
Compilation is symbolic. The numerical optical certificate entrypoint is
implemented but is not executed; no observation, including zero, is supplied.

## What is bound

`flat_terminal_reference_source_v18_2026_09_27.py` supplies the original-source
reference F0 with all eighteen candidate inputs and all source restrictions.
The internal comparison substitutes a3=0 only in a reference copy. Zero need
not belong to the narrowed candidate interval. Each reference output has no
dependency on h3,p3,a3, while terminal glass and upstream coordinates remain.
The parent compiler's original operation domains remain in the prefix.

The harmonic wrapper independently reconstructs the unit rotor from
h3=tan(pi*dt*N3), p3=tan(phase3/2):

    C0=(1-p3²)/(1+p3²), S0=2p3/(1+p3²),
    c=(1-h3²)/(1+h3²), s=2h3/(1+h3²),
    (Cnext,Snext)=(c*C-s*S,s*C+c*S).

Free rational identities prove every pair is unit. Component clipping to
[-1,1] after each step is exact on every real input and supplies an interval
extension; it evaluates no rotor. The weights contain no division by wedge
amplitude. Paired sample/axis keys are matched to actual reference rows and
fresh formal target inputs. The scalar program is exactly

    C=sum_selected [Ck*(y_kx-F0_kx)+Sk*(y_ky-F0_ky)].

C is unpolarized. The sign epsilon is applied once by the gap compiler.
All18 inputs, native physical order, original sample count and clock remain.
The source's extra coupled restrictions are recorded obligations, not removed
from an existence claim. A necessary outer exclusion may ignore them, while
a physical witness may not.

## Coordinate and data guards

The input chart retains original tangent wedge coordinates a_j. It does not
pretend they are sine amplitudes. The fifteen-degree intersection is checked
exactly using tan15=2-sqrt3: for v=|a_j|, v<2 and (2-v)²>=3. Both endpoints
of every wedge interval must pass. The complement of this intersection stays
unresolved; the result does not cover the entire native18-degree prior.

For one closed terminal sign sector epsilon, the absolute tangent interval
must be nonnegative. A supplied sine-amplitude interval [A_-,A_+] contains
its image t/sqrt(1+t²) exactly when

    A_-²*(1+t_-²)<=t_-²,
    t_+²<=A_+²*(1+t_+²),  0<=A_-<=A_+<=1.

Zero tangent is admitted in both sectors. A box crossing signs is not silently
assigned a sign; its two closed intersections must be retained separately.

For every selected row on both axes, the numerical entrypoint would bind the
actual target and original per-axis RMS allowance and verify

    slack=d_min/14-17501/25984-|y_ka| >=0,
    slack²>=N*eta_a².

This supplies the v16 half-margin premise on every compatible candidate in
the cell. It is a deterministic compatible-subset implication, not an optical
existence proof or an unconditional full-domain residual estimate. All model
and arithmetic discrepancy must already be included in the stated RMS budget.

## Sharper gaps and whole-cell verification

REVERSE_FLATTENING_REFERENCE_CONE_V18 proves the sharper flat-reference
working band9d/8 and path gains

    (8337/88000)*d <= F_s <=6*d.

The v17 derivation therefore applies with those coefficients, including the
same exact amplitude elimination. `terminal_harmonic_sharp_v18_2026_09_27.py`
is an explicitly versioned specialization of the frozen v17 generic kernel;
the gain constants and schema change, while all corner, source-domain,
collection, strict-noise and fresh-replay logic is retained.

For m paired samples the original squared noise radius is
b²=N*m*(eta_x²+eta_y²). The two gap expressions are

    (8337/88000)*d*A_-*m-epsilon*C,
    epsilon*C-6*d*A_+*m.

Each remains affine in d,gap,source_x,source_y. Every completed variant checks
all16 corners on the whole remaining input box, preserving the exact shared
sum before enclosure. Only a positive whole-cell gap larger than b gives
exclusion. Equality, zero amplitudes, coincident frequencies and unknown
phases remain admitted. No Fourier approximation or frequency separation
is introduced.

## Evidence boundary

Fresh source replay checks the graph, all18 interval inputs, selected rows,
data mapping, sign sector, amplitude conversion, RMS contract and settings.
The source-only controls forbid all numerical optical/rotor entrypoints and
compile the actual200-sample source with formal observations. Generic tests
exercise the sharper interval kernel and scalar chart logic on unrelated
rational problems. They cannot demonstrate actual optical sharpness, cost,
physical existence or recovery.

The new association closes the generic correlation-interface gap. Numerical
optical execution remains unperformed. Native membership outside the proved
wedge intersection, useful global confinement, integration and full18
reconstruction remain open.
