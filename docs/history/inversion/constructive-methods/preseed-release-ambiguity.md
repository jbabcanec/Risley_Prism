> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_PRESEED_RELEASE_AMBIGUITY_2026_09_22.md)

# A finite accuracy obstruction from two physical generators

There is a deterministic accuracy limit in addition to loose constructive
proof constants. The following exact pair has workpiece distances differing
by0.0022, while its complete moving scans are sufficiently close that bounded
noise can hide which distance generated the observations. No optical record
is evaluated in this proof.

This limits **accuracy to the generating hardware**. It does not prevent
finding one admissible system compatible with the observations. It does not
assert a noiseless ambiguity or settle global uniqueness. The constructive
compatible-reconstruction problem remains separate.

## Exact physical pair

Set normal incidence and zero source offsets on both axes. Fix

`n=(7/5,3/2,8/5), g=6, alpha0=(1/10,1/8,-1/12), d0=100`.

For each distance d define

`L1(d)=d+2g+3/n2+3/n3`, `L2(d)=d+g+3/n3`, `L3(d)=d`,

`alpha_i(d)=alpha0_i L_i(d0)/L_i(d)`.

Choose `d_minus=100-11/10000` and `d_plus=100+11/10000`; actual wedge sines
are `A_i=epsilon*alpha_i(d)`. Both generators use the same rotor speeds and
phases. These may be arbitrary: the proof is uniform over independent rotor
states in[-1,1]^3. Their normalized shapes lie inside the declared broad
hardware halfbox used for the preseed release.

The three first-order coefficients are exactly preserved:

`alpha_i(d)(n_i-1)L_i(d)=alpha0_i(n_i-1)L_i(d0)`.

The distances differ by0.0022, exceeding twice the requested0.001 accuracy.
All endpoint coordinates in sine/shape coordinates are exact rationals.
Native wedge angles are their physical inverse-sine conversions.

## Complete-record separation bound

Let `T8(beta,u)` be the exact normal optical Taylor polynomial through
degree8 in epsilon. The rational formal Snell recurrence yields70 odd
monomial coefficients at each endpoint. The sum of absolute coefficient
differences at each nonzero degree is

- Degree1: exactly0.
- Degree3: less than1.613859071e-5.
- Degree5: less than1.355409426e-6.
- Degree7: less than9.904663420e-8.

For every independent rotor tuple, the polynomial difference is at most
`sum_j epsilon^j S_j`, since each monomial has magnitude at most1.

The remainder `R8=F-T8` is handled by a finite mean-value estimate. A binary
interval box is explicitly rounded outward to contain both exact endpoints
and their straight segment. The existing analytic interval Taylor recurrence
bounds every shape derivative of R8 throughout this box. Therefore each
axis satisfies

`|R8(beta_plus,u)-R8(beta_minus,u)|
 <= sum_j sup_segment |partial_beta_j R8| |beta_plus_j-beta_minus_j|`.

The straight segment need not preserve the linear coefficients. Their exact
cancellation is used only at its endpoints; the segment is used only for
the remainder's mean-value theorem. Every physical branch margin is checked
on the entire segment box and on tau in[0,epsilon]. The smallest certified
margin over the scale ladder remains above0.937.

Combining the polynomial and remainder bounds proves per-axis complete
optical-record separation less than twice the following simple noise levels:

- epsilon1/16, largest nominal wedge about0.45deg: `eta=2e-9`.
- epsilon1/8, about0.90deg: `eta=1.6e-8`.
- epsilon1/4, about1.79deg: `eta=1.3e-7`.
- epsilon1/2, about3.58deg: `eta=1.1e-6`.
- epsilon1, about7.18deg: `eta=9e-6`.

These are hard per-axis errors in the forward model's position units, not
statistical standard deviations. They are sufficient levels for this
particular ambiguity construction, not optimal thresholds.

At epsilon1/16 a simpler independent truncation is already sufficient:
the exact cubic contribution is below3.940085621e-9 and the R4 difference
below2.326450495e-12, giving total scan difference below3.942412072e-9 per
axis. The degree8 bound is slightly tighter, with half-separation below
1.970689305e-9.

## What the pair proves

Define the mathematical record

`y=(F(theta_minus)+F(theta_plus))/2`.

This record is not numerically generated or stored. The separation bound
proves that it is within eta of either physical generator at every time,
hence at all original200 sample times. Any estimator presented with y has
the same input under both possibilities. Because their distance values are
0.0022 apart, at least one of its distance errors is at least0.0011. Thus a
uniform0.001 generating-distance guarantee is impossible at those noise
levels, even when every rotor quantity is known exactly.

In particular, hard input error1e-5 cannot support that uniform hardware
accuracy at any member of this declared wedge-scale ladder. This conclusion
does not block producing a compatible candidate: either of the two systems
is compatible with y within the given error. Better bounds or algorithms
can still substantially improve reconstruction and compatibility.

## Reproduction and scope

Run `python experiments/constructive_preseed_release_ambiguity_control.py`.
It checks the preserved linear coefficients exactly, verifies cubic terms
against the independently derived recurrence, computes exact degree8
coefficient differences, checks outward endpoint containment and all branch
margins, and combines interval remainder derivatives using exact fractions.
The pair, all bounds and source hashes are saved in
`experiments/results/constructive_release_2026_09_22/ambiguity.json`.

There are zero optical record evaluations, no fits, no archive cases and
no statistical assumptions. The interval arithmetic retains its explicit
`ivx` A-fp contract. No main paper or older certificate source was modified.
