> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_HARDWARE_TAIL_2026_09_22.md)

# Uniform physical Taylor error without local hardware centers

The exact optical map admits a useful uniform polynomial approximation over
the full glass, distance, gap, source and beam ranges, while the wedge range
remains explicitly restricted. This removes the local hardware box from the
**forward approximation bound**. It does not yet remove it from a complete
data-to-hardware recovery theorem.

The implementation is `risley_lattice/global_hardware_tail.py`; the
coefficient-only control is `experiments/global_hardware_tail_control.py`.
Its report is
`experiments/results/constructive_turbo_2026_09_22/global_hardware_tail.json`.
No optical observation record is evaluated, generated or fitted.

## 1. Broad hardware family

Allow each glass independently throughout the original range, distance
`50 <= d <= 200`, gap `2 <= g <= 15`, and both beam angles throughout
`[-25,25]` degrees. The interval proof uses source positions in `[-10,10]`,
which encloses the native `[-5,5]` prior, and beam sines in `[-.43,.43]`.
Validated trigonometric arithmetic verifies `sin(25 degrees)<.43`.
The upper glass endpoint includes the literal binary64 value stored in
`model.HI`, which lies just above the mathematical decimal `1.8`.

All wedge signs, zero wedges, phases and rotor states are allowed. The
restriction is their magnitude:

* For `|sin(ax_i)| <= 1/80`, about `.716` degrees, the degree-six error is
  below `5.416e-6`; the degree-eight error is below `5.817e-8`.
* For `|sin(ax_i)| <= 1/40`, about `1.433` degrees, the degree-ten error is
  below `5.163e-6`.

These are per-axis absolute workpiece-coordinate errors, uniform over the
entire box and **all** independent rotor values in `[-1,1]^3`. They do not
assume a known speed, a nonzero spectral line, a phase, physical ordering,
or a near-correct hardware center. They do not cover the full native wedge
range of eighteen degrees.

## 2. Taylor remainder proof

For fixed hardware and rotor state, multiply all three wedge sines by a
common homotopy variable `tau`. The exact rationalized Snell recurrence
defines a smooth axis position `f(tau)` on `[0,1]`. Its coefficient of
degree `j` at zero is homogeneous of degree `j` in the three rotor values.

The interval Taylor algebra expands instead about an interval center
`tau0 in[0,1]`, retaining terms through degree `m+1`. Induction on the
addition, product, reciprocal and square-root recurrences proves that the
last interval encloses `f^(m+1)(tau0)/(m+1)!` for every fixed hardware and
rotor point. Each fixed point uses the same hardware throughout its
homotopy. The interval calculation may forget correlations, which widens
the enclosure but does not invalidate it.

Taylor's integral remainder at `tau=1` therefore gives

\[
 |F-P_m|\le\sup_{0\le\tau\le1}
 \frac{|f^{(m+1)}(\tau)|}{(m+1)!}.
\]

Every physical radical and branch is checked over the whole homotopy:
incoming and outgoing vertical components, face cosine, glass vertical,
exit total-internal-reflection margin, internal normal, forward exit, and
propagation denominator. All reported lower margins are strictly positive.
Arithmetic uses exact-integer outward dyadic intervals at 128 fractional
bits. The control also confirms coefficient-by-coefficient agreement with
the preexisting exact Snell expression over the broad interval box.

## 3. Full normal hardware conditioned on leading coefficients

At normal beam incidence, write the actual leading coefficients as `l_i`.
The downstream levers are

\[
 L_1=d+2g+3/n_2+3/n_3,\quad L_2=d+g+3/n_3,\quad L_3=d.
\]

The observable coordinate identity

\[
 A_i=\frac{l_i}{(n_i-1)L_i}
\]

allows all three glasses, distance, gap and source positions to range
broadly while the wedge sines adapt to the supplied leading coefficients.
The denominator stays strictly positive throughout the original prior.
`normal_observable_box` encloses this entire dependent family using exact
endpoint arithmetic; it accepts leading intervals as well as exact values.

For the exact mathematical coefficient fixture
`l=(927/3200,863/2048,-5/16)`, sources in `[-10,10]`, and the full glass and
geometry ranges, the degree-six remainder is below `1.962e-6`; the
degree-eight remainder is below `1.509e-8`. This is a universal box
coefficient calculation, not a generated scan or a successful inverse case.
Spectral amplitudes must not be silently substituted for these Taylor
coefficients.

## 4. What this supplies to compatibility

Suppose an observation is within `eta` of one true physical system. Suppose
a candidate is admissible and its polynomial surrogate residual is within
`gap` of the best surrogate residual **among physical systems in the
declared family**. If the true and candidate tail bounds are `rt` and `rc`,
then the triangle inequality gives

\[
 \|F(\widehat\theta)-y\|_\infty\le\eta+r_t+gap+r_c.
\]

Using the degree-eight broad box, `eta=1e-5` and `gap=1e-8` gives the
conditional bound `1.012632597e-5`. The physical minimax construction in
that premise remains unsolved; the number is **not a recovery guarantee**.
Fitting a free polynomial does not establish the premise, because its
coefficients can fail to correspond to any physical prism system.

The remaining work is to connect the finite noisy record to the physical
coefficient manifold, retain resonance ambiguities, and construct an
admissible tuple with a certified residual. A degree-eight unrestricted
three-variable polynomial has 165 coefficients per axis, so even the
200-sample regression requires conditioning and alias checks. Exact
coefficient inversions and a small forward tail do not remove that step.

Independent audit passed the recurrence, remainder normalization, physical
branches, dependent observable enclosure and conditional transfer. The
binary upper-glass endpoint issue found during audit was corrected and the
control rerun successfully.
