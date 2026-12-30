> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/apriori_bounds_2026_11_02/UNIFORM_NOISE_OBSTRUCTION.md)

# Why excluding exactly zero wedges is insufficient

This note concerns the independent-axis model and the original native prior.
It proves an obstruction to a **uniform positive noise allowance** over a
class permitting arbitrarily small positive wedges. It does not classify an
arbitrary supplied observation, or rule out useful observation-checkable
success regimes. No numerical case, inverse solve, or SMT query is used.

Write the wedge chart as `a_i = tan(pi*ax_i/180)`. For each sufficiently small
`delta > 0`, choose all three `a_i = delta`, all phases zero, all glass indices
`3/2`, screen distance `100`, gap `5`, and zero beam angles and source offsets.
Consider two systems differing only in their speed triples:

```
A_delta: (1, 2, 3)
B_delta: (1, 2, 7/2)
```

Both are in the original prior. Every wedge is strictly positive. All speeds
are at least `1 Hz`, and every pair of speed magnitudes within either system
is separated by at least `1 Hz`. The third native speeds differ by `1/2 Hz`.
These choices specify counterexample witnesses, not additional calibration
information or restrictions imposed on an unknown observation.

At `delta = 0`, the incident ray and every outgoing ray are normal, the
transverse positions vanish, and the output is exactly zero for every rotor
phase. In the frozen homogeneous optical equations the relevant values are
`Q = E = Z = 1` and `B = D = 3/2`. The glass and air propagation lengths are
strictly positive. Thus all optical guards have strictly positive margins at
this limit.

Treat the three rotor phases as independent points of the compact torus
`T^3`. The finite optical composition is continuous in `(delta, phases)`
near `{0} x T^3`. Compactness therefore supplies one `delta_0 > 0` on which
all guards stay uniformly positive for every phase. On this compact guarded
domain, uniform continuity gives

```
sup_{phases in T^3} ||F_delta(phases)||_infinity -> 0
as delta -> 0+.
```

Consequently, for every prescribed `eta > 0`, a sufficiently small positive
`delta` makes **both complete traces** lie within `eta` of the same zero
observation. This holds at all real times, hence at every finite selection of
sample times, including all 200 original samples. Their third speeds still
differ by `1/2`. For every estimator applied to that common observation, the
triangle inequality forces native speed error at least `1/4` for one of the
two allowed systems. In particular, no estimator can guarantee native error
`<= 1/1000` uniformly on this class at any positive noise allowance.

The records themselves need not be constant. At zero time their Y outputs
vanish. At the first original positive sample, all three positive speeds in
each displayed triple have positive sine. The derivative of the Y output at
`delta = 0` is

```
(n - 1) * sum_i L_i * sin(2*pi*N_i/20),
L_i = d + (3-i)*gap + 3*(3-i)/n > 0,   n = 3/2.
```

This follows by linearizing flat-interface Snell refraction: prism `i` adds
air slope `(n-1)*delta*sin(2*pi*N_i/20)`; downstream air and glass distances
give the positive lever `L_i`. Each sine is positive for the specified
speeds. Hence the first positive-time Y output is nonzero for sufficiently
small positive `delta`, and both underlying traces are nonconstant.

The conclusion is about the positive-noise worst case. It does **not** prove
noiseless ambiguity when all wedges are strictly positive. It supplies no
evaluated numerical cutoff `delta(eta)`, and it does not assert that a positive
wedge floor by itself suffices for global recovery. A useful positive theorem
must quantitatively exclude this weak-excitation limit, while also addressing
other ambiguous branches and native conditioning. The separate coupled-vector
centered-gauge result is not used or transferred into this proof.
