# Method of the solver

A scan does not show the 24 numbers of a setup one by one. It shows certain combinations of them. Some move the spots a lot and some hardly at all. The solver takes these combinations as its unknowns and reads the ones with the largest effect first.

## Three layers

One spinning wedge draws a circle. Three wedges draw three circles added together, plus fine structure, because each prism receives a beam the earlier ones have already bent. Taking the pattern apart into its frequencies shows both. This is the scan in [examples/exact.csv](../research/full24/solver24_2026_12_30/examples/exact.csv):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/layers-dark.png">
  <img alt="Sizes of the lines of the example scan on a logarithmic scale. Three lines are near 4 thicknesses, about twenty lie between 0.005 and 0.06, and the rest are below the measurement errors." src="images/layers-light.png">
</picture>

| Layer | What it carries | Numbers |
|---|---|---:|
| Three circles and the center | the speeds, how hard and in which direction each prism bends the beam, the center | 11 |
| Fine structure | how each wedge is shared between its two faces, the screen distance, the gap, the beam position | 10 |
| Tiny changes of the fine structure | the three glass indices | 3 |

## Sensitivity to the glass index

Write $\omega$ for the wedge of a prism (exit slope minus entrance slope), $\alpha$ for its entrance slope and $n$ for its index. Expanding Snell's law to third order in the slopes, a prism enters the pattern through

```math
q=(n-1)\,\omega ,\qquad \kappa=\omega+\Bigl(1+\frac1n\Bigr)\alpha ,
```

and through $1/n$, but only in terms that are multiplied by the direction the beam has when it reaches that prism. The bend $q$ sets the circle and the shape $\kappa$ sets the fine structure. If the beam arrives nearly along the axis, the terms with $1/n$ are tiny. The [derivation](../research/full24/optics_paper_2026_12_30/third_order.md) lists every term.

So more glass with less wedge draws almost the same pattern. In the example scan each glass can be set to 1.45 or to 1.55, in any combination, and the other 21 numbers can be adjusted until no coordinate is off by more than 0.0013 thicknesses. The errors in `noisy.csv` are larger than that.

**What to do on a bench.** Send the laser in at an angle and off the axis. The error of the first index is roughly inversely proportional to the tilt of the beam, to its distance from the axis at the first prism and to the bend of that prism. [examples/noisy_tilted_laser.csv](../research/full24/solver24_2026_12_30/examples/noisy_tilted_laser.csv) is the same three prisms with the same errors and the laser tilted by 10 degrees and moved off the axis by 8/3 thicknesses:

| Glass | True value | Laser near the axis | Laser tilted |
|---|---:|---:|---:|
| Prism 1 | 1.475 | 1.450 to 1.550 | 1.450 to 1.499 |
| Prism 2 | 1.525 | 1.477 to 1.550 | 1.518 to 1.534 |
| Prism 3 | 1.500 | 1.476 to 1.532 | 1.488 to 1.508 |

## Order of the prisms

Take prism $i$ before prism $j$, with speeds $N_i$ and $N_j$. The line at frequency $2N_i-N_j$ comes from the two bends and the distances and hardly depends on how the prisms are shaped. The line at $2N_j-N_i$ also contains the shape of the later prism. The two are built differently, so the order can be told. The solver simply tries all six orders. In the example the five wrong ones stop at a misfit of 0.02 thicknesses or more, and the right one goes to zero.

## Steps of the solver

1. Read the three circles from the spectrum: 11 numbers.
2. For each of the six orders, start from those circles with symmetric prisms, the glass at 1.5 and the screen far away. Improve the 11 numbers, then 21, by Newton steps on the exact ray trace.
3. Keep the order that fits best.
4. Release the glass and continue on all 24.

Each step solves one linear least-squares problem, the way a calculator finds a square root by repeated correction. There are no random starts. The choice of unknowns is what makes this short. A standard least-squares fit in the slopes and indices themselves needed 150 to 400 steps on this example, because changing the glass alone breaks the circles at once.

## Spots with errors

If every coordinate is known to within a tolerance, the answer is the whole set of setups that stay within it. [`risley/ranges.py`](../research/full24/solver24_2026_12_30/risley/ranges.py) walks to both ends of that set for each number, one linear program per step. Each end is an explicit setup, and [`risley/check.py`](../research/full24/solver24_2026_12_30/risley/check.py) proves with interval arithmetic that it fits. The true range is therefore at least as wide as the one printed. That it is not wider is not proved.
