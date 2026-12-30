# Blind synthetic point sets

The [generator](trials.py) uses the December three-element coupled Snell model. The design and seeds were fixed before scoring any solver. Every cloud has 2,304 shuffled coordinate pairs and the same Euclidean Hausdorff allowance of **0.10 mm**. Positions have a known screen origin and millimetre scale. Each cloud covers one complete periodic scan. These are synthetic traces. The exercise does not establish performance on arbitrary photographs, partial arcs or unknown optics outside this family.

## Blind protocol

1. Generate the 12 regular cases with `cases()`. Keep the four `controls()` separate.
2. Pass only the second and third tuple elements to the solver, the unordered position array and the tolerance. The neutral ID belongs in the score sheet. Withhold the final dictionary containing count, turns, hardware, period and noise details. No times, traversal order or angle labels are part of the input.
3. Freeze predictions and proposed hardware before comparing them with the hidden records. Evaluate geometric reproduction, proved minimum count and agreement with the generating count separately. A plausible scanner with three wedges does not exclude one with two.
4. Include all cases, even if the search stops without a decision. Retuning after viewing the hidden records turns the collection into development data.

## Construction

The random stream uses NumPy's default generator, seed 2026122259. Each of the three counts occurs four times. A count means the number of optically active wedges. Each active element has index 1.5. Trailing unused slots contain air with zero slope and rate. Launch is centered and normal. The screen distance is 45 mm, each gap is 4 mm and each nominal slot thickness is 3 mm.

For each count, sample up to four distinct subsets of turn magnitudes from 1 through 5 with collective greatest common divisor one. Randomly assign them to slots. A single active wedge always makes one complete revolution. For counts two and three, one profile uses a common rotation direction and the other three each reverse one randomly chosen motor. The common period is 8 seconds. Tangents are independent grid draws from 0.0350 through 0.1150 in increments of 0.0001. Initial phases are independent draws in turns from −0.5 through 0.49999 in increments of 0.00001. A final random permutation mixes the regular profiles.

Each count has one realization at each of four sampling settings. Jitter is independent and uniform on a grid of 0.0001 sampling intervals, except that the first point is pinned to the start of the period. Noise is uniform in a disk. The table gives the maximum absolute jitter and disk radius. All positions are rounded to 0.0001 mm, then shuffled. The endpoint at one period is omitted. Rounding produces one coincident pair across the regular suite, which is harmless for a set distance.

| Sampling level | Jitter in intervals | Noise radius |
|---|---:|---:|
| 0 | 0 | 0 µm |
| 1 | 0.06 | 2.5 µm |
| 2 | 0.10 | 5 µm |
| 3 | 0.12 | 8 µm |

The controls include two co-rotating circles formed with different numbers of active wedges, a triple with a reflection axis and a triple with a weak final wedge. A circle can result from any rigidly co-rotating assembly with centered normal illumination. Reflection symmetry alone cannot prove that only two wedges were used. At positive tolerance a very weak contribution can be hidden.

## Verification of the data

Generation traces 3D unit rays, intersects them with rotating planes and conserves tangential momentum through the interfaces. It is independent of the proposal code. The largest observed discrepancy against the December forward routine across all generating samples was below 9 × 10⁻¹⁵ mm per coordinate. This cross-check is numerical.

The separate directed audit uses the hidden ordering, repeats the first point at one period and calls the [continuous interval checker](../geometric_2026_12_22/pathproof.md) with exact rational times and rounded vertices. If the resulting upper bound on deviation from the ordered polygon is E and its longest edge has length L, then every point in the finite set is within E of the curve. Every curve point is within E + L/2 of the set, since every point of a segment is at most half an edge length from the closer endpoint. This proves both directions despite the finite sampling. The audit also checks continuous physical traversal. All 16 passed with E + L/2 at most **0.050428 mm**. The audit validates the construction. It gives the fitter no correspondences.

Run from the repository root with NumPy installed.

~~~powershell
python -B -m research.full18.blind_shape_2026_12_22.trials
~~~

For reproducibility, the SHA-256 digests below concatenate the clouds in generator order, rounding each coordinate times 10,000 to a little-endian signed 64-bit integer and storing the pairs in row-major order. Checked using NumPy 1.26.4.

| Group | SHA-256 |
|---|---|
| Regular | `61b8caa52848ef0d74550a4e23f5a23a0554f0bae9dcad315888df72dcbddab7` |
| Controls | `678fb5f480540d20dffc7c617ba4cf241c09e232d26310f3fed139ba67979ea9` |
