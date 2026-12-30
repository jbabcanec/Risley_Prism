# What isolated spot samples can and cannot mean

The original [November realistic trials](../../realistic_batch_2026_11_24/README.md) asked whether the machine passed within 10 µm of each simulated observation in each coordinate at its specified time. Each of the 120 usable cases had a verified solution. The [blind drawing solver](../../blind_shape_2026_12_22/README.md) asks whether the whole continuous motion lies close to the supplied locations and conversely. That new requirement makes the sparse samples themselves an impossible drawing target at the same numeric tolerance.

## A preflight check

Let \(P\) be a finite nonempty point set, \(e>0\) an allowance and \(G\) the graph on \(P\) in which two vertices are adjacent if their distance is at most \(2e\). Work in either Euclidean distance or the maximum absolute coordinate norm. There exists an arbitrary continuous scan whose symmetric Hausdorff distance to \(P\) is at most \(e\) **if and only if \(G\) is connected**. This statement imposes no optics, travel, or speed constraints.

The scan must lie inside the union of closed radius-\(e\) balls and must intersect each ball. Balls belonging to separate graph components are disjoint. Unions corresponding to different components are compact and disjoint, so no connected image can meet both while remaining in the union. Conversely, for a connected graph, traverse a spanning tree out and back, linearly interpolating along edges. Every segment lies in the two endpoint balls, since its length is at most \(2e\). This walk is closed and visits every point. Passing the graph test still leaves all optical constraints to check.

[sparse.py](sparse.py) hashes the points into square cells of width \(2e\), inspects each cell and its eight neighbors, and unions matching pairs with exact rational comparisons. It retains tangencies. Time depends on the number of nearby pairs and is quadratic in the densest case. Auxiliary space is linear. The connected-component test is an independent preflight, performed in place of searching for a physically impossible scan.

## Reproduction and limits

The November scripts used temporary workpieces. The study regenerated each input with the original seeds and original generators, checked metadata against the November results and stored a digest of each sorted observation list. It used tier 1 and tier 2b, 30 pairs and 30 triples in each. All 60 rejected tier 2 draws from the old phase-range mismatch were omitted since they produced no observations. No transmission of settings or time data is needed to run the graph test.

Across **26,614** simulated positions in 120 clouds, the Euclidean graph had 26,603 total components and the coordinate graph 26,602. The fewest components in any scan was 145, for either metric. Thus **120/120** sparse clouds rule out every continuous drawing at 10 µm in each metric. Sparser samples need interpolation, an acquisition model, or a wider drawing allowance. This result places no additional restriction on the original timing-only fit or on any between-sample beam path left unspecified.

[Saved counts and input digests](sparse_results.json) · [Boundary tests](test_sparse.py)

~~~powershell
python -B -m research.full18.realistic_shape_2026_12_22.stock.sparse
python -B -m unittest research.full18.realistic_shape_2026_12_22.stock.test_sparse -q
~~~
