# How close can a constant-rate scanner get?

For a nonempty finite unordered point set in mm, this solver bounds the **infimum** of symmetric Euclidean Hausdorff error over the [December optical prior](../../proof_search_2026_12_03/TARGET.md). The comparison includes every instant of the transmitted continuous path and every target point. One translation registers the image. Up to one, two or three active wedges can run at arbitrary allowed constant signed rates for any finite duration. A stationary tilted wedge counts as active. This assumes a calibrated scale and the specified ideal optical model.

Run from the Wedge root with a JSON array of coordinate pairs. Decimal numbers and rational strings are accepted.

~~~powershell
python -B -S -m research.full18.robust_replication_2026_12_23.constant.bracket points.json --gap .05 --at-most 3 --budget 128 --output bounds.json
python -B -S -m research.full18.robust_replication_2026_12_23.constant.bracket points.json --gap .05 --at-most 3 --verify bounds.json
python -B -S -m unittest research.full18.robust_replication_2026_12_23.constant.test_bracket research.full18.robust_replication_2026_12_23.constant.test_count
~~~

The Python entry point is `approximate(points, gap, at_most=3, *, budget=128, seed=None)`. An optional `--seed` supplies a matching [inverse.recover](../../window_inverse_2026_12_22/inverse.py) receipt. Its bounds are replayed before use. A verified moving proposal can give a much tighter starting upper bound.

Every valid receipt proves **lower_mm ≤ best possible error ≤ upper_mm** and carries a scanner with error at most `upper_mm`. The original tolerance for replay of that scanner is `checked_mm`. The verifier checks both final endpoints and recomputes the width and status. Earlier trial history is unnecessary.

| Status | What is established |
|---|---|
| CERTIFIED | The returned scanner is within the requested additive gap of the global infimum for this count cap. |
| PARTIAL | The requested width remains unresolved. The printed interval and scanner are still certified. |

Compare the upper endpoint with the actual engineering tolerance to judge usability. A tight interval can still show a poor fit. This does not identify the original hardware, recover timing or guarantee an exact minimizer.

## Why it closes the gap

Start at zero and a rational outward-rounded radius about the bounding-box center, using the known strict one-wedge [stationary construction](../../window_inverse_2026_12_22/extent.py). For endpoints L and U set d = (U − L)/3. Query the [positive-gap solver](../../window_inverse_2026_12_22/solve.py) at L + d with allowance d. An exclusion at L + d raises L to that value. A witness at or below L + 2d lowers U to its certified error. Either result reduces the width by at least one third, including when the query equals an unattained infimum. A direct physical extent exclusion has the same lower-bound implication.

Unrestricted termination in ideal arithmetic follows from the existing [positive-gap argument](../../window_inverse_2026_12_22/theory.md) and geometric shrinkage. That argument is a research proof, without end-to-end Lean verification. Exhaustive search (`--exhaustive` or `budget=None`) can exceed practical time or memory. The finite budget counts parameter boxes shared across queries. Geometric tests, seed and endpoint replay, and work inside each box incur additional cost. An unresolved query leaves both previous endpoints intact.

## How many active wedges are necessary?

Let m(t) be the smallest feasible count at tolerance t in mm, or infinity when none of one, two or three works. The [count API](count.py) separates a proven minimum from a design requiring up to g extra mm.

~~~python
from research.full18.robust_replication_2026_12_23.constant import count

points = [[-1, 0], [1, 0], ["15/17", "8/17"]]
t, g = ".98", ".05"
result = count.decide(points, t, g, exact=True, budget=128)
assert count.verify(points, t, g, result)
print(result["status"], result["lower_count"], result["upper_count"])
~~~

Every verified result bounds m(t) between `lower_count` and `upper_count`. An infinite upper bound alone leaves feasibility open. The optional `seed` accepts a verified inverse receipt at **the same t**. Zero-box geometric exclusions and stationary constructions run even with no box budget.

| Status | What is established |
|---|---|
| MINIMUM | m(t) equals the reported count. A witness at t and any required exclusions at t agree. |
| NO | m(t) is infinite. Every count through three is excluded at t. |
| GAP | The reported count c satisfies m(t + g) ≤ c ≤ m(t). Its scanner may require more than t. |
| UNKNOWN | Only the displayed count bounds are certified. With no evidence they are 1 through infinity. |

For the first three statuses `guaranteed_count` satisfies m(t + g) ≤ c ≤ m(t), using infinity for NO. The default mode accepts this guarantee. It queries the lowest remaining count cap at (t, g). NO raises the lower bound. YES supplies a design with c at most that cap, proving the inequality. With unlimited boxes every such positive-gap query terminates under the earlier assumptions.

Set `exact=True` to continue after GAP. At a remaining cap k, an outside query (t, d) can exclude all counts through k at t. An inside query (t − d, d), with d reduced to at most t/2, can give a scanner at t. A negative inside result never raises the lower bound. Halve d and repeat until resolved. If the infimum for k is above t, d smaller than the difference forces an outside exclusion. If it is below t, d smaller than the difference forces an inside witness. Thus unrestricted exact mode finishes away from the count-specific infima. At equality it can run indefinitely. The t = 0 case is decided directly by connectedness and the single-spot construction. Under finite budgets the strongest proven bounds and any gap certificate survive an unresolved query.
