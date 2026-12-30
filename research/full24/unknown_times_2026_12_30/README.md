# Identification without exposure times

**December 30, 2026.** What do exact spots determine when their times and their order are unknown?

**Result.** For three prisms with two tilted faces each, 23 spots determine almost every setup, for almost every choice of the times, up to an affine change of time: the origin, the unit and the direction of time remain undetermined. 21 spots are not sufficient. The case of 22 is open. [Statements and proof](unknown_times.md). The [paper](../../../manuscript/edition_2026_12_30/README.md) reports it in Section 8. In the [edition of December 29](../../../manuscript/edition_2026_12_29/README.md) it is Theorem 2.

This is a written proof. It has not been checked in Lean or by anyone outside the project. It concerns exact spots, includes no error bound and is not constructive.

| Check | Command | Log |
|---|---|---|
| The spot moves in two independent directions at the reference setup | `python -B check_times.py spot` | [check_spot.log](check_spot.log) |
| Rank 45 = 22 + 23 for 23 unequal times | `python -B check_times.py 23` | [check_rank23.log](check_rank23.log) |
| Rank 44 = 22 + 22 for 22 unequal times | `python -B check_times.py 22` | [check_rank22.log](check_rank22.log) |

All three use interval arithmetic at 300 bits. The proof uses only the first. The other two test its predictions.
