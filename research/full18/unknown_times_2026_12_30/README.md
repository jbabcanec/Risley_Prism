# Spots without times

**December 30, 2026.** What do exact spots determine when nobody knows when they were made or in which order?

**Result.** For three prisms with two tilted faces each, 23 spots determine almost every setup, for almost every choice of the moments. Only the speed and the direction of the clock stay unknown. 21 spots are not enough. Whether 22 are is open. [Statements and proof](unknown_times.md).

The proof is written. It has not been checked in Lean or by anyone outside the project. It is about exact spots, gives no error bound and gives no method for finding the setup.

| Check | Command | Log |
|---|---|---|
| The spot moves in two independent directions at the reference setup | `python -B check_times.py spot` | [check_spot.log](check_spot.log) |
| Rank 45 = 22 + 23 for 23 unequal times | `python -B check_times.py 23` | [check_rank23.log](check_rank23.log) |
| Rank 44 = 22 + 22 for 22 unequal times | `python -B check_times.py 22` | [check_rank22.log](check_rank22.log) |

All three use interval arithmetic at 300 bits. The proof needs only the first. The other two test what it predicts.
