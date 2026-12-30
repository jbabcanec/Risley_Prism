# Fixed test for the proof search

Set on December 3, 2026, before any search code was written. It does not change.

## The scan

The Thorlabs limacon scan, `guarantee_2026_11_30/real_scans/thorlabs_fig10_limacon_1_2.csv`,
rows 16 to 143: 128 measured spots. Row k is taken at time 0.05 (k - 16) s. The rows are evenly
spaced but the bench clock is not printed; any other even clock gives the same answer with the
speeds scaled.

## The model

Three elements, 3 mm thick, flat face first, tilted face second, source 6 mm before the first
face, equal gaps (the tracer of `practical_2026_11_18/timed_trace.py`).

## The ranges: all 18 numbers unknown

| Number | Range |
|---|---|
| speed of each element | at most 3.5 turns per second either way on this clock (63 degrees per row) |
| wedge angle of each element | 0 to 18 degrees, any orientation |
| start angle of each element | any |
| index of each element | 1.0 to 1.55 |
| screen distance | 20 to 200 mm |
| gap | 0.5 to 15 mm |
| beam tilt | up to 2 degrees in x and in y |
| beam offset | up to 5 mm in x and in y |

## What counts

The search has to end with one of two things:

1. a setting inside the ranges whose spots are within 50 µm of every coordinate of every measured
   spot, checked by the exact outward-rounded tracer; or
2. a proof that no setting inside the ranges does that, from worst-case bounds only.

Either one closes the target. Anything else is "still open", reported with the measured reason.

## Rules for the work

* One job at a time, at most 4 threads, low priority.
* No batches of random setups, no success counts.
* First checkpoint before any long run: do the boxes of the search actually shrink? If they do
  not, stop and report why.
