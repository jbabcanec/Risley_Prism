> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/pointwise_partial_upper_README.md)

# Output-conditioned optical derivative caps

These results concern the independent-axis scalar optical model on the complete original native hardware prior. They do not concern the coupled full-vector model. The input is the frozen 200-position record at ideal times `k/20`, with its exact stored error allowance. No truth or numerical recovery candidate enters a bound.

Let `R = max_k |observed_X[k]| + eta`. For **every physical scalar optical state** with `|output| <= R`, the new proofs bound derivatives with respect to projected face **sine**, not native angle:

| Physical prism | Upper cap | Authoritative certificate | Exact terminal leaves |
|---|---:|---|---:|
| Second | 1024 | `second_pointwise_partial_upper_checkpoint_03.json` | 33,909 |
| Third | 1024 | `third_pointwise_partial_upper_certificate.json` | 360 |

The second file retains its checkpoint filename but has `COMPLETE_POINTWISE_PARTIAL_UPPER` status, an empty pending list, and a full arithmetic replay. The two earlier second-face checkpoints are incomplete and cannot authorize a bound. The independent first-face cap 4096 is recorded under `../ibex/first_face_upper4096/`.

`pointwise_partial_upper_certificate.verify(record, certificate)` is the complete-only replay API. It verifies the exact original native prior, observation binding, source hashes, closed partition, every terminal arithmetic enclosure, and conclusion flags. `audit` can inspect incomplete checkpoints and is not a positive-proof predicate.

The generic strip is justified afresh by output contradiction thresholds, which force the second and third normalized exit roots above `1/6` and `2/5`. The resulting outgoing horizontal caps are `4/5`, `24/25`, `15/16`. This is a pointwise implication for any scalar state in the strip; it does not assume an arbitrary interpolation between record samples stays physical.

The derivative calculation uses the existing exact air-component chart. Remaining geometry is affine. For any chosen rational multiplier `lambda`, the proof encloses

`derivative <= |lambda| R + sup_original_geometry(derivative - lambda * output)`.

Shared factors are cancelled algebraically before interval evaluation. Multiplier selection changes tightness only; every selected multiplier is checked with exact outward dyadic arithmetic. A failed bound leaves the cell pending.

The optional coarse second-face certificate `second_partial_upper_2048_certificate.json` is also complete (4,127 exact leaves). Its separate fixed-target verifier is `second_partial_upper_coarse_certificate.verify`; it preserves the frozen 1024 sources. The stronger 1024 result is available, so the coarse result is not needed for the current composition.

The caps alone are not sample-difference exclusions. `directed_output_magnitude.py` separately composes them with the complete positivity/order theorem and a descending-path continuation argument. `directed_rotor_magnitude.py` then verifies exact trigonometric cell contradictions only after that authoritative composition succeeds.

`secant_magnitude_selected_cells.json` is a scheduling artifact only. It contains 1,200 rows but 1,198 distinct native cells: row 784 repeats 132, and row 1137 repeats 869. Exact conditional replay found 979 positive rows, corresponding to 978 distinct native cells. These are selected first-pair collision families, so the success fraction must not be extrapolated to all surviving cells. Every unselected or unproved cell remains unresolved. Global recovery is not established by these artifacts.

`grow_magnitude_regions.py` expands 32 separated positive seeds on the exact 0.01 speed grid, retaining one fixed observation-pair witness per region. All 728 attempted expansions were independently replayed by `check_grown_magnitude_regions.py`. The final rectangles cover 62,274 distinct grid/sign cells, including 2,134 distinct zero bits of the original retained cube; 60,140 were already excluded. This count uses the exact union, not a sum of overlapping rectangle sizes. The saved growth artifact remains conditional until the authoritative directed-magnitude composition is applied. The numerical recovery candidate and truth are not read.
