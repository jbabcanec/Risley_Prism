# full18: first faces square to the axis, 18 unknowns

**Closed on December 30, 2026.** In these studies the first face of every prism is square to the axis, which leaves 18 unknowns. The current work is [research/full24](../../research/full24/README.md), where both faces of every prism may be tilted.

The [current paper](../../manuscript/README.md) does not use this case. The [edition of December 29](../../manuscript/edition_2026_12_29/README.md) contains these results:

| Result | Study |
|---|---|
| Theorems 3 and 4, checked by Lean | [Timing theorems](research/full18/finite_2026_12_24/README.md) |
| Two wedges redraw twelve published drawings | [Drawings](research/full18/end_to_end_2026_12_23/README.md) |
| The shared fit to four Thorlabs scans | [Geometric inverse](research/full18/geometric_inverse_2026_12_22/README.md) |
| The earlier blind search, 199 of 200 records | [Blind recovery](research/full18/blind_full_prior_2026_12_01/README.md) |

[Guide](research/full18/README.md) · [December index](research/full18/DECEMBER.md) · [Report of October 3](research/full18/REPORT.md) · [Arithmetic package](risley_lattice/README.md)

## Running a study

Start every command from this folder. Where a guide says "repository root", it means this folder.

```sh
cd archive/full18
python -B research/full18/finite_2026_12_24/verify_finite.py
```

`research/full18/` and `risley_lattice/` were at the top of the repository until December 30. The saved verification records name files by these paths, so the paths stay as they are in here. `reverse_problem_v2/core.py` is a copy of the [first ray tracer](../independent-axis/reverse_problem_v2/core.py), which the package loads.
