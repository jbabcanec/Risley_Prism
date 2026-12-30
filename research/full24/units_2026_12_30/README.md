# The manuscript in pure numbers

**December 30, 2026.**

The optical model has no built-in length and no built-in time. Multiplying every length by one factor multiplies every spot by it and changes no ray direction and no ray test. Speeds enter only through the angle a rotor turns between exposures. So the manuscript now measures lengths in prism thicknesses and time in exposures, and every condition is a pure number. Distances on published scans are shares of the outer radius of the scan. This folder holds the calculations behind that change.

The numbers of theorems, sections, tables and figures on this page are those of the [edition of December 29](../../../manuscript/edition_2026_12_29/README.md). In the [paper of December 30](../../../manuscript/edition_2026_12_30/README.md) Theorem 1 of this page is the part of Theorem 2 on three prisms, Theorem 2 is in Section 8, and Theorem 4 is not there.

| File | What it does |
|---|---|
| [certificates.py](certificates.py) | The two interval certificates of Theorem 1, which Theorem 2 uses as well, at the reference setup written in thicknesses and exposures. It runs the code of the audit folder on the new numbers. Logs `certificate_rank.log`, `certificate_generic.log`. Both pass, and a second run of each was identical |
| [sensitivity.py](sensitivity.py) | Section 7: singular values, response of each unknown, index shifts of Table 7, the 141 angles of Figure 8. Logs `sensitivity24.log`, `sensitivity18.log`, data `figure8.json` |
| [convert_results.py](convert_results.py) | Sections 5, 6 and 7.5 from the stored results. No run is repeated. Logs `convert_experiment.log`, `convert_scans.log`, data `drawing_percent.json`, `thorlabs_radius.json` |
| [small_checks.py](small_checks.py) | Scale invariance of the model at three thicknesses and frame rates (agreement to 1e-39), rank for rates 1/5, 2/5, -1/5 (13 of 24), the 282 matrices of Figure 8 against an independent ray trace (8e-15), the numbers of Figure 9. Log `small_checks.log` |

The figures and plates are drawn by `make_figures.py` and `relabel_plates.py` in the folder of the [December 29 edition](../../../manuscript/edition_2026_12_29/README.md).

## Consequences of the change of units

1. **Theorem 4 needs no length box.** (It was Theorem 3 until the theorem without times became Theorem 2 later the same day.) The formal versions of parts (b) and (d) are stated for bounded lengths. For (b) that only makes the statement stronger. For (d) the written argument of Appendix A.6 bounds only the rates and the times, because only they enter through sine and cosine. Lengths, slopes and indices enter algebraically. The manuscript now states Theorem 4 without a length bound and says in the verification scope that Lean checks (b) and (d) inside the box.
2. **A smallest singular value depends on units, the response of one unknown does not.** The old Section 7.2 weighted 1 Hz, 1 degree, 0.01 of index and 1 mm equally. Another choice changes the singular values and the weakest direction. The response of a single unknown with all others free does not depend on the units of the others. So the uncertainty of the glass is now stated through that response: an RMS misfit eps leaves the first index free by about 1600 eps, the second by 320 eps and the third by 180 eps.

## Conversion of the earlier numbers

The runs used a thickness of 3 mm and 20 exposures per second. Divide lengths by 3 (micrometres by 3000) and speeds by 20. The reference setup has gap 8/3, screen distance 125/3, offset (2/3, -1), reference distance 2 and rates 0.065, -0.095, 0.035.
