# Research archive

The studies behind the results, kept with their original names and paths because the proof logs and hashes refer to them. Dates in the folder names say when a study was done. Older studies contain superseded attempts. To use the project, start at the [front page](../README.md) instead.

Commands in these notes assume that this folder is the working directory. Many studies count lengths in units where a prism is 3 thick and take 20 exposures per second.

| Start here | Contents |
|---|---|
| [Exposure counts](research/full18/finite_2026_12_24/README.md) | The Lean proofs for 17, 10 and 9 exposures |
| [Yes-or-no solver](research/full18/realizability_2026_12_22/engine/README.md) | A scanner that passes given spots, or a certificate that none does |
| [Published drawings](research/full18/end_to_end_2026_12_23/README.md) | Twelve drawings from the literature and the wedges that redraw them |
| [Measured scans](research/full18/guarantee_2026_11_30/real_scans/README.md) | The four Thorlabs patterns |
| [All setups that fit](research/full18/REPORT.md) | The October report: an exact description, in principle |
| [December studies](research/full18/DECEMBER.md) | Index of the later work |

`risley_lattice/` and `reverse_problem_v2/` belong to an earlier model that treats the two axes separately. Its results do not carry over to the present model. [SOURCE_SNAPSHOT.json](research/full18/SOURCE_SNAPSHOT.json) lists the hashes of the 964 oldest files.

The notes are kept word for word, so some link to files that are not here:

- Large outputs, listed in [LOCAL_OUTPUTS.tsv](research/full18/LOCAL_OUTPUTS.tsv).
- Nine files in `realistic_shape_2026_12_22` that copy figures from a [2013 SPIE paper](https://doi.org/10.1117/12.2020386) and a Thorlabs application note: `external/S1.png` to `S4.png`, `profile_data/panel1.png` to `panel4.png` and `Field_Tests.html`. The scripts `external/panels.py` and `profile.py` make the panels again from your own copies. `tools/prepare_scan_bundle.py` needs them.

The masks `external/D1.png` to `D4.png` come from [Duma and Dimb (2021)](https://doi.org/10.3390/app11188451), an open access paper under CC BY 4.0.
