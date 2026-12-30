# Risley prism inversion

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="A laser passes three spinning wedge prisms and hits a screen. Beside it, 200 spots of the pattern the prisms draw." src="docs/images/overview-light.png">
</picture>

A laser passes through three spinning glass wedges and draws a pattern on a screen. This project runs that backwards: from the spots alone it finds the prisms, in the order the beam meets them.

**The paper:** [Unique identification of three-element Risley prism scanners from a single untimed scan](manuscript/edition_2026_12_29/main.pdf), by J. Babcanec (Benedict College), B. Campbell (Robert Morris University) and E. Latash (Georgia State University). Draft of December 30, 2026, 59 pages, with the [full proofs](manuscript/edition_2026_12_29/supplement.pdf) on 30 more. Not yet submitted and not peer reviewed. [Abstract and citation](manuscript/README.md).

Both faces of every prism may be tilted. That makes 24 unknowns: three speeds, twelve face slopes, three glass indices, the gap, the screen distance and the incoming beam. The only inputs are the spots, one per exposure, measured in prism thicknesses. The three prisms are taken to be equally thick. No other length or time enters, so nothing here depends on the size of a setup.

## What is here

| Folder | Contents |
|---|---|
| [manuscript](manuscript/) | The paper: PDF, proofs, LaTeX source, figures and the edition of December 25 |
| [research](research/full18/) | The current work: [solver](research/full18/solver24_2026_12_30/), [proofs](docs/proofs.md) and one dated folder per study |
| [docs](docs/) | [Model](docs/model.md), [method](docs/method.md), [proofs](docs/proofs.md), [timeline](docs/timeline.md) and the collected notes |
| [risley_lattice](risley_lattice/) | The arithmetic package that several studies use |
| [tools](tools/) | The review command |
| [archive](archive/) | Earlier models, experiments and galleries |
| [review](review/) | How to check the paper |

[Research diary](DIARY.md) · [What is not on GitHub](LOCAL_ONLY.md)

## Try it

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/jbabcanec/Risley_Prism.git
cd Risley_Prism
git sparse-checkout set research/full18/solver24_2026_12_30
cd research/full18/solver24_2026_12_30
pip install -r requirements.txt
python -m risley examples/exact.csv
```

These commands fetch the solver only. The whole repository is about 1 GB.

All 24 numbers come back in about a second. A separate interval calculation then proves that the setup it found redraws every spot.

```text
200 spots, 17 steps
  in beam order                   prism 1     prism 2     prism 3
  speed (turns per exposure)    0.0650000  -0.0950000   0.0350000
  wedge (degrees)                 10.7798     11.0059      9.6399
  entrance tilt (degrees)          2.3084      1.9210      1.8337
  exit tilt (degrees)             12.4105      9.2460     10.0681
  glass index                    1.475000    1.525000    1.500000
  screen 41.6667, gap 2.66667, beam slope (0.0175, -0.0262), beam position (0.666667, -1)
  RMS misfit 3.05e-15. The other five prism orders stop at 0.0204 or more.
  exact check: every coordinate within 1.1e-13
```

Real spots carry errors, and then many setups fit. The answer becomes a range for each number. The [solver guide](research/full18/solver24_2026_12_30/) shows how, and how to use your own spots.

## What is proved

| Three prisms | Exact spots | Do they determine the setup? |
|---|---|---|
| Any wedges, both faces tilted (24 unknowns) | 23, at consecutive exposures | Yes, for almost every setup |
| Any wedges, both faces tilted (24 unknowns) | 23, at unknown times and in unknown order | Yes, for almost every setup and choice of times. Only the zero, speed and direction of the clock stay unknown |
| First faces square to the axis (18 unknowns) | 17, at consecutive exposures | Yes, for almost every setup |
| First faces square to the axis (18 unknowns) | 10, at suitably chosen times | Yes, for almost every setup. No smaller number works |
| First faces square to the axis (18 unknowns) | 9, at any times | No. Some patterns are drawn by two different setups |

The first two lines have written proofs ([consecutive exposures](research/full18/audit_2026_12_29/general_wedge_proof.md), [unknown times](research/full18/unknown_times_2026_12_30/unknown_times.md)) whose computed steps are certified by interval arithmetic. The other three are checked by the [Lean](https://lean-lang.org) proof assistant. At consecutive exposures no prism may turn half a turn or more from one exposure to the next.

"Almost every" has an exact meaning: the setups left out form a set of lower dimension, like a line on a sheet of paper, or a countable collection of such sets. A beam that runs exactly along the rotation axis is one of them. The [guide to the proofs](docs/proofs.md) gives the exact conditions and shows how to check them.

## Limits

- The solver needs the spots in order and equally spaced in time. The theorem for unknown times comes without a solver.
- The solver has been tested on a few setups, not on a large random set.
- It starts from the three largest circles in the pattern. A prism so weak that its circle is smaller than the fine structure made by the other two is misread.
- Both ends of every range are proved to fit. That no setup lies outside a range is not proved.
- The theorems are about exact spots. With errors, the ranges say what a scan fixes.

Questions and corrections are welcome as [issues](https://github.com/jbabcanec/Risley_Prism/issues).
