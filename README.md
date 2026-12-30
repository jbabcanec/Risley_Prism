# Risley prisms from one screen

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="A laser passes three spinning wedge prisms and hits a screen. Beside it, 200 spots of the pattern the prisms draw." src="docs/images/overview-light.png">
</picture>

A laser passes through three spinning glass wedges and draws a pattern on a screen. This project runs that backwards: from the spots alone it finds the prisms, in the order the beam meets them.

Both faces of every prism may be tilted. That makes 24 unknowns: three speeds, twelve face slopes, three glass indices, the gap, the screen distance and the incoming beam. The only inputs are the spots, one per exposure, measured in prism thicknesses. The three prisms are taken to be equally thick. No other length or time enters, so nothing here depends on the size of a setup.

## Try it

```sh
git clone --depth 1 https://github.com/jbabcanec/Risley_Prism.git
cd Risley_Prism
pip install -r requirements.txt
python -m risley examples/exact.csv
```

The first command fetches the current files only, about 33 MB. The full history is close to 1 GB.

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

Real spots carry errors, and then many setups fit. The answer becomes a range for each number:

```sh
python -m risley examples/noisy.csv --tolerance 0.00165 --ranges
```

| | True value | Setups that fit every spot reach from | to |
|---|---:|---:|---:|
| Speed of prism 1 | 0.065 | 0.0649999 | 0.0650001 |
| Screen distance | 41.667 | 41.363 | 41.929 |
| Gap | 2.667 | 2.528 | 2.847 |
| Glass of prism 1 | 1.475 | 1.450 | 1.550 |
| Glass of prism 3 | 1.500 | 1.476 | 1.532 |

Glass was allowed between 1.45 and 1.55, so this scan says nothing about the glass of the first prism. [How it works](docs/method.md) explains why, and what to change on the bench to see it.

**Your own spots.** One `x,y` per line, in the order of the exposures. For a file in millimeters with 3 mm prisms and 20 exposures per second:

```sh
python -m risley spots.csv --thickness 3 --rate 20 --tolerance 0.005 --ranges
```

## What is proved

| Three prisms | Exact spots | Do they determine the setup? |
|---|---|---|
| Any wedges, both faces tilted (24 unknowns) | 23, at consecutive exposures | Yes, for almost every setup |
| First faces square to the axis (18 unknowns) | 17, at consecutive exposures | Yes, for almost every setup |
| First faces square to the axis (18 unknowns) | 10, at suitably chosen times | Yes, for almost every setup. No smaller number works |
| First faces square to the axis (18 unknowns) | 9, at any times | No. Some patterns are drawn by two different setups |

The first line has a written proof that will appear with the paper. The other three are checked by the [Lean](https://lean-lang.org) proof assistant, and the proofs are in this repository. At consecutive exposures no prism may turn half a turn or more from one exposure to the next.

"Almost every" has an exact meaning: the setups left out form a set of lower dimension, like a line on a sheet of paper. A beam that runs exactly along the rotation axis is one of them. The [guide to the proofs](proofs/) gives the exact conditions and shows how to check them.

## Limits

- The solver has been tested on a few setups, not on a large random set.
- It starts from the three largest circles in the pattern. A prism so weak that its circle is smaller than the fine structure made by the other two is misread.
- Both ends of every range are proved to fit. That no setup lies outside a range is not proved.
- The theorems are about exact spots. With errors, the ranges say what a scan fixes.

## What is here

| Folder | Contents |
|---|---|
| [risley](risley/) | The solver, the ray trace, the ranges and the exact check |
| [examples](examples/) | Three scans with known answers, and two yes-or-no questions with receipts |
| [docs](docs/) | [Model](docs/model.md), [method](docs/method.md), [evidence](docs/evidence.md), [history](docs/history.md) |
| [proofs](proofs/) | The Lean theorems and how to check them |
| [tests](tests/) | `python -m unittest` takes a few seconds |
| [studies](studies/) | The research archive behind the proofs, kept as it was |

J. Babcanec (Benedict College) and B. Campbell (Robert Morris University). Questions and corrections are welcome as [issues](https://github.com/jbabcanec/Risley_Prism/issues).
