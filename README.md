# Risley prism inversion

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.png">
  <img alt="A laser passes three spinning wedge prisms and hits a screen. Beside it, 200 spots of the pattern the prisms draw." src="docs/images/overview-light.png">
</picture>

A laser passes through three spinning glass wedges and draws a pattern on a screen. This project runs that backwards: from the spots alone it finds the prisms, in the order the beam meets them.

**The paper:** [Unique identification of three-element Risley prism scanners from a single timed scan](manuscript/edition_2026_12_30/main.pdf), by J. Babcanec (Benedict College), B. Campbell (Robert Morris University) and E. Latash (Georgia State University). Draft of December 30, 2026, 11 pages, with a [supplement](manuscript/edition_2026_12_30/supplement.pdf) of 33 pages that contains the proofs. Not yet submitted and not peer reviewed. [Abstract and citation](manuscript/README.md).

Both faces of every prism may be tilted. That makes 24 unknowns: three speeds, twelve face slopes, three glass indices, the gap, the screen distance and the incoming beam. The only inputs are the spots and their exposure times, with lengths measured in prism thicknesses. The three prisms are taken to be equally thick. No other length or time enters, so nothing here depends on the size of a setup.

## What is here

| Folder | Contents |
|---|---|
| [manuscript](manuscript/) | The paper: PDF, supplement with the proofs, LaTeX source, figures and the two earlier editions |
| [research](research/full24/) | The current work on all 24 unknowns: [solver](research/full24/solver24_2026_12_30/), [proofs](docs/proofs.md) and one dated folder per study |
| [docs](docs/) | [Model](docs/model.md), [method](docs/method.md), [proofs](docs/proofs.md), [timeline](docs/timeline.md) and the collected notes |
| [tools](tools/) | The review command |
| [archive](archive/) | Closed work: the case of [18 unknowns](archive/full18/), earlier models, experiments and galleries |
| [review](review/) | How to check the paper |

[Research diary](DIARY.md) · [What is not on GitHub](LOCAL_ONLY.md)

## Try it

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/jbabcanec/Risley_Prism.git
cd Risley_Prism
git sparse-checkout set research/full24/solver24_2026_12_30
cd research/full24/solver24_2026_12_30
pip install -r requirements.txt
python -m risley examples/exact.csv
```

These commands fetch the solver only. The whole repository is about 1 GB.

All 24 numbers come back in about a second. A separate interval calculation then proves that the setup it found redraws every spot.

```text
200 spots, 17 steps
  in beam order                   prism 1     prism 2     prism 3
  speed (turns per exposure)    0.0650000  -0.0950000   0.0350000
  wedge (degrees)                 10.7121     11.0614      9.6271
  entrance tilt (degrees)          2.3084      1.9210      1.8337
  exit tilt (degrees)             12.4105      9.2460     10.0681
  glass index                    1.475000    1.525000    1.500000
  screen 41.6667, gap 2.66667, beam slope (0.0175, -0.0262), beam position (0.666667, -1)
  RMS misfit 3.05e-15. The other five prism orders stop at 0.0204 or more.
  exact check: every coordinate within 1.1e-13
```

Real spots carry errors, and then many setups fit. The answer becomes a range for each number. The [solver guide](research/full24/solver24_2026_12_30/) shows how, and how to use your own spots.

## What is proved

The table lists how many exact spots determine almost every setup. No value has an upper limit. The speeds, the tilts of all faces, the distances and the beam can be anything at which the light gets through, and the glass index can be anything above 1.

| | Two wedges, 18 unknowns | Three wedges, 24 unknowns |
|---|---:|---:|
| Not enough, whatever the times | 9 | 12 |
| Enough at suitably chosen times | 10 | 13 |
| Enough at consecutive exposures, with less than half a turn per exposure | 17 | 23 |
| Enough at unknown times and in unknown order, for almost every choice of the times. The zero, speed and direction of the clock stay unknown | not studied | 23 |

"Almost every" has an exact meaning: a setup drawn at random from any continuous distribution is covered with probability one. The setups left out are special. A beam that runs exactly along the rotation axis is one of them.

The proofs are written out in the [supplement](manuscript/edition_2026_12_30/supplement.pdf), and their computed steps are certified by interval arithmetic. They have not been checked by Lean or by anyone outside the project. For three wedges whose first faces are exactly square to the axis the [Lean](https://lean-lang.org) proof assistant has checked that 17 consecutive exposures or 10 chosen times are enough and 9 are not. The [guide to the proofs](docs/proofs.md) gives the exact conditions and shows how to check them.

## What a scan with errors shows

- The speeds, the bending by each prism and the order of the prisms come out well. In a test with 200 simulated scans a slower [blind search](research/full24/recover24_2026_12_29/README.md) found a verified setup for 193, with a median error of 0.06 percent in the bending.
- The wedge angle and the glass index come out poorly, because a scan shows mainly their combined effect. It helps to send the laser in at an angle and off the axis, or to take the index from the glass catalogue.
- The fitted scanners still point correctly, also at prism angles that did not occur in the scan. In that test this held whenever every prism, and every pair relative to each other, had made at least half a turn.
- One model with catalogue prisms and six fitted numbers describes four measured scans of a bench with two prisms. The root-mean-square distance is 0.9 percent of the scan radius.

## Limits

- The solver is for three prisms. It needs the spots in order and equally spaced in time. The theorem for unknown times comes without a solver.
- The solver has been tested on a few setups, not on a large random set. The test with 200 scans used the blind search. Both were run only for glass from 1.45 to 1.55, faces tilted by up to 18 degrees, gaps of 2/3 to 5 thicknesses and screens 17 to 67 thicknesses away.
- It starts from the three largest circles in the pattern. A prism so weak that its circle is smaller than the fine structure made by the other two is misread.
- Both ends of every range are proved to fit. That no setup lies outside a range is not proved.
- The theorems are about exact spots. With errors, the ranges say what a scan fixes.
- We found no measured scan of a scanner with three prisms. The results for three prisms with errors are simulations.

Questions and corrections are welcome as [issues](https://github.com/jbabcanec/Risley_Prism/issues).
