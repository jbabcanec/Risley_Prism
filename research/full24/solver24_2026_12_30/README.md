# Solver for three general wedges

Finds all 24 numbers of three rotating wedge prisms from the spots they draw. Run everything from this folder.

```sh
pip install -r requirements.txt
python -m risley examples/exact.csv
```

[How it works](../../../docs/method.md) · [The optical model](../../../docs/model.md) · [The study behind it](../direct24_2026_12_30/README.md)

## Spots with errors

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

Glass was allowed between 1.45 and 1.55, so this scan says nothing about the glass of the first prism. [How it works](../../../docs/method.md) explains why, and what to change on the bench to see it.

## What the values can be

The solver sets no limit on any of the 24 values, except that it reads the speeds below half a turn per exposure. That is half the frame rate, so 500 Hz with 1000 frames per second. It starts from glass 1.5, a gap of 2.8 and a screen 67 thicknesses away, and it may not arrive at values far from these. In the [study behind it](../direct24_2026_12_30/README.md) it has been run for these values:

| Value | Run so far |
|---|---|
| Speed | -0.32 to 0.455 turns per exposure |
| Tilt of a face | up to 17 degrees |
| Glass index | 1.46 to 1.54 |
| Gap | 1 to 2.7 thicknesses |
| Screen distance | 42 to 62 thicknesses |
| Laser | tilted by up to 10 degrees, up to 2.7 thicknesses off the axis |

The [proof](../../../docs/proofs.md) that the spots determine the setup has no upper limit on any value.

## Your own spots

One `x,y` per line, in the order of the exposures. Lengths are in prism thicknesses. For a file in millimeters with 3 mm prisms and 20 exposures per second:

```sh
python -m risley spots.csv --thickness 3 --rate 20 --tolerance 0.005 --ranges
```

## Files

| File | What it is |
|---|---|
| `risley/model.py` | The ray trace through six faces |
| `risley/solve.py` | The solver |
| `risley/ranges.py` | How far each number can go within a tolerance |
| `risley/check.py` | The interval calculation that proves a fit |
| `examples/exact.csv` | 200 spots of one setup, to machine precision |
| `examples/noisy.csv` | The same spots rounded to 0.0003 and moved by up to five steps, so every coordinate is within 0.00165 |
| `examples/noisy_tilted_laser.csv` | The same prisms with the laser tilted by 10 degrees and moved off the axis, same kind of errors |
| `examples/truth.json` | The setups that drew them |
| `tests/` | `python -m unittest` takes a few seconds |

`python -m examples.make_examples` writes the example files again.
