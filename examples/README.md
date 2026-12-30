# Examples

## Three scans with known answers

| File | What it is |
|---|---|
| `exact.csv` | 200 spots of one setup, to machine precision |
| `noisy.csv` | The same spots rounded to 0.0003 and moved by up to five steps, so every coordinate is within 0.00165 |
| `noisy_tilted_laser.csv` | The same prisms with the laser tilted by 10 degrees and moved off the axis, same kind of errors |
| `truth.json` | The setups that drew them |

```sh
python -m risley examples/exact.csv
python -m risley examples/noisy.csv --tolerance 0.00165 --ranges
python -m risley examples/noisy_tilted_laser.csv --tolerance 0.00165 --ranges
```

Lengths are in prism thicknesses. There is one spot per exposure. `python -m examples.make_examples` writes the files again.

## Two yes-or-no questions

`decision/` holds two inputs of an older solver that answers a different question: can any scanner of a given class pass these spots? Its answers come with receipts that can be checked without trusting the solver, using only the Python standard library.

```sh
python -m risley.decide examples/decision/scan.json --verify examples/decision/witness.json
python -m risley.decide examples/decision/conflict.json --verify examples/decision/exclusion.json
```

The first receipt is a scanner that passes eight ordered positions. The second proves that no scanner passes two observations that demand different positions at the same instant. The inputs use the units of that solver, a thickness of 3.
