# What was checked, and how to repeat it

Run everything from the repository root.

| Command | What it checks | Time |
|---|---|---|
| `python -m unittest` | The ray trace against a second one written from the textbook form of Snell's law, at three different sizes. The solver on a scan with a known answer. That the true setup lies inside the ranges and that both ends are proved to fit | seconds |
| `python -B tests/check_evidence.py` | The hashes of 964 archived files and of 170 inputs of the drawing study, the saved logs of the Lean proofs, the certificate behind the nine-spot counterexample, and two receipts | seconds |
| `python -B proofs/check.py --mathlib-root PATH` | Compiles the Lean proofs again. See the [guide](../proofs/) | long |

The first command needs the packages in `requirements.txt`. The second needs only Python.

## What each statement rests on

| Statement | Basis |
|---|---|
| 23 consecutive exposures determine almost every setup of three general wedges | Written proof. Its computed steps are certified by interval arithmetic. Not checked by Lean. It will appear with the paper |
| 17 consecutive or 10 chosen exposures determine almost every setup with square first faces, and 9 do not | Proved, and checked by Lean from the definitions. Exact spots |
| A setup found by the solver redraws the scan within the tolerance | Proved for that setup by interval arithmetic |
| No other setup redraws it | Not proved for a particular scan. With errors it is usually false |
| The printed ranges are at least that wide | Proved by the setups at both ends |
| The solver finds a setup whenever there is one | Not claimed |

A saved Lean log shows that the proofs compiled when the log was written. Only the last command compiles them on your machine.

## Measured scans

The only measured scans used here are four published patterns of a two-prism scanner, from an application note by Thorlabs. They come without exposure times, so they test whether the model can redraw a pattern and not whether it finds the setup. The work on them is in [studies](../studies/).
