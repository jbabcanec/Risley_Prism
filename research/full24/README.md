# full24: both faces of every prism tilted, 24 unknowns

This is the current work. A laser passes three rotating wedge prisms and marks one spot per exposure on a screen. The studies ask what the spots determine about the prisms. Both faces of every prism may be tilted by any amount in any direction. That makes 24 unknowns: three speeds, twelve face slopes, three glass indices, the gap, the screen distance and four numbers for the incoming beam. Lengths are measured in prism thicknesses and time in exposures.

| Start here | |
|---|---|
| [Paper](../../manuscript/README.md) | Abstract, PDF, full proofs and LaTeX source |
| [Solver](solver24_2026_12_30/README.md) | Finds all 24 numbers from the spots in about a second |
| [Guide to the proofs](../../docs/proofs.md) | What is proved, by what means, and how to check it |

## Studies

| Folder | Contents |
|---|---|
| [audit_2026_12_29](audit_2026_12_29/README.md) | Theorem 1. [Written proof](audit_2026_12_29/general_wedge_proof.md) that 23 consecutive exposures determine almost every setup, with certificates and checks. Also the audit of the December 25 edition of the paper |
| [unknown_times_2026_12_30](unknown_times_2026_12_30/README.md) | Theorem 2. [Written proof](unknown_times_2026_12_30/unknown_times.md) that 23 spots at unknown times and in unknown order determine almost every setup, up to an affine change of time |
| [units_2026_12_30](units_2026_12_30/README.md) | The certificates of both theorems and the numbers of the paper, in prism thicknesses and exposures |
| [direct24_2026_12_30](direct24_2026_12_30/README.md) | [Snell's law to third order](direct24_2026_12_30/cubic_theory.md): which combinations of the 24 numbers a scan shows, and the method behind the solver |
| [solver24_2026_12_30](solver24_2026_12_30/README.md) | The solver as a package, with examples, ranges for scans with errors, an exact check and tests |
| [recover24_2026_12_29](recover24_2026_12_29/README.md) | The blind search of the paper, run once on 200 random scans |
| `blind_full_prior_2026_12_01`, `feasibility_2026_11_18` | Exact copies of two older programs that the blind search loads, and a loader for the others |

## Open questions

- Whether 22 spots are enough when the times are unknown. 21 are not.
- The smallest number of consecutive exposures.
- A method that finds the setup from spots without times.
- Theorems 1 and 2 have written proofs with certified computed steps. They have not been checked by Lean or by anyone outside the project.

## The case of 18 unknowns

Until December 29 the first face of every prism was square to the axis. That work is closed. It is in [archive/full18](../../archive/full18/README.md), with the Lean proofs of Theorems 3 and 4 of the paper.
