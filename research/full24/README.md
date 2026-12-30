# full24: both faces of every prism tilted, 24 unknowns

This is the current work. A laser passes three rotating wedge prisms and marks one spot per exposure on a screen. The studies ask what the spots determine about the prisms. Both faces of every prism may be tilted by any amount in any direction. That makes 24 unknowns: three speeds, twelve face slopes, three glass indices, the gap, the screen distance and four numbers for the incoming beam. Lengths are measured in prism thicknesses and time in exposures.

| Start here | |
|---|---|
| [Paper](../../manuscript/README.md) | Abstract, PDF, supplement with the proofs, and LaTeX source |
| [Solver](solver24_2026_12_30/README.md) | Finds all 24 numbers from the spots in about a second |
| [Guide to the proofs](../../docs/proofs.md) | What is proved, by what means, and how to check it |

## Studies

| Folder | Contents |
|---|---|
| [timed_positions_2026_12_30](timed_positions_2026_12_30/README.md) | Theorem 1 of the paper, with a [written proof](timed_positions_2026_12_30/timed_positions.md): 13 spots at chosen times determine almost every setup of three prisms and 12 do not, and 10 and 9 for two. Also Theorem 2 for two prisms |
| [audit_2026_12_29](audit_2026_12_29/README.md) | Theorem 2 of the paper for three prisms. [Written proof](audit_2026_12_29/general_wedge_proof.md) that 23 consecutive exposures determine almost every setup, with certificates and checks. Also the audit of the December 25 edition of the paper |
| [unknown_times_2026_12_30](unknown_times_2026_12_30/README.md) | Section 8 of the paper. [Written proof](unknown_times_2026_12_30/unknown_times.md) that 23 spots at unknown times and in unknown order determine almost every setup, up to an affine change of time |
| [optics_paper_2026_12_30](optics_paper_2026_12_30/README.md) | The figures and tables of the paper: [third-order expansion](optics_paper_2026_12_30/third_order.md), error amplification, pointing of the fitted scanners, one model for four measured scans, limits on timing and motors. [Settings of all computations](optics_paper_2026_12_30/computations.md) |
| [direct24_2026_12_30](direct24_2026_12_30/README.md) | [Which combinations of the 24 numbers a scan shows](direct24_2026_12_30/cubic_theory.md), and the method behind the solver |
| [solver24_2026_12_30](solver24_2026_12_30/README.md) | The solver as a package, with examples, ranges for scans with errors, an exact check and tests |
| [recover24_2026_12_29](recover24_2026_12_29/README.md) | The blind search of the paper, run once on 200 random scans |
| [units_2026_12_30](units_2026_12_30/README.md) | The certificates for 23 exposures and the numbers of the edition of December 29, in prism thicknesses and exposures |
| `blind_full_prior_2026_12_01`, `feasibility_2026_11_18` | Exact copies of two older programs that the blind search loads, and a loader for the others |

## Open questions

- The smallest number of consecutive exposures. It lies between 13 and 23 for three prisms and between 10 and 17 for two.
- Whether 22 spots are enough when the times are unknown. 21 are not.
- An explicit thirteenth time that is certain to work. The proof shows that all times do except countably many.
- A proof, for a given scan with errors, that no other setup fits, or a method that lists all of them.
- A method that finds the setup from spots without times.
- A measured scan of a scanner with three prisms and recorded times.
- The theorems have written proofs with certified computed steps. They have not been checked by Lean or by anyone outside the project.

## The case of 18 unknowns

Until December 29 the first face of every prism was square to the axis. That work is closed. It is in [archive/full18](../../archive/full18/README.md), with the Lean proofs of Theorems 3 and 4 of the [edition of December 29](../../manuscript/edition_2026_12_29/README.md). The current paper does not contain them.
