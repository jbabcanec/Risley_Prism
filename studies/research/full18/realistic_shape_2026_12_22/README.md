# Archived figures and controlled stress tests

[Gallery](Field_Tests.html) · [Earlier comparison protocol](protocol.md) · [Scorecard](scores.csv) · [New finite-window results](../window_inverse_2026_12_22/README.md)

The original experiment applied the [centered, full-cycle drawing solver](../blind_shape_2026_12_22/README.md) to publication figures and controlled changes in a simulated instrument. This folder preserves both successes and failures. The more recent [finite-window replay](../window_inverse_2026_12_22/field_replay.py) uses the original masks with a free translation, general beam and real signed advances. Its [score file](../window_inverse_2026_12_22/field_scores.json) is separate.

## Published drawings

Eight [digitized research figures](external/README.md) and four [beam-profiler panels](profile.py) form the twelve main masks. They are retrospective inputs with different line widths, plotting conventions and calibrations. They are neither twelve independent instruments nor raw continuous camera records. The first eight use a chosen 6 mm design radius. A repeated extraction with a corrected axis is reported separately as D4c. Repeated representations of a measurement are kept distinct from independent experiments.

| Search on the original twelve masks | Verified designs |
|---|---:|
| Centered full cycles, default three pixels, winding cap five | 0/12 |
| Centered two-wedge pass, three pixels, winding cap ten | 0/12 |
| Centered two-wedge pass, 5% outer radius, winding cap five | 6/12 |
| Centered two-wedge pass, 5% outer radius, winding cap ten | 9/12 |
| Free window, arbitrary translation, three pixels | 0/12 |

The wider allowance changes the question. The nine older successes at that allowance recovered the reported signed ratios. The newer three-pixel checks prove that D2, S3 and S4 have disconnected tolerance-disk unions even with free translation. Every continuous path lying in that union stays in a single component, making two-way coverage impossible. The nine remaining searches were inconclusive. These claims apply to the masks and allowable errors. They do not invalidate the optical experiments.

## Simulations and registration

[Stock interventions](stock/README.md) reused four physical settings under four conditions each. The earlier solver succeeded on the four centered complete cycles. The twelve other trials were inconclusive. [Camera tests](camera/README.md) separated registration, blur and isolated pixels on six additional settings. The [alignment tool](Align_Pattern.cmd) and [viewer](viewer.py) belong to that earlier work. The [new camera sheet](../window_inverse_2026_12_22/Camera_Audit.png) covers a separate 24 generated images.

## Replay

Run from the Wedge project root with the local source PDFs, PyMuPDF, Pillow, NumPy, SciPy and scikit-image installed.

~~~powershell
python -B -m research.full18.realistic_shape_2026_12_22.report
python -B -m research.full18.window_inverse_2026_12_22.field_replay
~~~

The first command verifies the older results against the frozen scorecard. The second checks the current free-window evidence and exact preservation of all foreground centers up to one common translation. Neither uses a generated setting or motor label to select a reconstruction.
