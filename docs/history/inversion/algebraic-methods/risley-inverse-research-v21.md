> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RISLEY_INVERSE_RESEARCH_V21_2026_09_27.md)

# What published Risley inverses and calibration actually estimate

This focused v21 read distinguishes pointing inversion and calibration from
the present blind eighteen-parameter finite-record problem. The evidence
is retained under `tmp/risley_inverse_research_v21_2026_09_27/`, with exact
source hashes and separate abstract/full-text read scopes. No optical
computation or experimental record was instantiated or rerun.

## A primary calibration paper with explicit unknowns

Wenjie Luo, Shumin Yang, Duanhao Huang, Feng Huang and Pengfei Wang,
“Three-Dimensional Imaging Based on Refractive Camera Model and Error
Calibration for Risley-Prism Imaging System,” *Sensors* **26**(7), 2013
(2026), [DOI 10.3390/s26072013](https://doi.org/10.3390/s26072013).
The original published article is available as
[EuropePMC full text](https://europepmc.org/articles/PMC13074474).
The publisher HTML request was denied, but the openly licensed original
article XML was read from the repository; this is not a review summary.

Sections 2.1 and 3.4.1 specify a two-prism camera assembly with equal
11.35-degree wedges, refractive index 1.515, and supplied optical/mechanical
dimensions. The experimental setup in Section 5.1 uses that prescribed
design. Section 4 states that the system has sixteen error sources, then
restricts its optimization to two prism orientation errors. Equation (40)
minimizes the summed squared discrepancy between refractive-model points
and independently determined checkerboard points over precisely
`(Delta_theta1, Delta_theta2)`. The tilt/bearing error rotations are replaced
by identity matrices for this calibration.

The 54-corner checkerboard has a known square size. Its 3D coordinates are
obtained from two prism-free camera views using stereo geometry. Section
5.2 uses commanded prism orientations and solves the two-offset calibration
with Levenberg–Marquardt. The paper also names PSO as a possible optimizer;
it does not provide a deterministic global recovery theorem for either.
Section 4 explicitly warns that adding other error parameters increases
complexity and may create identifiability issues. Section 6 limits the
demonstrated calibration to orientation errors, controlled laboratory
conditions and a static checkerboard.

The authors state in Section 4: “the proposed calibration method focuses
exclusively on prism orientation errors.”

The concrete useful method is a refractive residual tied to independently
measured calibration geometry. Such a residual can propose orientation
corrections when those measurements and hardware specifications exist.
Those additional facts are not present in our blind single-record problem.
Its reconstruction error reduction is experimental evidence for that
calibration protocol, not a deterministic tolerance for unknown speeds,
wedges, glass, source and geometry. In particular, an **11.35-degree known
design wedge** is not an 11.35-degree initialization basin or an unknown-angle
robustness guarantee.

## A directly relevant three-prism pointing inverse

Anhu Li, Xingsheng Liu and Wansong Sun, “Forward and inverse solutions for
three-element Risley prism beam scanners,” *Optics Express* **25**(7),
7677–7688 (2017), [DOI 10.1364/OE.25.007677](https://doi.org/10.1364/OE.25.007677).
The published author abstract was read in the
[PubMed record 28380887](https://pubmed.ncbi.nlm.nih.gov/28380887/) through
EuropePMC, with its bibliography checked against publisher-deposited
Crossref metadata. Optica returned a CAPTCHA page; the full paper was not
read and no theorem from it is claimed.

That abstract describes a third prism to remove scan blind zones, inverse
solutions using damped least-squares refinement with forward ray tracing,
and faster calculation through numerical differentiation. It specifically
says that avoiding the control singularity requires conditioning the motion
law of one prism, obtaining continuous motion profiles for the other two.
These are concrete beam-control statements. The inspected abstract does
not assert recovery of unknown rotation frequencies and all physical
hardware from 200 unlabelled finite-time samples.

This numerical refinement approach is relevant as a proposal mechanism and
is consistent with the repository's existing ray-model polishing strategy.
It does not, from the inspected evidence, supply the missing globally valid
frequency assignment or strict full-hardware confinement bound. The
unread full text might contain further assumptions; they are not invented
here.

## Consequence for the present research

The transferable lesson is to state the measurement protocol and estimated
variables before comparing “inverse” results. A known-system pointing
inverse, a two-offset calibration against a known checkerboard, and blind
recovery of all eighteen parameters are different mathematical problems.
Neither inspected source closes the present finite-record gap. Adding
their calibration information would change the problem, so it is not
silently assumed. Current v21 endpoint/path inequalities instead retain
the unknown hardware and deterministic original RMS budgets; their next
obligation remains a proved whole-cell optical exclusion or confinement
gap, not another local optimizer comparison.
