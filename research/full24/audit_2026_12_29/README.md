# Independent audit of the December 25 edition

**December 29, 2026. Nothing in the December 25 edition, the Lean proofs or the earlier studies was changed. The corrections are in a new folder, [manuscript/edition_2026_12_29](../../../manuscript/edition_2026_12_29/README.md).**

Audited text: [main.tex](../../../manuscript/edition/main.tex). Formal statements: [TheoremOne.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean), [VerifiedTiming.lean](../../../archive/full18/research/full18/finite_2026_12_24/VerifiedTiming.lean), [TableTwo.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TableTwo.lean). The scripts in this folder are new and share no code with the project solvers. They are floating-point or 60-digit numerical checks, with one exception: [certify_rank.py](certify_rank.py) is an interval certificate of one rank. None of the others is an interval proof.

## What ran

| Command | Outcome |
|---|---|
| `python -B tools/review.py --local --numerics` | **Failed** at `verify_finite.py` with `UnicodeEncodeError` (cp1252 cannot encode U+27E8 printed by `rigidity_2026_12_24/fold_data.py`, line 85). The two checks before it passed. |
| Same command with `PYTHONUTF8=1` | Passed on all checks: repository audit, scan bundle, saved Lean evidence with fold regeneration, solver receipt, and the five numerical replays. |
| `verify_finite.py --mathlib-root C:/workspace/WedgeLean/cache --jobs 2` | **Passed.** Fresh Lean 4.33.0 build of all 366 timed modules from source in a temporary directory, two jobs, about 55 minutes (14:55 to 15:49). Final line: "PASS fresh Lean build of timed results, 1243 axiom reports." The joint import reproduced the same 1,243 reports. Every report lists only `propext`, `Classical.choice` and `Quot.sound` or a subset, including `carrier`, `theorem_one` and `theorem_two`. Full output in [lean_rebuild.log](lean_rebuild.log). The drawing project was not rebuilt. |
| `python -B check_optics.py` | Passed. |
| `python -B check_rank.py` | Ran. Output in [check_rank.log](check_rank.log). |
| `python -B check_sensitivity.py`, `check_aligned.py`, `check_special.py`, `check_bound.py`, `check_profile.py`, `check_extended.py`, `check_tables.py` | Ran. Logs beside each script. |
| `python -B check_wedges.py`, `check_wedges_sens.py`, `check_one_two.py`, `check_infinity.py`, `check_lastprism.py`, `check_readout.py` | Ran. Logs beside each script. |
| `python -B certify_rank.py` | **Passed.** Interval arithmetic at 300 bits: rank $J=24$ and rank $[J,TJ]=45$ at the reference setup, and every strict ray test at its 23 sample times. Run twice, identical output. |
| `python -B check_generic.py` | Ran. Every listed quantity is far from zero at the reference setup. Floating point at 50 digits. Run twice, identical output. |
| `python -B certify_generic.py` | **Passed.** Interval arithmetic at 300 bits: every generic condition of the proof note is certified at the reference setup, for the configurations of sample times 0 and 1 and all three levels. The certified bounds agree with the floating-point values to four digits. Run twice, identical output. Log in [certify_generic.log](certify_generic.log). |
| `python -B tools/review.py --local` with `PYTHONUTF8=1`, after this folder and the new edition folder existed | Passed: frozen 964 of 964, paper 38 of 38, working paper 53 of 53, scan bundle 178 files, saved Lean evidence, solver receipt. |

No Lean source was read line by line below the level of the statements, their hypotheses and the chain of definitions they unfold to. No blind search was repeated. One unintended side effect: calling `lean --version` without a toolchain made elan install Lean 4.37.1 next to the pinned 4.33.0. The pinned builds are unaffected.

## The independent model

[stack.py](stack.py) traces a ray through six planes with vector Snell refraction in one laboratory frame. Each prism is a right-angle wedge and carries one letter. **F** means flat face toward the source, **T** means tilted face toward the source. The manuscript and the Lean chart are the word **FFF**. The Thorlabs bench of Section 6 has its flat faces toward each other, which is **TF**. These letters cover only wedges with one face square to the axis. The general case, two tilted faces per prism, is in [wedge.py](wedge.py) and [general_wedges.md](general_wedges.md). In both orientations the glass thickness at transverse point $x$ is $h+u\cdot x$ with $u=\tan\alpha\thinspace e_\phi$, so $\phi$ is the thick-side azimuth in every word.

One refraction rule covers every face. A plane $z=\zeta+s\cdot x$ separates index $m_a$ from $m_b$. With incoming momentum $(q,Z)$ of length $m_a$,

$$P=Z-s\cdot q,\quad D=1+s^2,\quad E=\sqrt{P^2+D(m_b^2-m_a^2)},\quad \mu=\frac{m_b^2-m_a^2}{P+E},\quad (q,Z)\mapsto(q-\mu s,\ Z+\mu).$$

The tests are $P>0$, $E^2>0$, $Z+\mu>0$ and positive travel between consecutive planes. For a flat exit this is Eqs. (3) to (5) of the manuscript with $\lambda=-\mu$.

## Confirmed problems

Severity is for the claim at risk in the paper. Line numbers refer to `manuscript/edition/main.tex`.

### 1. The theorems assume the first face of every prism is exactly square to the axis · High

*Rewritten on December 29 after the first version of this item. It had called the gap "one of eight arrangements", which treats a prism as one flat face plus one tilted face. A prism is a wedge with two faces, each with its own tilt. See [general_wedges.md](general_wedges.md).*

- **Where.** Line 95, "Each has a flat entrance normal to the axis and a rotating planar exit." Figure 1. Lean: `StageInput` and `Scanner.one/two/three` in [AnalyticStage.lean](../../../archive/full18/research/full18/passive_uniqueness_2026_12_13/lean/AnalyticStage.lean), lines 20 to 46 and 288 to 290. Line 343 states that the Thorlabs wedges had their flat faces toward each other while the model uses two flat entrances.
- **Claim at risk.** The title, abstract and Theorems 1 and 2 read as statements about three Risley prisms. They are statements about the 18-parameter subfamily in which the entrance tilt of each prism is zero and known to be zero. A general wedge has two tilted faces, which gives 24 unknowns for three prisms. Reversed prisms, isosceles prisms and prisms tilted in their mounts are all outside the subfamily.
- **Evidence.** [check_wedges.log](check_wedges.log): for three general wedges the record Jacobian has rank 24 of 24 and the time-weighted matrix has rank 45, the largest possible, so the method of Appendix A.2 needs 23 consecutive positions. With both tilts of each wedge in one plane: 21 unknowns, rank 39, 20 positions. [check_wedges_sens.log](check_wedges_sens.log): the weakest direction drops from 0.14 to 0.022 µm per unit when the first faces are no longer assumed square. The rigidity step of Appendix A.4 starts from a line through a fixed center that exists only when the last prism has a square first face.
- **Correction.** State the model and the theorem for general wedges. A written proof for three general wedges (24 unknowns, 23 positions) is in [general_wedge_proof.md](general_wedge_proof.md). It is not formalized in a proof assistant. Everything it computes, the rank and the generic conditions, is certified by interval arithmetic at one reference setup. The Lean theorem remains the case of square entrance faces with 17 positions.

### 2. The finite error bound of Section 7.2 can never be applied, and the size of the uncertainty is not stated · High

- **Where.** Lines 472 to 484, Eqs. (17) to (18). Lines 501 to 503 report $c=0.0498$ µm per scaled unit.
- **Claim at risk.** That Section 7 gives an error analysis for noisy data.
- **Evidence.** [check_bound.log](check_bound.log). At the Figure 8 setup, in the manuscript's own units, $c=0.0498$ and $K\ge1.27\times10^5$ for 17 exposures. Inequality (18) requires $4K\epsilon< c^2$, that is $\epsilon<4.9\times10^{-9}$ µm. For 200 exposures the limit is $2.6\times10^{-10}$ µm. The constant $K$ is never computed in the paper. The inequality is correct and empty.
- **What the data cannot separate.** [check_profile.log](check_profile.log). Same setup, 200 exact positions. Shift the first glass index and refit the other 17 parameters:

| Shift of $n_1$ | Largest coordinate difference | RMS | Refitted $\alpha_1$ (true 12°) |
|---:|---:|---:|---:|
| +0.05 | 1.93 µm | 0.67 µm | 10.89° |
| +0.10 | 3.45 µm | 1.25 µm | 9.97° |
| +0.20 | 5.65 µm | 2.19 µm | 8.53° |
| −0.05 | 2.44 µm | 0.78 µm | 13.35° |
| −0.10 | 5.55 µm | 1.69 µm | 15.04° |

  Each row is an explicit setup, so each row is a lower bound on the uncertainty at that tolerance. At a tolerance of 6 µm per coordinate the first index is free over at least 1.375 to 1.675 (the two end rows differ by 5.55 and 5.65 µm). All rows keep the deviation of the first prism at 5.856° to 5.863°. The screen fixes how much the first prism bends the beam and says very little about its glass.
- **Is the error a function of $1/c$?** Along that valley the RMS misfit grows by about $c$ per unit: $c=0.140$ µm per 0.01 of index predicts 1.40 µm at a shift of 0.10, against 1.25 and 1.69 µm found. So $\epsilon/c$ gives the right size here, about 0.07 of index per micrometer of RMS misfit. It is an observation at one setup. The paper has no theorem that delivers it, because the straight-line expansion fails after 0.01 to 0.03 scaled units along the weakest direction (second derivative 8.7 µm per unit² against a first derivative of 0.05 to 0.14).
- **Structure.** [check_sensitivity.log](check_sensitivity.log). Eleven singular values scale like the wedge angle and seven scale like its square. The first-order trace of Eq. (8) contains exactly eleven combinations: three rates, three phases, three amplitudes $(n_j-1)L_j\alpha_j$ and the center. The other seven parameters are visible only in higher-order terms. The three weakest directions at the Figure 8 setup are ($n_1$ against $\alpha_1$), ($d$ against $n_3$ and $g$) and ($n_2$ against $g$).
- **Smallest correction.** Replace Eq. (18) by a statement that can be evaluated, print the full singular spectrum instead of its last entry, and give the index table above (or its certified version) as the answer to "how wrong can a fit be".

### 3. The Thorlabs fit contradicts the catalogue prism and the paper does not say so · High

- **Where.** Line 343. Stored fit: [common.json](../../../archive/full18/research/full18/geometric_inverse_2026_12_22/common.json).
- **Claim at risk.** "A single optical model fitted to all four scans" reads as a physical reconstruction.
- **Evidence.** The fitted wedge tangents are 0.030244 and 0.037632 (1.73° and 2.15°). PS810 wedges are 3°53′ (tangent 0.0679) of N-BK7, index 1.515 at 635 nm. The fitted indices are 1.500007 and 1.499966, the starting value. The fitted screen distance is about twice the 41 to 47 mm that the same scans give when the catalogue wedge is imposed ([real_scans/README.md](../../../archive/full18/research/full18/guarantee_2026_11_30/real_scans/README.md)). The project recorded this on December 2: "The settings found are not the bench" ([blind_full_prior README](../../../archive/full18/research/full18/blind_full_prior_2026_12_01/README.md), line 321). The manuscript keeps the 24.40 µm figure and drops the comparison.
- **Smallest correction.** Print the catalogue angle and index beside the fitted ones and say that the fit reproduces the curves with wedges of about half the real angle. Better: model the bench as built (flat faces toward each other, general wedge model) with the catalogue wedge and index fixed and report that residual.

### 4. Length ranges are printed as hypotheses although the proof does not use them · Medium

- **Where.** Table 2, lines 99 to 115. Section 4.2, lines 230 to 232. Theorem 1, line 234.
- **Claim at risk.** A reader takes "screen distance 20 to 200 mm" as a limit of validity. For 3 mm prisms that is 0.2 m.
- **Evidence.** `Wedge.Publication.carrier` in [TheoremOne.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean), lines 17 to 21, proves uniqueness on `admissible s` ([ArbitrarySeventeen.lean](../../../archive/full18/research/full18/alignment_2026_12_24/ArbitrarySeventeen.lean), line 14), which is the optical domain of [FiniteChart.lean](../../../archive/full18/research/full18/passive_uniqueness_2026_12_13/lean/FiniteChart.lean) lines 125 to 143 intersected with `Flow.Range` ([WideClock.lean](../../../archive/full18/research/full18/rigidity_2026_12_24/WideClock.lean), lines 55 to 59). `Range` bounds only the rates ($|N_j|< s/2$), the wedge angles (0 to $\pi/10$), the phase representative and $n_j\ge1$. Gap, distance, offsets, launch tilts inside ±90° and the upper index are unrestricted apart from the strict ray tests. The 20 to 200 mm, 0.5 to 15 mm, ±5 mm, ±25° and 1.80 limits enter only through `box` in [TableTwo.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TableTwo.lean), lines 14 to 20, which `theorem_one` uses to restrict the same conclusion. For Theorem 2, `TenIdentifies` on `unrestricted` ([ArbitraryUnbounded.lean](../../../archive/full18/research/full18/alignment_2026_12_24/ArbitraryUnbounded.lean), [UnlimitedPrior.lean](../../../archive/full18/research/full18/rigidity_2026_12_24/UnlimitedPrior.lean)) gives a countable set of bad tenth times with no length bound and no rate cap. Only the finite-exception clause needs a bounded prior: `finite_of_isolates` in [SignsCompact.lean](../../../archive/full18/research/full18/finite_2026_12_24/SignsCompact.lean) uses compactness of the closure.
- **Scale check.** [check_optics.py](check_optics.py) item 3: multiplying every length by $c$ multiplies the spot by $c$, and the change of reference $b_r=c[b+(L_0-2h)s_0]$ of Section 4.2 reproduces the reference trace to $10^{-13}$ mm, with the square face of each prism on either side.
- **Smallest correction.** State Theorem 1 with dimensionless hypotheses only: wedge angles up to 18°, indices at least one, $|N_j|/s<1/2$, any $g/h>0$, any $d/h>0$, any incident ray, strict ray tests at the 17 exposures. Keep the present Table 2 lengths as the simulation prior, written in units of $h$ ($d/h$ from 16.7 to 66.7 in Section 5). Keep the bounded box only in the finite-exception clause of Theorem 2.

### 5. Natural operating conditions lie in the exceptional set and are not listed · Medium

- **Where.** Theorem 1 and the paragraph after it, lines 234 to 236. Section 4.1 mentions only flat wedges and unit index.
- **Evidence.** [check_special.log](check_special.log) and [check_aligned.log](check_aligned.log), rank of the 17-exposure Jacobian at 60 digits.

| Condition (FFF unless stated) | Rank |
|---|---:|
| Generic Figure 8 setup | 18 |
| Beam along the rotation axis through the first vertex | **17** |
| Same beam, first prism reversed | 18 |
| Same beam, general wedges with 24 unknowns, any shape | 23 of 24 |
| First rotor at rest, $N_1=0$ | **15** |
| Rates 5, 10, −5 Hz at 20 samples/s (pattern repeats every 4 ticks) | **11** |
| $N_1=N_2$, or all three rates equal, or $N_3=0$ | 18 (weak) |

- **Proofs of the three losses.** (a) Aligned beam, flat face first. The ray meets the first flat face normally at the axis, stays on the axis in the glass and leaves from the vertex of the tilted face. Position and thickness drop out. Everything downstream depends on $(n_1,\alpha_1)$ only through the deviation $\arcsin(n_1\sin\alpha_1)-\alpha_1$. Seven parameters of the first prism and the beam act through fewer numbers than they have, so the rank is at most 17. Near the axis the weakest singular value is proportional to the misalignment. With the offset reported at the first vertex ([check_aligned.log](check_aligned.log)) it is 0.164, 0.0165, 0.00165 µm per unit at 1, 0.1 and 0.01 of the Figure 8 offset and tilt. At the Figure 8 setup itself, offset reported 6 mm upstream ([check_sensitivity.log](check_sensitivity.log)), it is 0.140, 0.070, 0.035, 0.018 and 0.0088 at 1, 1/2, 1/4, 1/8 and 1/16. (b) $N_1=0$. A flat-first prism at rest sends one fixed ray on. That ray has four coordinates, while $b$, the launch tilt, $n_1$, $\alpha_1$ and $\phi_1$ are seven numbers. Rank at most 15. (c) If every $N_j/s$ is a multiple of $1/Q$ the positions repeat with period $Q$, the 15 columns other than the rates have rank at most $2Q$, and the rank is at most $2Q+3$. Identification needs $Q\ge8$.
- **Smallest correction.** Add these three families to the statement of what "generic" leaves out, with the design rule that follows from (a): either offset the beam from the rotation axis or mount the first prism with its tilted face toward the source.

### 6. The headline count in the abstract hides the search window · Medium

- **Where.** Line 50 (abstract) against line 269 (Section 5.1).
- **Evidence.** The 199 of 200 fits were found with indices confined to 1.45 to 1.55 and launch tilts to ±2°. Table 2 allows 1.00 to 1.80 and ±25°. In that window 23 of 199 fits still miss an index by more than 0.05, half the window ([check_tables.log](check_tables.log)). Item 2 shows why: the data do not fix the index, the window does.
- **Smallest correction.** Give the window in the abstract sentence.

### 7. The minimal exposure counts are exact-arithmetic statements with no usable conditioning · Medium

- **Evidence.** [check_sensitivity.log](check_sensitivity.log), Figure 8 setup, 20 samples/s: $c=1.4\times10^{-4}$ at 9 exposures, $2.2\times10^{-3}$ at 10, $0.050$ at 17, $0.121$ at 34, $0.140$ at 200 and $0.1405$ at 800 µm per unit. With bounded (worst-case) errors more exposures stop helping after about 34.
- **Smallest correction.** Print this row next to Theorems 1 and 2. The text already says that the theorems give no noise margin. The numbers make the point.

### 8. Equal gaps and known thicknesses are restrictions of the statement · Low

- **Evidence.** [check_extended.log](check_extended.log), 24 exposures. With two separate gaps (19 unknowns) the rank is 19 in every word tested. With the three thicknesses unknown as well (22 unknowns) the rank is 22 for TFF and TTT and 21 for FFF, FTF and FFT. The single loss for flat-first words is the trade between $h_1$ and the entrance point stated after Eq. (6).
- **Consequence.** When the first prism is tilted-face-first, no length has to be known in advance. The calibrated screen is the only scale. The 17 in Theorem 1 belongs to the 18-parameter proof: the rank test needs $2m\ge 2p-3$ rows for $p$ parameters.

### 9. The documented review command fails on a default Windows console · Low

- **Where.** `tools/review.py` line 30 and `rigidity_2026_12_24/replay.py` line 40 start Python children whose output is captured in cp1252.
- **Smallest correction.** Pass `PYTHONUTF8=1` in the child environment in `tools/review.py`, or add the variable to the command in CLAUDE.md and the review README. `fold_data.py` is hash-bound and should stay as it is.

## Unresolved questions

1. **Formal verification for general wedges.** [general_wedge_proof.md](general_wedge_proof.md) gives a written proof. It has not been checked in Lean. Its domain is the connected component of one reference setup with three equal thicknesses, and whether the set of all physical setups is connected is not decided. Its computed conditions are certified by interval arithmetic in two Python scripts.
2. **Uniform sampling between 10 and 17 exposures.** Unchanged from the manuscript.
3. **Finitely many bad tenth times without a bounded prior.** The printed proof by restricted analytic functions does not need bounded lengths. The Lean proof does.
4. **Upper bounds on the uncertainty.** Item 2 gives lower bounds. An upper bound needs a certified exclusion of distant setups, which the project has only for narrow classes.
5. **Appendix A.4 as prose.** The displayed identities (28), (29), (37), (39), (40), (41), (42), the discriminant after (37), the quadratic for $Z/H$, $\det M=HE/(ZP)$ and the formula for $M^{-1}v$ were rederived by hand and are correct. The field-theoretic steps between them were not rederived here. They rest on the Lean chain, which was rebuilt from source for this audit (see What ran).

## Checks that passed

- Eqs. (1) to (5) against the independent trace, 2,000 FFF setups at 17 times: largest difference $2.8\times10^{-13}$ mm. Figure 1 intercept 2.495573 mm.
- Lean chart against the manuscript: phase sign and thick-side azimuth, slot order, launch plane at 6, thickness 3, the nine strict tests per stage, screen at $d$ from the last vertex. `Strict` in AnalyticStage.lean lines 61 to 70 matches line 163.
- Eq. (6), Eq. (7) and its coefficients, Eqs. (28) to (29), the second-order expansion (31) to (32) (remainder falls by 8.0 when the scale halves).
- Theorem 1 as printed against `theorem_one`: image dimension 18, closed exceptional set in record space, both dimension bounds, uniqueness against every admissible rival including flat wedges and unit index. Rate cap $7s/40$ in `table`, open half-rate window in `carrier`.
- Theorem 2 as printed against `theorem_two`: order of quantifiers, dependence of the finite set on the cap, the nine times and the interval, regularity of both solutions in the nine-time ambiguity, minimum of ten. The printed proof and the Lean proof of finiteness differ, and the manuscript says so.
- Saved proof logs: 1,243 reports, standard axioms only, no `sorry`, `axiom` or `native_decide` in the four timed folders. The fresh build of December 29 reproduced all 1,243.
- Table 3, the counts of Sections 5.2 and 5.3 and the rescaled-rate counts of Section 7.5, recomputed from the archive ([check_tables.log](check_tables.log)). Every printed number is reproduced.
- Table 4, pooled RMS 24.399539 µm, record 191 (5.480, 6.689, 3.032 µm and half-difference 16.2419 mm), Figure 8 values, Figure 9 alias: the five edition replays.
- Table 5 against `constant_and_programmed.csv`, and the pixel total 141,897.
- Section 7.1, 7.3, 7.4, 7.5 and 7.6 formulas: correct as written.
- The drawing study states its own trust boundary (twelve `native_decide` decisions in `end_to_end_2026_12_23/Numerics.lean`). It was not rebuilt here.

## Second pass, December 29

After the first pass the proof note and the restated theorems were checked again line by line. Three things changed.

1. **Lemma 7.3 of the proof note used a group-theory fact it had not proved.** The step "some loop exchanges two sheets inside one pair" needs the loops of the last angle to act by the full group of order eight. This is now Lemma 6.3 (6.4 in the supplement of December 29), proved from conditions (T1) and (T2): the product of the two conjugate exit radicands has eight simple zeros and the entrance radicand four, so the field generated by the two roots is not normal over the rational functions.
2. **The genericity lemma was too quick.** A real hypersurface can cut a connected set in two, so "analytic outside a proper subset and nonzero at one point" does not give "nonzero on an open dense set". Lemma 8.0 now writes each condition as the nonvanishing of a function that is analytic on all of the connected family, and proves separately that the conditions on the rival hold on an open dense subset of every open set.
3. **Thicknesses.** The reference setup has three equal thicknesses, so the theorem is stated for a common thickness. Remark 8.2 shows that the same proof covers all thickness triples outside a set of dimension at most two.
4. **Certificates for every computed condition.** The first version of the proof note had one interval certificate (the rank) and floating-point evaluations for the rest. [certify_generic.py](certify_generic.py) now certifies the rest: simple zeros by disjoint inclusion discs, Hessians from exact second derivatives, and every other quantity by direct interval evaluation.

(Theorem numbers on this page are those of December 29. Since December 30 Theorem 2 of the edition is the theorem without times, and the theorems for square entrance faces are Theorems 3 and 4. The [paper of December 30](../../../manuscript/edition_2026_12_30/README.md) has the theorem for general wedges as the part of its Theorem 2 on three prisms and leaves out square entrance faces.)

The restated Theorems 2 and 3 of the new edition were compared with the Lean declarations word by word:

| Printed statement | Declaration |
|---|---|
| Theorem 2, closed set $C$, uniqueness outside it, dimension of the setups over $C$ | `Wedge.Publication.carrier` in [TheoremOne.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TheoremOne.lean) |
| Theorem 2, dimension 18 of the record set, dimension at most 17 of shared records and of the setups that share one | `Wedge.Verified.dimension_gap` in [VerifiedSeventeen.lean](../../../archive/full18/research/full18/alignment_2026_12_24/VerifiedSeventeen.lean), with `duplicate` and `ambiguous` |
| Theorem 3 (a), (b), (d) and the minimum of ten | `Wedge.Publication.theorem_two` in [VerifiedTiming.lean](../../../archive/full18/research/full18/finite_2026_12_24/VerifiedTiming.lean), with `NineResult` and `Good` in [TheoremTwo.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TheoremTwo.lean) |
| Theorem 3 (c), countably many bad tenth times with no bound on lengths or rates | `resolved_ten` in [LowerResolved.lean](../../../archive/full18/research/full18/alignment_2026_12_24/LowerResolved.lean), predicate `TenIdentifies` in [ArbitraryUnbounded.lean](../../../archive/full18/research/full18/alignment_2026_12_24/ArbitraryUnbounded.lean) |
| The box of Theorem 3 | `box` in [TableTwo.lean](../../../archive/full18/research/full18/alignment_2026_12_24/TableTwo.lean) |
| Positive gap and screen distance are part of the ray tests | `spacing : 0 < a.ell` in `Strict`, [AnalyticStage.lean](../../../archive/full18/research/full18/passive_uniqueness_2026_12_13/lean/AnalyticStage.lean) line 63 |

Every number that the new edition prints from this folder was traced to a log: Table 7 to [check_profile.log](check_profile.log), the singular values and their scaling to [check_sensitivity.log](check_sensitivity.log), the special conditions to [check_special.log](check_special.log), the limits of inequality (18) to [check_bound.log](check_bound.log), the Thorlabs comparison to [common.json](../../../archive/full18/research/full18/geometric_inverse_2026_12_22/common.json) and the [real_scans README](../../../archive/full18/research/full18/guarantee_2026_11_30/real_scans/README.md). Later the same day Section 7.2 was recomputed for all 24 unknowns. Table 7, the singular values, the exposure counts and the limits of inequality (18) are now printed from [sens24.log](../recover24_2026_12_29/sens24.log). The logs named above remain the source of the numbers that the edition gives for square entrance faces.

## What the new edition changes

Folder [manuscript/edition_2026_12_29](../../../manuscript/edition_2026_12_29/README.md): `main.tex`, `main.pdf` (55 pages), `supplement.pdf` (19 pages, the proof note typeset). The table gives the item of this audit and what was done.

| Item | Done in the new edition |
|---|---|
| 1 | Model, Figure 1 and Table 2 rewritten for wedges with two tilted faces. New Theorem 1 for three general wedges (24 unknowns, 23 positions), new Appendix B, proof note as supplement. The old Theorems 1 and 2 are Theorems 2 and 3. |
| 2 | Section 7.2 says what inequality (18) can deliver, prints the index table (Table 7), the full singular spectrum and the split into eleven strong combinations and the weak rest (thirteen with 24 unknowns, seven with square entrance faces), and answers the $1/c$ question. |
| 3 | Section 6.1 prints the catalogue wedge and index beside the fitted ones and says the fitted settings are not the bench. The refit of the bench as built was not done. |
| 4 | Theorems 2 and 3 are stated without length ranges. Table 2 separates the theorem conditions from the simulation ranges, which are given in units of the thickness. |
| 5 | Section 7.3 lists the three losses with their reasons, and reports what happens for rates in a fixed ratio. |
| 6 | The abstract gives the index window. |
| 7 | Section 7.2 prints the row of $c$ against the number of exposures. |
| 8 | Stated in Section 3.1 and after Theorem 1. |
| 9 | Not changed. `tools/review.py` is as it was. |

Added later the same day: a blind search for all 24 unknowns ([recover24_2026_12_29](../recover24_2026_12_29/README.md)). It is told the positions, the times, the tolerance, the thickness and its search limits, and none of the 24 numbers. It was run on two chosen setups (Section 5.4 and Table 4 of the new edition) and then once on 200 random records with errors of up to 5.5 um (Sections 5.1 to 5.3, Table 3, Figures 4 and 5): certified fits for 193, seven misses at the time limit. The search files were hashed before the test and match after it. The misses were not examined and nothing was rerun. The December 25 experiment with square entrance faces is kept as Section 5.5.

Rewritten on December 30 in pure numbers: lengths in thicknesses, time in exposures, errors on published scans as shares of the scan radius. The certificates were rerun at the reference setup in those units ([units_2026_12_30](../units_2026_12_30/README.md)), and [general_wedge_proof.md](general_wedge_proof.md) was converted. The scripts and logs of this folder keep thickness 3 and 20 exposures per second. The table and figure numbers above refer to the edition of December 29. Figure 10 and the rescaled high-speed records were removed.

Not done: the Word edition, a refit of the Thorlabs scans in the arrangement of the bench, random records with exact positions, a Lean proof of Theorem 1, and the count for designed times with general wedges.

## Files

| File | Purpose |
|---|---|
| [stack.py](stack.py) | Six-surface trace, every orientation word, separate gaps optional |
| [check_optics.py](check_optics.py) | Equations, Figure 1, dilation, reference plane, affine structure |
| [check_rank.py](check_rank.py) | Ranks of $J$ and $[J,TJ]$ with the square face on either side of each prism |
| [wedge.py](wedge.py), [check_wedges.py](check_wedges.py), [check_wedges_sens.py](check_wedges_sens.py), [check_one_two.py](check_one_two.py) | Three general wedges: trace, ranks, sensitivity, shorter chains |
| [check_infinity.py](check_infinity.py), [check_lastprism.py](check_lastprism.py) | A prism removed by continuing its angle to imaginary infinity |
| [general_wedges.md](general_wedges.md) | Model and numerical results for general wedges |
| [general_wedge_proof.md](general_wedge_proof.md) | Statement and proof for three general wedges. Master copy of the supplement of the new edition |
| [chain.py](chain.py), [check_readout.py](check_readout.py), [check_generic.py](check_generic.py) | Floating-point computations behind the proof |
| [certify_rank.py](certify_rank.py), [certify_generic.py](certify_generic.py) | Interval certificates used by the proof |
| [check_sensitivity.py](check_sensitivity.py) | Singular spectrum and how it scales |
| [check_aligned.py](check_aligned.py), [check_special.py](check_special.py) | Special operating conditions |
| [check_bound.py](check_bound.py) | Size of $K$ and of the linear range, expansion check |
| [check_profile.py](check_profile.py) | Index shift with the other parameters refitted |
| [check_extended.py](check_extended.py) | Separate gaps and unknown thicknesses |
| [check_tables.py](check_tables.py) | Table 3 and the simulation counts |
