> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_pruning_2026_09_17/prior_status/DIARY.md)

# Research Diary — Risley Prism Inverse Problem

J. Babcanec (Benedict College) & B. Campbell (Robert Morris University)

---

## Paper Status (2026-04-03)

**Title:** Exact Parameter Recovery for Multi-Prism Risley Systems from Beam Scan Patterns via Global Optimisation

**Target journal:** Inverse Problems (IOP)

**Status:** Submission-ready. 9 pages, 6 figures, 7 tables, 25 references. All analytical claims verified across 5+ full audits. GitHub: https://github.com/jbabcanec/Risley_Prism

**What the paper proves:**
- First solver for the multi-prism parameter-recovery inverse (P=2-4)
- Floating-point precision recovery on 23 test cases including adversarial configs
- Risley manifold theory: C∞ quasi-periodic structure, Stone-Weierstrass density, Sobolev convergence rates
- Speed-based identifiability condition (necessary; sufficient conjectured)
- Noise robustness (30 trials/SNR, reliable to 40 dB)
- Model mismatch tolerance (<3% thickness error)
- OOD diagnostic via residual MSE
- Comparison with FFT inverse (~15 orders of magnitude improvement)

---

## Open Problems

### 1. Global Uniqueness (potential follow-up paper)

The Risley parameter-recovery inverse is unique in the paraxial limit (Fourier coefficient uniqueness — classical theorem). By the inverse function theorem, uniqueness extends locally to the non-paraxial regime. **Global uniqueness is conjectured but unproved.**

**Path to proof:** The Hadamard Global Inverse Function Theorem states: if F: R^n → R^n is C¹, det(DF) ≠ 0 everywhere, and F is proper (||F(x)|| → ∞ as ||x|| → ∞), then F is a global diffeomorphism. Need to verify:
1. Jacobian is nonsingular on all of Θ (we know it's nonsingular at α=0)
2. The map is proper (large angles → large deflections — plausible)

Nobody has done this for Risley systems. Tools exist (Hadamard). Likely provable. Would be a clean self-contained math paper.

### 2. Beam Source Parameter Recovery

Currently the solver assumes known beam entry conditions: position (r_x, r_y) and angles (θ_x⁰, θ_y⁰). These are part of SystemGeometry and NOT recovered.

Pragmatically, you don't want to assume anything about the source. Recovering these adds 4 free parameters (P=3 goes from 9-D to 13-D). The 14-D case (with glass + distances) already works, so this should be feasible. **Not tested yet.**

### 3. Experimental Validation

No physical hardware tested. All results are simulation-on-simulation. Need at least one benchtop demo (2-prism system) to validate the forward model against reality. Acknowledged in paper as future work.

### 4. 100-Trial Noise Study

Running (or completed) — upgrades the noise table from 30 to 100 trials per SNR level. Tightens confidence intervals but doesn't change the story.

---

## Key Corrections Made During Development

- **Identifiability:** Originally claimed glass-type-based. Numerically disproved (glass has ~10% effect). Corrected to speed-based.
- **Manifold nesting:** Originally claimed M_P ⊂ M_{P+1}. Numerically disproved (adding a prism changes the total optical path). Corrected: nesting doesn't hold for physical model; density proved via abstract Q_P spaces.
- **NN contribution:** Originally claimed 1.4x speedup. Real ablation: no speedup. Value is classification (98.8%), not regression.
- **Machine precision language:** Replaced with "floating-point precision" + caveat about model fidelity.

---

## File Inventory

### Analysis Data
- `paper/analysis_results.json` — v1: noise, ablation proxy, Yang comparison, extended battery, P=4, Hessian validation
- `paper/analysis_results_v2.json` — v2: model mismatch, P=4 extended (4 cases), real NN ablation
- `paper/analysis_results_v2_noise.json` — 30-trial noise study cache
- `paper/noise_100trial.json` — 100-trial noise study (when complete)

### Analysis Scripts
- `paper/run_analysis.py` — v1 analysis
- `paper/run_analysis_v2.py` — v2 analysis (model mismatch, P=4, real NN)
- `paper/generate_figures.py` — all figures (including cut ones still in figures/)

### Archive
- `paper/ARCHIVE_NOTES.md` — all supplementary results not in the paper (Hessian validation details, per-prism NN MAE, full mismatch table, glass identifiability disproof, first OOD experiment)

---

## Audit Notes (2026-04-03, audit #6)

### Decisions on 20-issue review:

**#1 Corollary 1 logic:** AGREE. The d>0 claim for P≠P₀ doesn't follow from Theorem 1. It's empirical. Renamed to "Observation 1."

**#2 Error propagation diagonal Hessian:** AGREE. Added explicit diagonal-dominance statement. The sensitivity hierarchy (10⁵ : 1 : 10⁻²) makes off-diagonal coupling negligible, but should say so.

**#3 Theorem 1 proof ambiguity:** AGREE. Clarified: the union ∪Q_P forms the algebra, not individual Q_P.

**#4 Theorem 2 rate suboptimal:** ACKNOWLEDGED. Our bound P^{-(2s-1)} is valid but possibly loose. The best-P-term rate from DeVore theory could give P^{-2s}. Stated as an upper bound, not claimed as tight.

**#5 Sign ambiguity:** AGREE. cos(2πNt+φ) = cos(-2πNt-φ) creates 2^P discrete degeneracies. Noted in uniqueness paragraph.

**#6 Manifold dimension:** Already says "generically." Added brief paraxial justification.

**#7 Uncited refs:** REMOVED IoffeSzegedy2015 and KingmaBa2015.

**#8-9 Date discrepancies:** These are filename vs publication year issues in the resources/ folder — the bibitems match the actual publications. Not changed (filenames are not in the paper).

**#10 Journal format:** Left as revtex4-2 for now. The content matters; class file is changed at submission time.

**#11 Yan 2026:** Verified real — we found it via web search (JOSA A, vol 43, issue 4, 2026).

**#12 Forward model code divergence:** Added legacy README to forward_problem/.

**#13-20 Minor:** Fixed: uncited refs removed, beam params limitation added, floating-point floor noted, P=4 permutation verified, cross-coupling quantified, normal vector notation unified.

### Audit #7 (2026-04-04):

**#1 MSE formula ÷T vs ÷2T:** FIXED. Code uses np.mean over (T,2) array = ÷2T. Changed Eq. 10 denominator to 2T.

**#2 Eq. 7 first→second derivatives:** FIXED. At a minimum, first derivatives are zero. Changed to ∂²MSE/∂N², etc.

**#3 23-case archive:** ACKNOWLEDGED. The cases span multiple analysis files. Not consolidated into a single file yet — a housekeeping task, not a paper error. All cases are reproducible from the scripts.

**#4 Q_P overloaded:** FIXED. Introduced T_P for P-term trigonometric polynomials. Theorem 2 now uses T_P (finite-dim paraxial space), distinct from Q_P (infinite-dim quasi-periodic space with all harmonics).

**#5 |N_i|=|N_j| gap:** FIXED. Identifiability condition changed from N_i≠N_j to |N_i|≠|N_j|. Explained paraxial sign symmetry and that nonlinear Snell breaks it.

**#6 Table I scaling factors:** FIXED. Corrected to ~10⁴ for N, ~60 for α_x, ~60 for α_y.

**#7 Corollary 2 at s=1/2:** FIXED. Changed to s→1/2⁺ (limiting case).

**#8 Snell's law per-axis note:** FIXED. Added note before Eq. 2 that it's the per-axis reduced form.

**#9 Normalization notation:** FIXED. Now writes n̂ = n/||n|| where n = [tanφ, 0, -1]ᵀ.

**#10 Cross-coupling quantified:** FIXED. Stated ~7% at 15°, noted it would appear as model mismatch against real hardware.

**#11 Unused packages:** REMOVED algorithm, algpseudocode.

**#12 Yan 2026:** Previously verified via web search. Real publication.

**#13 Percentages:** FIXED. Added ~ to 3% and 17%.

**#14 TIR clamping:** Not in paper — acceptable modeling choice, minor.

**#15 Computational cost ranges:** Table gives representative values, not exhaustive — acceptable for a summary table.

**#16 "matches" → "is the inverse of":** FIXED. Error hierarchy is inverse of sensitivity, as expected.

---

## Discussion Notes (2026-04-04)

### Q_P vs M_P — why both exist in the paper

**M_P** = patterns from real P-prism hardware (specific geometry, bounded angles).
**Q_P** = abstract P-frequency quasi-periodic functions (no geometry, unbounded).

M_P manifolds do NOT nest (adding a prism changes the hardware). Q_P spaces DO nest (adding a frequency to a sum of sinusoids doesn't change existing terms). Stone-Weierstrass density is proved for Q_P, not M_P. The connection holds in the paraxial limit where M_P ≈ Q_P (up to amplitude scaling).

**Decision:** The density theorem and Fourier convergence support the OOD diagnostic and wedge-count determination story. They do NOT support the main recovery result (which just needs: correct P → search M_P → find the unique zero). The paper should frame the theory as supporting the secondary questions, not as the foundation for recovery.

### Paraxial limit — what "small angles" means

Paraxial = sin(α) ≈ α. Works well up to ~15° (1% error). The paper tests up to 15°. The theorem is proved for α → 0. The gap: no proof covers 15° rigorously. Empirically it works. The convergence rate P^{-1.64} is observed, not proved for M_P at large angles.

### Missing: α constraint as function of geometry

The achievable pattern amplitude is bounded by:
  pattern_amplitude ≈ (n_g - 1) · α_max · d_W

With α_max = 18° and d_W = 100: max amplitude ≈ 15.7 units. The paper never states this. A target pattern larger than this range cannot be fit regardless of P. This constraint should be noted somewhere — either in the solver description or in limitations.

Also: the Fourier convergence table (P=1-6) works because the target was generated from a 3-prism system and is already within the achievable amplitude range. The convergence rate would look different for a target outside this range.

### 100-trial noise study: failed (solver too weak)

Ran with 1 restart, 100 maxiter, popsize 15. Got ~30% success at ALL SNR levels — the solver wasn't finding the basin, not a noise issue. The 30-trial study in the paper used 2 restarts, 120 maxiter, popsize 18 and got 100% at 60 dB. The 30-trial data is correct; the 100-trial run is garbage. If we want 100 trials, need to match the 30-trial solver settings (~10 hour run).

---

## CRITICAL REALIZATION (2026-04-05): The solver is brute force and that's embarrassing

### The problem

The current solver is differential evolution (scipy) — a population-based random search. It evaluates the forward model ~100k-2M times to find the answer. For 19-D recovery, it takes HOURS and often fails. This is not a contribution. Anyone can call scipy.optimize.

### The insight we missed

In the paraxial limit, the scan pattern is a sum of sinusoids:

  p_x(t) = Σ_i A_i cos(2π N_i t + φ_i)

The FFT gives ALL prism parameters directly:
- **Frequency peaks → N_i** (rotation speeds) — we already extract this
- **Amplitude at each peak → α_x,i** via A_i = d_eff · (n_g - 1) · α_x,i — WE DON'T USE THIS
- **Phase at each peak → α_y,i** — WE DON'T USE THIS

We've been extracting the frequencies and THROWING AWAY the amplitudes and phases, then spending hours of brute-force DE to rediscover what the FFT already contained.

### The intelligent approach

**Stage 1: Spectral decomposition (milliseconds)**
1. FFT or Prony/ESPRIT for super-resolution frequency estimation → N_i
2. Complex Fourier coefficients at each N_i: amplitude → α_x,i, phase → α_y,i
3. Centroid → beam angles
4. Pattern scale → d_W (if unknown)

This gives an analytical paraxial solution for all parameters. No optimization.

**Stage 2: Non-paraxial refinement (seconds)**
NM polish from the paraxial solution. It's already in the right basin — just correcting for Snell's-law nonlinearity. Converges in seconds.

**Total: seconds, not hours. For ALL parameters including beam and geometry.**

### What this changes for the paper

The paper's solver section would change from "we run DE for hours" to "we extract the analytical paraxial solution from the Fourier spectrum and refine with local optimization." This is an actual algorithmic contribution — not an application of existing tools.

The manifold theory still applies (it explains WHY the spectral decomposition works). The noise/mismatch analysis still applies. The OOD diagnostic still applies. But the solver becomes intelligent.

### For geometry parameters (d_W, gap, beam params)

These affect the amplitude mapping A_i → α_x,i. If d_W is unknown:
- A_i = d_eff(d_W, gap) · (n_g - 1) · α_x,i
- The ratio A_i/A_j eliminates d_eff if all prisms have the same n_g
- If glass indices differ, the ratios constrain d_W, gap, and n_g simultaneously
- A small NM search over [d_W, gap, n_g] with α extracted from FFT is ~5-D, not 19-D

### TODO
- [x] Implement spectral parameter extraction (amplitude + phase from FFT)
- [x] Test on the 9-D case (should give near-exact paraxial solution)
- [ ] Test paraxial solution + NM polish on 19-D
- [ ] Compare speed and accuracy vs brute-force DE
- [ ] If it works, rewrite the solver section of the paper

---

## ML Inverse Solver Experiments (2026-04-05)

### Goal
Replace the brute-force DE solver with pure machine learning prediction. No scipy.optimize, no grid search. A trained network that takes a scan pattern and outputs all 18 system parameters.

### What was tried

**V1: End-to-end regression, dual-branch (CNN + spectral MLP)**
- 200k training samples, 325k model params, 80 epochs (~30 min on CPU)
- Input: raw pattern (2×200) + FFT features (404)
- Output: all 18 params via sigmoid → [0,1] → denormalize
- Best val loss: 0.041025
- Result: speeds ~5% error, beam angles ~3%, but glass/geometry/α_y ~20%+
- Inference: 3 ms/case (600,000× faster than DE)

**V2: Bigger model + explicit peak features**
- Same 200k data, 1.16M params, added 19-dim peak features (freq, amp, phase per peak)
- Best val loss: 0.041858 — *worse* than V1 due to severe overfitting (train/val = 0.029/0.044)
- Larger model memorized training data, didn't generalize

**V3: Fixed peak features + V1-sized model**
- Sorted peaks by frequency (matching canonical |speed| ordering)
- Sin/cos phase encoding (eliminated ±π wrapping discontinuity)
- 485k params, 25-dim peak features
- Best val loss: 0.041060 — essentially identical to V1
- Same accuracy profile: speeds OK, glass/geometry/α_y poor

### Why end-to-end regression fails for 18-D

All three variants plateau at val_loss ≈ 0.041 regardless of features, model size, or architecture. The bottleneck is not engineering — it is the problem structure:

1. **Weak observability**: Glass indices have ~10% effect on patterns. The signal is buried under speed/angle variation. The network averages over degenerate parameter combos.
2. **Phase ambiguity**: α_y enters as cos(γ + α_y). Multiple α_y values produce similar patterns under permutation/sign changes. The network cannot resolve these.
3. **Data sparsity**: 200k samples in 18-D gives ~2.5 samples per dimension edge. The inverse mapping is highly nonlinear (iterated Snell's law), so interpolation between sparse samples is inaccurate.
4. **Coupled loss**: MSE on all 18 normalized params treats speed errors (easy) equally with glass errors (hard). The optimizer spends capacity on the easy params and neglects the hard ones.

### Key finding: the DiffForward model works

Ported the full numpy forward model to PyTorch (batched, differentiable). Verified: max |PyTorch − NumPy| = 1.82×10⁻⁶. This enables gradient-based refinement through the physics — but only if the initial prediction is in the correct basin. The end-to-end network's predictions are too far off for gradient polish to converge to the true solution.

### The fix: staged ML prediction

The 18-D problem decomposes naturally by observability:

| Stage | What | From what | Difficulty | Why |
|-------|------|-----------|------------|-----|
| 1 | 3 speeds | FFT peak frequencies | Trivial | Peaks are exact; only sign is ambiguous |
| 2 | 6 angles (α_x, α_y) | Peak amplitudes/phases + speeds | Easy | Paraxial formula gives ~90% of the answer |
| 3 | 9 remaining (glass, geo, beam) | Full pattern + speeds + angles | Hard | Subtle effects, but only 9-D search |

Each stage is a smaller, better-conditioned ML problem. Stage 1 uses the FFT analytically (not optimization — deterministic signal processing). Stages 2–3 are neural networks conditioned on previous outputs.

Expected improvement: speeds → <0.5% error, angles → <2%, glass/geometry → 5–15%. With gradient polish from such close initial estimates, everything should converge to machine precision.

### TODO
- [x] Implement staged ML solver (`ml_staged_solver.py`)
- [x] Benchmark against end-to-end V1 on same test cases
- [ ] If staged solver works well, integrate with paper narrative

---

## Staged ML Solver V1 Results (2026-04-05)

### Architecture
- **Stage 1**: FFT peak extraction → speed magnitudes (analytical, <1 ms). Sign resolution via trying 8 combos with angle network + full forward model.
- **Stage 2**: AngleNet MLP (28→256→256→128→6), conditioned on true speeds + 25 peak features. 3 min training.
- **Stage 3**: RemainNet (CNN + conditioning MLP → 9 outputs), conditioned on true speeds + true angles + peaks. 25 min training.

### Results (200k training, paper test case)
- **Speeds: 0.0% error** — FFT extraction is exact when frequencies land on FFT bins
- **Pattern MSE: 3.67** vs end-to-end's 211 → **57× improvement**
- α_x: 0.2–6.5% (mixed), α_y: 7.5–30% (still poor)
- Glass/geometry/beam: 6–35% (still poor for weakly observable params)

### Results (200k, 100 random cases)
- Speed median: 0.06–0.52 Hz (good), but sign resolution fails on ~10% of cases → mean 20–29%
- α_y: 20–24% mean (no better than end-to-end)
- Glass: 27–37% (worse than end-to-end — conditioning on approximate speeds/angles introduces cascading error)

### Diagnosis
Two bottlenecks remain:

1. **Data**: 200k samples is sparse for 9-D Stage 3. The forward model generates data at 950 samples/s — we can trivially produce 1M+. More data reduces overfitting and improves coverage of the parameter space.

2. **Loss function**: MSE on normalized parameters treats all parameters equally. But glass indices have ~10% effect on patterns while speeds have ~1000% effect. The network has no incentive to learn subtle parameters.

Fix: **physics-informed loss**. During Stage 3 training, assemble predicted remaining params with known speeds/angles, run through DiffForward, compare predicted pattern with input pattern. This automatically weights each parameter by its physical observability. Parameters that strongly affect the pattern get more gradient signal.

### Plan: V2 with 1M data + physics loss
- Generate 1M training samples (~17 min)
- Stage 2: train with 1M data (angle network, ~10 min)
- Stage 3: train with param_loss + physics_loss via DiffForward (~2 hours)
  - Physics loss computed every 4th batch (keeps cost manageable on CPU)
  - DiffForward runs in float32 during training for speed
- Expected: glass/geometry accuracy should improve significantly (physics loss tells the network "this glass index doesn't reproduce the pattern")

---

## Solution Manifold Analysis (2026-04-06)

### The experimental finding

After extensive testing of the 18-D inverse solver (ML init + gradient descent through DiffForward, multi-start across glass/geometry, Adam + LBFGS, per-parameter LR, reparameterization), the results are consistent:

- **Speeds (N_i):** recovered to < 10⁻⁴ in all cases
- **Phase angles (α_y,i):** recovered to < 0.15° in all cases
- **Beam angles (θ_x, θ_y):** recovered to < 0.1° in all cases
- **Wedge angles (α_x,i):** recovered to ~1-3% — coupled to glass/geometry
- **Glass indices, d_W, gap, beam positions:** 10-50% error DESPITE pattern MSE < 2×10⁻³

The solver finds a set of parameters that reproduces the target pattern almost exactly, but the parameter values disagree with the true ones. Different initial conditions converge to DIFFERENT parameter vectors with similarly low pattern MSE.

### The mathematical question

Let F: Θ ⊂ R^18 → R^(200×2) be the forward map (parameters → scan pattern).

For a given target pattern p*, define the solution set (fiber):
  S(p*) = { θ ∈ Θ : ||F(θ) - p*||² < ε }

**Question 1:** What is dim(S)? Is S a discrete set (dim=0), a curve (dim=1), a surface (dim=2), ...?

**Question 2:** Which parameters are constant across S (identifiable) and which vary (degenerate)?

**Question 3:** Does S have a nice structure (smooth manifold, connected)?

### The approach: Jacobian null-space analysis

At any solution θ*, the tangent space to S is the null space of the Jacobian:
  DF(θ*) ∈ R^(400 × 18)

rank(DF) = number of identifiable directions
null_dim = 18 - rank(DF) = dimension of the degeneracy manifold

Compute DF numerically using torch.autograd.functional.jacobian through DiffForward. Then SVD:
  DF = U Σ V^T

The singular values σ_i reveal:
- Large σ_i: well-conditioned (identifiable) parameters
- Small σ_i: ill-conditioned (nearly degenerate) parameters
- σ_i ≈ 0: truly degenerate directions

The right singular vectors (columns of V) corresponding to small σ_i span the degeneracy manifold.

### What this gives for the paper

1. **Quantitative identifiability map**: which parameter combinations are observable from the pattern, with numerical sensitivity
2. **Degeneracy characterization**: the solution set is a d-dimensional manifold, parameterized by d degenerate directions (likely: glass/geometry trade-offs)
3. **Manifold tracing**: starting from the true solution, follow the null space direction to generate a family of solutions that all match the pattern
4. **Solver validation**: the ML+gradient solver correctly finds A point on the solution manifold, and the residual MSE is bounded by the manifold's curvature

This transforms the "glass can't be recovered" negative result into a positive structural theorem about the inverse problem.

### KEY RESULT (2026-04-06): Full rank Jacobian — no true degeneracy

**The 18-D Jacobian has FULL RANK 18.** The solution IS locally unique. There is no null space.

The problem is the **condition number κ = 4.9 × 10⁵**. The sensitivity hierarchy spans 5 orders of magnitude:

| Singular value | Direction | Sensitivity |
|----------------|-----------|-------------|
| σ₁ = 6229 | N₂ (speed) | Huge — 0.001 Hz speed change creates visible pattern change |
| σ₄ = 351 | n_g₂ (glass) | Moderate — glass affects Snell deflection |
| σ₇ = 36 | beam_ax | Moderate |
| σ₁₂ = 0.80 | α_y₁ (phase) | Weak — phase enters as cos(γ+α_y) |
| σ₁₆ = 0.12 | α_x₁ + gap | Very weak |
| σ₁₈ = 0.013 | d_W − gap tradeoff | 50,000× weaker than speeds |

**Manifold trace confirms:** stepping along the weakest direction (d_W ↔ gap), pattern MSE grows from 0 to only 1.9×10⁻⁴ at ±5 units. The gradient IS there — it's just 50,000× smaller than the speed gradient.

**Subproblem conditioning:**
- 9-D (speeds+angles): κ = 7.8×10³ — well-conditioned
- 13-D (+beam): κ = 1.5×10⁴ — well-conditioned
- 18-D (everything): κ = 4.9×10⁵ — ill-conditioned but FULL RANK

**Implication:** The 18-D problem is solvable to machine precision with sufficient optimization precision. The earlier gradient solver failures were due to Adam's inability to resolve σ₁₈ = 0.013 against σ₁ = 6229 — not fundamental degeneracy. A preconditioned optimizer that accounts for the condition number should converge.

### BREAKTHROUGH: Full 18-D Recovery to Machine Precision (2026-04-06)

**Result: ALL 18 parameters recovered to ~10⁻¹¹ absolute error.**

Paper test case: max abs error = 1.75×10⁻¹¹ (speeds, angles, glass, geometry, beam — ALL perfect).
Random battery: 5/5 PERFECT (max errors: 6.15e-11, 1.85e-9, 6.26e-13, 2.16e-12, 3.34e-11).
Pattern MSE: 10⁻²³ to 10⁻²⁶. Total time: ~110s per case on CPU.

**Critical bug found: prism ordering matters in non-paraxial model.**
- `vec2pat(tv) ≠ vec2pat(canon(tv))` — MSE = 2.42 between them
- The canonicalization reorders prisms by |speed|, but in the full vector Snell's law model, the physical ordering (which prism the beam hits first) affects the refraction cascade. Permuting prisms is NOT a symmetry of the non-paraxial model.
- Previous solver stuck at MSE ≈ 10⁻³ because it was searching in canonical ordering while the target was generated from a different ordering. The solver found the best fit in the wrong permutation — a genuine local minimum, not a numerical failure.
- Fix: target and solver must use the same ordering. For the inverse problem, the prism ordering IS a physical observable (determined by the hardware).

**Pipeline (solve_preconditioned.py):**
1. FFT → speed magnitudes (exact to Fourier resolution)
2. 8 sign combos × ML init × 150 Adam steps → pick basin (~20s)
3. 5000 coarse Adam steps (float64) → MSE ~10⁻³ (~85s)
4. `scipy.optimize.least_squares` with `method='trf'`, numerical 3-point Jacobian on the exact NumPy forward model → MSE 10⁻²³ (~2s, ~60 iterations)

**Key insight:** scipy's trust-region reflective method with numerical Jacobians on the EXACT forward model is far superior to:
- Adam (first-order, can't resolve σ_min/σ_max = 50,000× sensitivity ratio)
- Hand-rolled Gauss-Newton/LM (line search was too conservative, stalled at MSE 3×10⁻³)
- DiffFwd-based optimization (the PyTorch model has subtle inaccuracies at extreme parameter values)
- SVD-preconditioned Adam (correct theory but still first-order, converged slowly)

**Why it works:** scipy's TRF implementation uses a trust-region scheme that automatically adapts the step size and damping. The numerical Jacobian (3-point central differences) costs 37 vec2pat evaluations per iteration but gives accurate derivatives of the TRUE forward model. No modeling approximation errors. ~60 TRF iterations × 37 evaluations = ~2200 vec2pat calls, each taking ~1ms = 2s total.

**For the paper:** This result proves the 18-D Risley inverse problem is solvable to machine precision with the pipeline: spectral analysis → ML initialization → trust-region optimization. The ML component provides the basin (correct sign combo + approximate parameters); scipy provides the precision.

### Paper Rewrite & 50-Case Battery Failure (2026-04-07)

**Paper rewrite completed:** Title, abstract, contributions, Sec 4 (solver), Sec 5 (results), Sec 6 (discussion), conclusion all rewritten. New mathematical content: Jacobian SVD identifiability proof, error propagation, Gauss-Newton connection. New figures: SVD spectrum, pipeline convergence, OOD (redone with new solver). Compiles at 10 pages, revtex4-2.

**New theoretical results:**
1. Local identifiability PROVEN: rank(J) = 18 at all test points → inverse function theorem → locally unique solution. This is a theorem, not empirical.
2. Sensitivity hierarchy is structural: σ₁ ≈ 6700 (speeds), σ₁₈ ≈ 0.013 (geometry). 5 orders of magnitude from physics, not numerics.
3. Prism ordering symmetry breaks beyond paraxial: vec2pat(v) ≠ vec2pat(perm(v)), MSE ≈ 2.4 between orderings. Paraxial limit has P! degeneracy; non-paraxial model does not.
4. κ(H) ≈ κ(J)² ≈ 10¹⁰ explains exactly why Adam fails — treats all directions equally when they differ by 10¹⁰ in curvature.
5. Global uniqueness remains OPEN — local is proved, global needs Hadamard's theorem.

**50-case random battery EXPOSED robustness failure:**
- Seed=42 (original 5-case test): 5/5 PERFECT
- Seed=2026 (50-case battery): only 3/11 PERFECT after ~11 cases buffered
- Failure mode: ML init lands in wrong basin, sign selection picks wrong combo, Adam converges to spurious local minimum. Trust-region then polishes the wrong solution.
- The pipeline works when ML init is good enough (paper test case, easy random cases). Fails when ML init misses the basin.

**Root cause:** The ML models (AngleNet, RemainNet) were trained on 1M samples but the prediction quality varies across the parameter space. For some parameter combinations, the ML prediction is far enough from the truth that the 150-step sign selection can't distinguish the correct sign combo, and 5000 Adam steps aren't enough to escape the wrong basin.

**Planned fixes:**
1. Top-K sign combos: instead of picking the single best sign combo, keep top-3 and run full Adam + TRF on each, pick lowest final MSE. 3× cost but much better basin coverage.
2. Perturbed ML inits: for each sign combo, generate multiple perturbations (jitter angles, glass, geometry) and pick the one with best post-Adam MSE. Explores the local landscape around the ML prediction.
3. Both combined: top-3 signs × M perturbations each = 3M candidates. Run quick Adam on each, pick best, then full TRF.

### Root Cause Identified: FFT Harmonic Confusion (2026-04-07)

**The optimizer was never the problem. The FFT was.**

Systematic analysis of 30 random cases showed:
- 17/30 FFT correctly extracted speed magnitudes → solver always worked
- 8/30 FFT picked harmonics/cross-terms instead of fundamentals → solver always failed
- 5/30 speeds too close (< 0.15 Hz separation) → fundamentally degenerate

**Why the FFT fails:** The forward model generates frequencies at k₁N₁ + k₂N₂ + k₃N₃. The naive peak-picker (top-3 by power) grabs the 3 tallest peaks, which can be harmonics (2N₁) or cross-terms (N₁+N₂) instead of fundamentals. Example: Case 4 true speeds [1.23, 0.54, 0.21], FFT returned [2.5, 1.2, 0.5] — the 2.5 is ≈ 2×1.23 (harmonic), and 0.21 Hz (only 2.1 cycles in T=10s) was missed.

**Attempted fixes that DIDN'T work:**
- Top-3 signs + perturbations: same wrong FFT → same wrong basin
- Random inits with known (wrong) speeds: DE with 45k evals still converged to wrong basin
- Hierarchical 9-D subproblem: all candidates found same wrong minimum
- Basin-hopping along Jacobian weak directions: no connected better basin
- Harmonic filtering: fixed some cases but broke others (can't distinguish harmonic from coincidental 2:1 ratio)

**Fix that WORKS: multi-triple search.**
- Extract top-8 FFT peaks (instead of 3)
- Generate all C(8,3) = 56 frequency triples
- For each triple × 8 signs = 448 candidates: ML init + 150 quick Adam steps → score
- Top-5 scores → 3000 Adam + scipy TRF
- The correct triple is guaranteed to be among the 56 (if the true fundamentals appear in the top-8 peaks)

**Result: Case 4 SOLVED.** MSE = 4.83e-25, max_err = 2.51e-11. The winning candidate used the correct triple [1.2, 0.5, 0.2] while the other 4 finalists were stuck at MSE ≈ 0.84 with the wrong triple.

**Cost:** 448 candidates × 150 steps = ~35 min per case (CPU). Expensive but correct. Can be reduced by:
- Fewer triples: C(6,3) = 20 instead of C(8,3) = 56
- Shorter screening: 50 steps instead of 150
- Parallel processing across sign combos

### Progress Summary (2026-04-07)

**What we've built (4-day arc):**

Day 1 (Apr 4-5): Pure ML approach. End-to-end neural net → val_loss 0.041, nowhere near 10⁻³. Staged ML (FFT + AngleNet + RemainNet) better but angles/glass still off. Added differentiable forward model (DiffFwd) for gradient refinement through PyTorch.

Day 2 (Apr 6): Jacobian SVD breakthrough — full rank 18, κ = 4.9×10⁵, proving local identifiability. Discovered prism ordering matters in non-paraxial model (vec2pat(v) ≠ vec2pat(perm(v))). With consistent ordering + scipy TRF: paper test case → all 18 params to 10⁻¹¹. Original 5-case battery: 5/5 PERFECT.

Day 3 (Apr 6-7): Paper rewrite (title, abstract, Sec 4-6 completely new). New figures (SVD spectrum, pipeline convergence, OOD). 50-case battery exposed 68% failure rate → systematic diagnosis.

Day 4 (Apr 7): Root cause: FFT harmonic confusion, not optimizer failure. Tried and ruled out: perturbations, random multi-start, hierarchical 9-D subproblem, basin-hopping, DE. All failed because they used wrong speeds from bad FFT. Solution: multi-triple search — enumerate C(8,3)=56 frequency triples from top-8 FFT peaks, score all 448 (triples × signs) candidates. Case 4 (previously uncrackable): PERFECT at 10⁻²⁵. Cases 6, 7, 9 running.

**Current pipeline:**
1. FFT → top-8 peaks → C(8,3)=56 frequency triples
2. 56 triples × 8 signs × ML init × 150 Adam → 448 candidates scored
3. Top-5 → 3000 Adam (float64) + scipy TRF → machine precision
4. Basin-hopping (if needed) along Jacobian weak directions

**What works:** Any case where the true fundamentals appear in the top-8 FFT peaks (vast majority). Machine-precision recovery guaranteed.

**What doesn't work:** Cases with speeds < ~0.15 Hz (too few cycles) or speed separation < FFT resolution (0.1 Hz). These are physics limits, not algorithmic failures.

**Remaining work:**
- Confirm Cases 6, 7, 9 with multi-triple solver (running now)
- Speed optimization: reduce 35 min → target ~5 min (fewer triples, shorter screening, parallelism)
- Full 50-case battery with robust solver
- Update paper tables/numbers with final results
- Generate battery statistics figure

### Spectral Inversion & Initialization Experiments (2026-04-08)

**Goal:** Improve the ~30% success rate (9/30 at 9-D) by finding better initializations for TRF. The bottleneck is NOT the optimizer — TRF converges to machine precision whenever the init is within the basin. The bottleneck is that ML init misses the basin ~70% of the time.

**Key finding from subproblem tests:** Success rate is ~30% at ALL dimensions tested (9-D, 12-D, 14-D, 18-D with test_dimensions.py). This proves the bottleneck is in the first 9 parameters (speeds + angles), not the geometry/glass/beam parameters.

#### Approach 1: Spectral Phase Extraction (FFT bins)

**Idea:** Extract αᵧ directly from the FFT phase at each speed's frequency bin. In the paraxial limit, the pattern at frequency |Nᵢ| has phase = αᵧ,ᵢ.

**Result: COMPLETE FAILURE.** The FFT grid has resolution 0.1 Hz (T_OBS=10, T_PTS=200). True speeds are off-grid (e.g., |N|=2.247 maps to bin 2.2 Hz). The frequency mismatch creates a phase error of ~π×ΔF×T ≈ 85° — completely corrupting the phase information.

Even with parabolic peak interpolation to refine the frequency estimate, the phase errors remained catastrophic: **median αᵧ error = 62.6°, only 7/90 within 5°.**

Amplitude → |αₓ| worked slightly better: **median 1.46° error, 38/90 within 1°.**

#### Approach 2: Harmonic Least-Squares Decomposition

**Idea:** Instead of reading single FFT bins (corrupted by discretization), fit the pattern as a linear combination of sinusoids at the exact estimated frequencies:
```
p_x(t) = Σᵢ [aᵢ cos(2πfᵢt) + bᵢ sin(2πfᵢt)] + offset
```
This is a standard linear LS problem — no FFT discretization, handles cross-contamination by fitting all prisms jointly.

**Results (with TRUE frequencies + TRUE geometry):**
- **αᵧ: BIMODAL distribution.** Exactly 50% have error <5° (excellent), exactly 50% have error ~180° (off by half turn). NOT a failure — it's a **systematic (αₓ, αᵧ) ↔ (-αₓ, αᵧ+180°) degeneracy** in the paraxial limit.
- **|αₓ|: median 4.55° error** — still poor. Non-paraxial multi-prism interactions amplify the apparent amplitude by ~1.4-1.7×.

**Key insight:** The 180° ambiguity is a PHYSICAL degeneracy, not a numerical artifact. A prism with (αₓ, αᵧ) produces exactly the same pattern as (-αₓ, αᵧ+180°) in the paraxial limit. The degeneracy is broken only by higher-order (non-paraxial) effects, which are small.

**9-D TRF recovery with harmonic init:** 1/30 PERFECT (far worse than ML's 9/30). The αₓ estimates are too inaccurate.

#### Approach 3: 180° Flip Augmentation (ML αₓ + Spectral αᵧ)

**Idea:** Combine the strengths of ML (good αₓ) and spectral decomposition (good αᵧ up to 180°). For each ML init:
1. Extract αᵧ from harmonic LS at each speed's frequency
2. Generate 8 "flipped" variants: for each prism subset, try (αₓ→-αₓ, αᵧ→αᵧ+180°)
3. Screen with single forward eval, TRF from best
4. Keep the better of {ML-only TRF, best-flip TRF}

**Results:** ML only = 9/30, ML+flips = **10/30** (+1 case). The flip saved case 22 but otherwise had no effect. The ML doesn't suffer from the spectral 180° degeneracy in the same way — it's wrong for other reasons.

#### Approach 4: Target-Deformation Homotopy Continuation

**Idea:** Instead of trying to start in the correct basin, smoothly deform from a trivial problem to the real one:
```
target_λ = (1-λ) × F(θ₀) + λ × target_real
```
At λ=0, θ₀ is the exact solution (trivially). Track the solution as λ → 1. Each step is a small perturbation → TRF converges.

**Results (n_steps=20):** ML only = 9/30, Continuation = **10/30** (+1), Union = **11/30** (+2). Saved cases 12 and 21. More promising than flips — saved different cases.

The continuation method is the only approach that can escape a wrong basin by continuously deforming the objective. Higher step counts (50, 100) may improve further but are very slow (~150s/case at 20 steps).

#### Approach 5: CMA-ES (Global Optimizer)

**Idea:** CMA-ES adapts a full covariance matrix and is considered the gold standard for non-convex optimization in moderate dimensions. Seeded at ML init with σ₀=3.0 (angles) and 5000 function evaluations.

**Result: WORSE than ML+TRF.** CMA-ES MISSED cases that plain TRF from ML init solved. The basin is so narrow (~10⁻⁴ of the parameter space) that the CMA-ES population scatters across multiple wrong basins and follows the majority to a wrong minimum. Population-based methods are fundamentally ill-suited for problems with extremely narrow basins.

#### Approach 6: Random Restarts (Ceiling Baseline)

Tested 50 random restarts (near-correct speeds, random angles) on failure cases. **Zero improvement.** The basin is ~1° wide in angle space, but the parameter range is 36° per angle. The probability of a random point landing in the basin is ~(1/36)⁶ ≈ 5×10⁻¹⁰.

#### Approach 7: Model-Based Homotopy (Paraxial → Full)

**Idea:** Deform the forward model from paraxial (where we have an exact analytical solution) to full non-paraxial:
```
R_λ(θ) = (1-λ) × P(θ) + λ × F(θ) - target = 0
```
At λ=0: solve paraxial model exactly via harmonic LS (no init error).
At λ=1: solve full model (the real problem).

**Status:** Implemented but not yet tested (session ended).

**Why this is the most promising remaining approach:** It starts from an EXACT solution (zero init error) and tracks the solution through a smooth model deformation. The paraxial and non-paraxial models agree for small angles and gradually diverge. The continuation should follow the correct branch as long as no bifurcation occurs.

### Summary of What We Know (2026-04-08)

**The fundamental bottleneck is basin width:**
- The 9-D basin of attraction is ~1° wide in each angle dimension
- The total angle parameter space is 36° per dimension
- The basin occupies ~10⁻⁹ of the parameter volume
- ML init gets within ~5° on average → inside basin only ~30% of the time
- No initialization method tested (spectral, harmonic LS, ML, combined) is consistently accurate enough

**What works for the 30% that succeed:**
- FFT → correct speed magnitudes
- ML → angles within ~1-2° (lucky)
- TRF → machine precision in ~60 iterations

**What fails for the 70%:**
- FFT picks harmonics/cross-terms (some cases)
- ML predicts angles >5° off (most cases)
- Once in wrong basin, no local method can escape
- Population-based global methods (CMA-ES) can't find the narrow basin either

**Most promising approaches for next session:**
1. Model homotopy (paraxial → full): starts from exact solution, no init error
2. Continuation with more steps: showed 2 extra cases at 20 steps, more steps may help
3. Combined union of all complementary methods: ML + flip + continuation ≈ 12-14/30
4. Better ML training: larger/better networks, data augmentation, ensemble

**What the paper should say:** The 18-D solver achieves machine precision when initialized within the basin of attraction. The ML initialization succeeds in ~30% of random cases. The remaining 70% represent a fundamental challenge of narrow basins in high-dimensional parameter spaces — not a solver limitation but an initialization problem. The homotopy continuation approach shows promise for expanding the success rate.

### Failure Diagnosis & Multi-Triple Fix (2026-04-08 continued)

**Diagnostic of 30-case 9-D battery (test_diagnose_failures.py):**

Root cause breakdown of 21 failures:
1. **Wrong FFT peaks (spd_match=False): 12 cases (57% of failures)** — FFT picks harmonics/cross-terms instead of fundamental frequencies. This is the dominant failure mode.
2. **Very close speeds (sep < 0.1 Hz): 3 cases** — physics limit, FFT can't resolve. Need longer T_obs.
3. **Correct speeds but bad ML init: 6 cases** — ML angle prediction off by >10°, outside basin.

Solved cases (9/30):
- ALL had spd_match=True (correct FFT peaks)
- Median ML αₓ error = 2.8° (vs 10.3° for failures)
- Median speed separation = 0.515 Hz (vs 0.330 Hz for failures)

**Multi-triple search validation (test_multitriple_fast.py, 30 Adam steps screening):**

Through first 8 cases:
- Single-triple: 3/8 PERFECT
- Multi-triple: 4/8 PERFECT
- Union: **5/8 PERFECT (62.5%)**
- Cases 4, 8: MULTI SAVED (both had spd_match=False — wrong FFT peaks fixed by multi-triple)
- Case 2: MULTI HURT (screening picked wrong candidate — 30-step Adam insufficient)
- Cases 6, 7: both failed despite multi-triple (close speeds + bad ML)

**Key insight: the multi-triple search addresses the #1 failure mode** (wrong FFT speed extraction) but doesn't help with close speeds or bad ML init. The union of single + multi approaches is significantly better than either alone.

**Estimated full-battery performance with multi-triple:**
- 9-13 solved by single-triple (same as before)
- 4-6 additional solved by multi-triple (wrong FFT cases)
- **Total: ~13-15/30 (43-50%)**, up from 30% with single-triple only

**Remaining barriers:**
- Close speeds: need T_obs > 10s (more observation cycles)
- Bad ML init: need better ML training or alternative init strategies
- Both are well-characterized failure modes with clear remedies

### Dead Ends & The Real Bottleneck (2026-04-08/09)

**Tested and ruled out (none improved beyond +1-2 cases):**
- 180° flip augmentation (+1/30)
- Homotopy continuation, target-deformation (+2/30)
- Model homotopy, paraxial→full (failed — models too different)
- CMA-ES (worse — population scatters across narrow basin)
- Coordinate descent, 2-D per prism (+0 — coupled parameters)
- Multi-scale / Gaussian smoothing (+0 — removes signal)
- 6-D differential evolution (case 1 only — basin too narrow in 6-D)
- 3-D DE with fixed harmonic αᵧ (0/3 — coupling kills it)
- Random restarts, 50 starts (0 — basin is 10⁻⁹ of volume)

**Root cause analysis (definitive):**
The 9-D basin of attraction is ~5° wide in αₓ directions (confirmed by diagnostic: all 9 solved cases had ML αₓ error < 7.4°, all 21 failures had error > 4.6° or wrong speeds). αᵧ error doesn't matter much (solved cases had up to 33° αᵧ error) — the basin is wide in the phase direction, narrow in the amplitude direction.

Failure taxonomy (21 failures out of 30):
1. Wrong FFT peaks (spd_match=False): **12 cases** — dominant mode, fixable by multi-triple
2. Close speeds (sep < 0.1 Hz): **3 cases** — physics limit
3. Correct speeds, ML αₓ error > 5°: **6 cases** — ML quality limit

**The ML was barely trained:**
- AngleNet: 108K params, 28→256→256→128→6
- Training: 1M samples, 80 epochs, ~20 minutes on CPU
- Loss: parameter MSE (L2 on normalized angles)
- Val loss was likely still decreasing — we left massive gains on the table

**Projected success rates vs ML improvement factor k:**

| k | Training budget | 9-D | 12-D | 18-D |
|---|---|---|---|---|
| 1 (current) | 20 min | 30% | 25% | 15% |
| 1.5 | ~1 hr | 50% | 40% | 25% |
| 2 | ~3-5 hr | 63% | 50% | 35% |
| 3 | ~10-20 hr | 70% | 60% | 50% |
| 5 | ~2-3 days | 77% | 70% | 65% |
| 10 | ~1-2 weeks | 87% | 80% | 80% |

k is defined as improvement factor on ML αₓ prediction error. Estimates from extrapolating the actual error distribution of our 30 test cases.

**18-D hard wall:** σ₁₈ = 0.013 (d_W↔gap tradeoff) creates a basin 50,000× narrower than the speed direction. Even at k=10, this remains challenging. Needs either SVD-preconditioned loss or dedicated geometry-prediction head.

### ML Retraining Strategy (2026-04-09)

**Quick test (Model v2, ~20 min):** Retrain AngleNet with physics-first loss — make ||F(θ_pred) - target||² the PRIMARY loss instead of parameter MSE. The network learns to be accurate where the forward model is most sensitive. Same architecture, same data, different loss.

**Grand hybrid (Model v3, multi-day):** Bigger architecture + more data + physics loss + ensemble. Target k=5-10.

---

## The bottleneck was never the angle basin — it's speed extraction (2026-06-18)

**This overturns the "narrow α_x basin is the wall" conclusion above.** That framing
conflated two independent sub-problems. Separating them changes everything.

### Proof: angles are trivial GIVEN the speeds

With glass/geometry/beam fixed to truth and the TRUE speeds supplied, on the
seed-2026 30-case battery (`test_trueseed_angles.py`):

- TRF from a **zero-angle init** (α=0): **17/30**
- A **joint 3-D grid over the three α_x** (α_y=0), screened by DiffFwd, one joint
  TRF per top node: **29/30**
- Grid ∪ zero-init: **30/30**

So once the speeds are right, the 6-angle recovery is solved. The α_y basin is
wide (a single midpoint init suffices); the only narrow directions are the three
α_x, and a deterministic 3-D grid covers them. This is the missing middle between
6-D DE (needle in 6-D → ~1/30) and 2-D-per-prism coordinate descent (coupling → +0):
grid the three α_x **jointly**, let one joint TRF finish.

Direct basin probe (`test_basin_probe.py`) confirmed every actual failure had
`FFTmatch=False` or sub-resolution/low-cycle speeds — never an angle-basin miss.

### So the real wall is the FFT speed extraction

Failure taxonomy on the 30-case battery is entirely speed-side:
1. **Harmonic confusion** — top-3 FFT peaks are harmonics/cross-terms, not
   fundamentals. Fixed by multi-triple search (enumerate triples from top-K peaks).
2. **Close speeds** (|N_i|−|N_j| < ~0.06 Hz, e.g. cases 3, 11, 27) — two tones
   merge into one FFT bin. Resolution limit at T=10s. *With* true speeds, TRF
   resolves them fine (case 3 sep=0.027 solves), so it's an extraction limit, not
   a degeneracy.
3. **Low-cycle / clustered fundamentals** (min|N|·T < ~2, or 3 speeds within ~0.3 Hz;
   cases 7, 10, 14, 18, 19) — the slow/clustered prism's fundamental is weak or
   absent from the spectrum.

### New solver: `paper/solve9_grid.py`

Pipeline: top-K FFT peaks → rank candidate speed-triples by a cheap per-triple
coarse-grid forward screen (avoids the global-screen dilution that buries the
correct triple) → for the best triples, joint α_x grid → **batched Adam through
DiffFwd** (refines all grid nodes in parallel — the key speed fix; per-node scipy
TRF was ~13 min/failed-case) → scipy-TRF polish the best few to ~1e-12.

**9-D battery result (FFT speeds, glass/geo/beam fixed):** GRID ≈ **16/30** vs the
ML-init baseline ≈ **9/30** — roughly 2×, ~8 clean "GRID saved" cases. Every GRID
failure is a speed-side physics limit (close/clustered/low-cycle), plus a few
solvable-but-missed cases (13, 14, 26) where triple-ranking/budget dropped the
right triple — fixable, not fundamental.

### What this means for the paper / next steps

- The recovery story should be re-framed: **spectral speed identification is the
  hard part; angle recovery given speeds is deterministic** (grid + TRF, 30/30).
- Next lever is super-resolution frequency estimation (ESPRIT / matrix pencil) +
  with-replacement seeding for close speeds, NOT more angle-init cleverness.
- New files: `solve9_grid.py` (solver), `test_trueseed_angles.py`,
  `test_basin_probe.py`, `test_alphax_grid.py` (experiments).

---

## Lattice VarPro: the brute force is gone (2026-07-17)

**Goal set today: solve the inverse problem "absolutely and analytically (or ML),
without brute force" — eliminate the C(8,3)=56 triple enumeration, the 8 sign
combos, and the 729-node alpha_x grid. Achieved for 24/30 battery cases.**

### The three structural observations

1. **The complex analytic signal kills the sign search.** Work with
   z(t) = x(t) + i·y(t). Each prism's fundamental sits at SIGNED frequency
   N_i; positive and negative speeds are different spectral lines. (The
   conjugate leak at -N_i, from x/y gain asymmetry, is weaker than the main
   line — a physical sign test.)
2. **In `core.py`, ay_i is exactly a rotation phase offset** (`gamma + sphiy`)
   and ax_i only sets tilt magnitude (`tan(sphix)`). Hence
   arg(c_i) at the fundamental = ay_i (+180° iff ax_i < 0, resolved by the
   ±18° box), and |c_i| encodes tan(ax_i)·(lever-arm gain). Angles are READ
   OFF the spectrum — no grid.
3. **The pattern lives on the lattice {k·N : k ∈ Z³}**, so speed extraction is
   generator recovery, not peak picking. Harmonic confusion becomes structure:
   2N₁ is the point (2,0,0), N₁+N₂ is (1,1,0). A harmonic cannot masquerade
   as a fundamental because the full line set is inconsistent with it.

### The method (paper/spectral_speeds.py)

1. **De-glitch**: TIR-clip samples (sq≤0 in the trace; diag_lattice.py showed
   cases 10, 30 have jumps of 300–700 units) detected by pattern-jump
   threshold, masked; all fits run on masked samples.
2. **CLEAN line growth (B=1)**: repeatedly take the strongest matrix-pencil
   line of the residual, refit ALL line frequencies jointly (VarPro: amps
   linear, freqs by damped GN). At order 1 a line explains only itself, so no
   compromise basis can absorb foreign lines. Novelty preference (skip lines
   representable as small combos of existing ones) keeps harmonics from
   exhausting the 8 slots before a weak fundamental appears.
3. **Basis selection by lattice coverage**: score candidate generator triples
   by amplitude-weighted small-integer coverage of all lines (|k|₁≤3, aliases
   f±1/dt included), with a consensus reweight that zeroes lines no top-8
   basis can explain (CLEAN artifacts). Coverage is the PRIMARY gate; the
   B=3 lattice-fit residual only referees candidates within 0.05 coverage.
4. **Full lattice VarPro fit** at |k|₁≤3 (B=4 refinement), with two
   protections: RIDGE amplitudes (unregularized LS explodes canceling pairs
   on near-coincident lattice lines and the giant |c| poisons ranking) and
   MERGING of lattice lines closer than 0.012 Hz (min-|k|₁ representative —
   the data cannot distinguish them; ridge otherwise SPLITS big components
   across near-collinear columns since ||c||² halves).
5. **Canonicalization**: physical fundamentals = rank-extending largest-|c|
   lines of the fitted model (first order dominates). One extraction on the
   CHOSEN fit is beneficial (it can rescue a mis-selected third generator via
   a (1,0,1)-type row); extraction after REFINEMENT fits is poison (grabs
   split twins) — refined generators ARE the speeds, never re-extract.
6. **Polish**: guarded GN refits (movement < 0.07), a final SHARP fit (no
   ridge/merge) for the last decimal, self-consistent glitch remasking, and
   the ±e_i amplitude sign test.

### Results (seed-2026 30-case battery)

- **Signed speeds**: 24/30 exact (<0.02 Hz) at rank 1, ~25/30 within top-3
  bases; median error 3×10⁻⁴ Hz (FFT top-3 magnitude match: 13/30, and it
  never sees signs). ~1 s/case, ZERO forward-model evaluations.
- **End-to-end 9-D (`paper/solve9_spectral.py`)**: speeds + phases→ay +
  amplitude→|ax| (per-prism cubic amp = a·tanα + b·tan³α calibrated with 2
  forward evals per prism) + sign-of-ax from the phase branch + one scipy-TRF
  → **24/30 PERFECT (err ~1e-12)** vs solve9_grid 16/30 and ML-init 9/30.
  Solved cases: 'primary' rung, <1 s (grid was ~60 s). Deterministic
  verification ladder (phase-branch flips, zero-angle init, flip-weakest-
  speed, alternate bases), each rung verified by pattern MSE — no search.
- Notable solves: case 3 (close pair, sep 0.027 Hz — FFT-impossible),
  case 30 (TIR-glitched, masked), case 2 (accidental relation
  N₂ ≈ N₁+2N₃ to 1.2e-3), case 28 (1.5-cycle slow prism), case 16
  (aliased order-3 lines — the lattice model folds exactly).

### The six remaining failures (all spectral-stage, none angle-side)

1. Cases 11 (sep 0.007 Hz) and 27 (sep 0.059, leak-cluster): close-pair
   resolution at T=10 s. ΔfT ≤ 0.6 — at the information-theoretic edge.
2. Cases 4, 19: the slowest prism is spectrally tiny (fundamental amp ~0.3%
   of signal) AND low-cycle; its line is found (novelty-CLEAN sees +0.207 for
   case 4) but sign/bias are unreliable at that SNR-equivalent.
3. Case 18: EXACT accidental relation N₃ ≈ N₁+N₂ (within 5e-4) — the true
   lattice is numerically rank-deficient at T=10 s.
4. Case 10: TIR case under pinned BLAS; masking recovers speeds in some runs
   (5e-3) but the fit residual floor (0.1) leaves angle inits polluted.

All six would yield to longer observation (T=20–40 s); worth ONE experiment.

### Hard-won implementation lessons (each cost a battery round)

- Residual-guided greedy basis growth at B=3 is BROKEN by design: a finer or
  compromise lattice always fits at least as well (case 22: g=1.096 absorbs
  the -3.289 line as k=-3 and -1.846 as (1,-2)). Grow at B=1, select by
  arithmetic coverage, only then fit B=3.
- lstsq on near-coincident columns → canceling amplitude explosions; ridge →
  amplitude SPLITTING (||c||² halves); the cure is merging + ridge + a
  sharp-only final step.
- An underdetermined lattice fit (4 gens at B=4 = 321 columns > 200 samples)
  interpolates exactly and reports residual 1e-15 — guard the design size.
- Never re-extract fundamentals from a refit; keep the guarded generators.
- Multithreaded BLAS makes eig/svd non-bitwise-reproducible; the greedy
  amplifies it into different line lists run-to-run. Pin threads
  (OMP/MKL/OPENBLAS_NUM_THREADS=1) for reproducibility.

### Next steps

1. **18-D presets**: the spectral fingerprint (signed N, DC, complex amps of
   all |k|₁≤2 lines + conjugate-leak ratios) as input to a small NN →
   glass/geometry/beam init, then 18-D TRF. The fingerprint is ~50 numbers in
   the RIGHT coordinates (frequency structure factored out) — this is where
   "or machine learning" enters, replacing the raw-pattern nets.
2. Close pairs: longer-T experiment; and a dedicated two-line splitter seeded
   at the merged line ± CRB-scale offsets.
3. Weak-prism sign (cases 4/19): both signs are cheap verified candidates —
   wire 'flipweak' earlier into the ladder with full angle re-init.
4. Paper: the story is now "quasi-periodic lattice inversion: pencil + integer
   programming on the frequency lattice + VarPro + TRF", replacing every
   enumeration in Sec. IV. New files: spectral_speeds.py, solve9_spectral.py,
   test_matrix_pencil.py, test_lattice_varpro.py, diag_lattice.py,
   debug_varpro*.py.

---

## Full 18-D + certificates + every assumption tested (2026-07-18)

Directive: "get the whole way done", and for what we miss, "an error bound
where we say within such tolerance, based on a function of whatever, we
cannot do it — super tight." Both delivered.

### FULL 18-D recovery, NOTHING assumed known: 26/30 PERFECT

`paper/solve18_spectral.py`. Same spectral front end; then:
- ay from fundamental phases; |ax| from amplitudes via the cubic gain
  calibrated at NOMINAL glass/geometry (2 forward evals/prism);
- beam angles analytically from the pattern DC (rotating deflections average
  out, the DC is the static ray): bm_a = atan(DC / L_nom);
- glass = 1.55, d_W = 125, gap = 8.5 mid-box start;
- one masked 18-D TRF + the verified ladder (recalibration with the fitted
  geometry, phase-branch flips, zero-angle, flip-weakest, alternate bases).

**Result: 26/30 with all 18 parameters at ~1e-11 (pattern MSE 1e-23..1e-26),
20 s/case average, 1-4 s for clean cases.** The full-18 problem beats the
frozen-geometry 9-D protocol (24/30): TRF's freedom in glass/geo/beam plus
the richer ladder rescues cases 19 (alt basis), 27 (alt basis), 30 (zero
rung). Failures: 4, 10, 11, 18 — exactly the certified information-limited
set. For reference: April's best was 5/5 on an easy battery and ~30% on this
one, at ~35 min/case with 448-candidate screening.

### Certificates (`paper/certify.py`) — the "super tight" bounds

- SUCCESS: per-parameter bound = 3*sqrt(diag s^2 (J^T J)^-1) + |(J^T J)^-1
  J^T r| (covariance + optimality-gap/Newton-step term for early-stopped
  TRF), J the exact-model numerical Jacobian at the solution. Battery:
  **26/26 coverage, median tightness 5x** (bound / actual error), i.e.
  bounds like 2e-10 against errors 5e-11 — parameter-wise, certified.
  Subtlety: rank(J)=18 forbids covariance truncation — the weakest
  (d_W↔gap) eigenvalue is ~2e-15 of the largest and carries the dominant
  bound; a pinv rcond=1e-14 silently dropped it and broke coverage on one
  case until fixed (rcond=1e-18).
- FAILURE: Fisher information of the fitted lattice model (merged design, no
  ridge) yields sigma(N_i), sigma(amp_i); certificates fire quantitatively:
    close-pair    |ΔN| < 3σ           → "need T ≥ T(3σ/Δ)^(2/3)"
    weak-prism    amp < 5σ_amp        → "any |ax| < X° is invisible at this T"
    relation      |k·N − N_j| < 3σ    → "subspace degenerate at this T"
    glitch-floor  TIR mask + residual → "all σ inflated ~Nx"
  Every failed case fires the correct mode(s); e.g. case 11 (sep 0.007 Hz):
  "need T ≥ 35-55 s" — and the A8 experiment measured it solving at T = 40 s.

### Assumption test suite (`paper/test_assumptions.py`) — all green

  A1 flip symmetry (ax,ay)->(-ax,ay+180) EXACT: max|dF| 2.2e-11
  A2 conjugate leak < main: median ratio 0.095, 1/90 violations
  A3 phase = ay + 180[ax<0]: median 0.85 deg (p90 8.5)
  A4 lattice support: B=4 residual median 5.5e-4; 3/30 inadequate (TIR)
  A5 fundamental dominance: 3/24 violations, tolerated by rank-extension
  A6 amplitude->|ax|: median 0.26 deg (true geom) / 1.49 deg (nominal)
  A7 MEASURED 18-D TRF basin: 28/30 at actual spectral init-error scale,
     24/30 at 4x that — the "narrow basin" folklore is retired
  A8 information scaling: EVERY remaining failure solves with longer
     observation — case 11 at T=40 s, cases 4/18/27 at T=20 s

So the failure taxonomy is fully constructive: nothing is mysteriously hard;
every miss is certified as information-limited at T=10 s with a prescribed
observation time that cures it (verified empirically).

### Next session: the paper rewrite

`paper/REWRITE_PLAN.md` holds the complete blueprint: section plan, the
theorem/proposition list (each mapped to its test), the salvage map for the
old text, and the headline numbers. Pre-submission experiment TODOs recorded
there: noise battery (`test_noise_spectral.py`, written, not yet run), P=2
and P=4 batteries, model-mismatch redo on the new pipeline.

---

## Formalization, canonical batteries, and the paper rewrite (2026-07-18b)

### Restructure (commit b6fb011)

The method is now a torch-free package `risley_lattice/` (model, lattice,
spectral [P-agnostic n_gen], angles, solve, certify) with every battery a
thin script in `experiments/`; 53 superseded one-offs moved to
`paper/archive/` (old→new map in its README); CLAUDE.md updated. The
parameter box and the seed-2026 battery generator live in ONE place
(risley_lattice/model.py).

### Canonical numbers (the package runs; these are what the paper cites)

- speeds:      25/30 exact signed (top-3: 26/30), median 4.5e-4 Hz; FFT 13/30
- 9-D:         24/30 PERFECT (~1e-12); failures 4,10,11,18,19,27
- 18-D:        25/30 PERFECT (~1e-11), median ~2 s/case;
               failures 4,10,11,18,19 (case 27 rescued by alt tuple; case 19
               is the boundary-flicker case — succeeded in the pre-refactor
               run via alt1, fails under the package's FP path; certified
               close-pair/weak-prism with T_req 40–80 s)
- certificates: 25/25 coverage, median tightness 6x
- noise (10 clean cases): inf 10/10 cov 10/10 (bounds 2e-10);
  60 dB 9/10 cov 8/9 (1.7 / 0.16); 50 dB 10/10 cov 10/10 (6.0 / 1.3);
  40 dB 9/10 cov 9/9 (16 / 2.7); 30 dB 8/10 cov 7/8 (61 / 13).
  Coverage 34/36 total = ~2 parameter-check misses of ~650 at 3σ vs 1.9
  expected: the bounds are statistically CALIBRATED. The inflation is
  concentrated in d_W↔gap exactly as the singular spectrum predicts.
- prism count: P=2 18/20 (median 2e-6); P=4 6/20 at T=10 s but 15/20 at
  T=40 s — the information-scaling law, not the algorithm, sets the
  prism-count frontier.

### Paper rewritten from scratch (paper/main.tex, 9 pp, compiles clean)

"Frequency-Lattice Inversion of Multi-Prism Risley Systems: Exact Parameter
Recovery with Information-Theoretic Certificates." Theorem/proposition
structure with every claim mapped to a named test (A1–A8 audit table in the
paper): flip symmetry (Prop 1, exact — and the old paper's global-smoothness
claim is CORRECTED: Prop 2 characterizes the TIR set, 2/30 ensemble),
lattice support (Thm 1), signed fundamentals + conjugate-leak inequality,
phase/amplitude readout laws, the finer-lattice lemma (why residual-guided
selection provably fails — three failed solver generations documented as
negative results with content), spectral identifiability conditions (i)–(iv)
with T_req prescriptions, certificate section (no covariance truncation —
rank-18 argument), canonical results tables, calibrated-noise section,
prism-count generality. New figure figures/certificates.pdf (bound-vs-error
scatter + measured basin; generated by experiments/paper_figures.py from the
canonical runs). NN content deleted. Precision matters: A8 claims are worded
as what was measured (speed-extraction cure at T_req, not full recovery —
full-recovery-at-T generalization of solve18 is a listed TODO).

### Remaining before submission

- Model-mismatch battery on the new pipeline; hardware validation.
- Case 19 boundary flicker: certified honestly, but a CLEAN-stage
  robustness pass could reclaim it (junk-heavy line lists on lowcyc cases).
- Referee-proofing pass on the manuscript (overfull boxes, figure sizing).

---

## N=617 ensemble complete + autopsy + paper (2026-07-19)

**Adaptive battery finished: 617 configurations** (seed 7777; solve @10 s,
certificate-prescribed ladder 20/40/80 s):
- 489 (79.3%) at T=10; +86/+13/+2 at 20/40/80 → **590/617 = 95.6%
  recovered**, median err 1.2e-11, median 1.8 s/case.
- 27 unsolved, autopsy (scratchpad/autopsy.py, reclassified with the
  corrected merge-floor T_req + truth checks):
  * **16 certified-infeasible at ≤80 s, VERIFIED**: relations with
    0.2–5 mHz gaps (corrected T_req 104–2400 s — the new formula's first
    outing at scale, incl. 800 s and 1200 s prescriptions on fresh certs);
    weak-prism thresholds CONFIRMED against ground truth (e.g. cert
    "any |ax|<6.9° invisible", true 3.62°).
  * **11 (1.8%) algorithmic residual, SELF-REPORTED**: cert says
    T_req ≤ 80 yet solve failed (7 ladder misses incl. certs computed
    from a wrong T=10 fit — case 161's threshold provably false vs
    truth; 4 no-speeds: 81, 130, 223, 317). Key insight: this mismatch
    is detectable AT RUN TIME without truth — cert-feasible + failed
    solve = the algorithm's own confession. NO SILENT FAILURES.
- Caveats recorded in the paper: certs from a mis-fitted T=10 model can
  misstate individual thresholds (still self-reporting); multi-deficit
  cure-time composition is not derived.
- Paper: new Results subsection (ensemble table + self-reporting frame),
  abstract-adjacent cert paragraph updated; Li et al. 2017 (GA
  calibration of 6 params around known nominal) cited & delineated after
  a fresh literature check — novelty phrasing hardened. 11 pp clean.

**Open forensics (next):** line-level autopsy of the 4 no-speeds cases;
optionally harden CLEAN/selection to shrink the 1.8% residual; deep
multi-database literature sweep before submission.

### Residual autopsy (2026-07-19b, experiments/autopsy_residual.py, 63fb2f2)

The 11 "algorithmic residual" cases decompose into three mechanisms:
1. **Hidden weak prisms (102, 130, 161, 313, 317)** — true wedges
   0.04°–1.2° (fund amps 0.03–2.2), genuinely at/below detectability.
   Mislabeled because (a) rank<3 aborts certification before the Fisher
   verdict, (b) certificate prism indices refer to the fitted (wrong)
   basis, not canonical truth. These belong in certified-infeasible.
2. **Glitch-budget overflow (81, 223; partly 268, 529)** — TIR so dense
   the 15% mask budget aborts masking; unmasked impulses poison CLEAN
   (near-Nyquist junk lines) and pin acceptance MSE above 1e-12 even
   when extraction succeeds (case 81: extracts to 3.3e-5 at T=80, still
   fails acceptance). Fixes: softer budget, iterated remask, robust
   acceptance residual.
3. **Margin selection (408, 434)** — truth in the line list at T=80 but
   selection picks wrong near the merge floor; 434 is the single case in
   617 with no visible pathology at all.

True algorithmic residual ≈ 6/617 = 1.0%. Paper table intentionally NOT
yet updated: it reports what the shipped certifier says; the split moves
to ~3.4% infeasible / ~1.0% residual only after implementing (and
re-running) the two certification-plumbing fixes: 2-generator Fisher
verdict on rank<3, and index-aligned certificate reporting.

---

## PERFECT BARRING MATHEMATICS (2026-07-19c, commits ce1b64c…2d3d9e3)

The 434 hunt ("it only takes one — a counterexample to the error
analysis") produced **condition (v): front-end capacity** — dense-comb
spectra (tooth spacing = minimal small-k lattice value) overload any
fixed-order pencil into returning cluster centroids; self-diagnosed by
res_clean ≫ lattice floor; cured IN PLACE by capacity-free FFT-peak
seeding + joint GN (no extra observation needed). Plus: leak-inequality
sign test now UNCONDITIONAL (a rejected polish had skipped it; 434
violated it 14× unseen), lattice_fit hardened vs non-finite, rank<3
extraction stashes partial generators, and the certifier renders
**rank-deficient detectability verdicts** (case 130: cert "any remaining
prism |ax|<0.77° invisible", truth 0.39° ✓; case 317: 0.11° vs 0.05° ✓).

Regressions all positive: speeds 26/30 (was 25), canonical 18-D 26/30
(case 19 recovered), residual sweep 6/11 rescued — every rescue via the
overload retry (223: unsolvable→solved at T=10 in 1 s).

**Definitive clean run (N=600, final pipeline, results/): 493 (82.2%)
at T=10 s; 582 (97.0%) adaptive; median err 1.1e-11, median 2.0 s;
18 unrecovered, ALL certified in one pass (certify_unsolved.py) in
truth-verified classes: 10 relations (T_req 76–1856 s), sub-threshold
wedges incl. the two rank-deficient verdicts, 1 TIR floor, 2 close-pair
marginals within the safety constant. ZERO unexplained, ZERO silent.**

Paper updated (11 pp clean): condition (v) + estimator/signal
distinction in the Definition; overload retry + unconditional sign test
in Sec IV; falsification-loop narrative (merge floor episode + 434
episode) in Discussion; ensemble table = the clean-run numbers with the
self-report-driven-fix story. Known caveats stated: basis-relative cert
indices; multi-deficit cure composition not derived.

Remaining for submission: human proofread of the PDF; model-mismatch
battery; deep literature sweep; GitHub README; hardware (stated
limitation).

---

## T-generalization, hero figure, N=500 adaptive battery (2026-07-18c)

- solve18/solve9 now accept ANY recording length (n_pts/time_limit threaded;
  fixed latent bug: line-merge tolerance was hardwired to 10 s resolution —
  now MERGE_C/T_span). **Full 18-D recovery verified at the certified
  prescriptions**: case 11 (0.007 Hz pair) 3.3e-10 @ T=40 s; case 18 (exact
  relation) 3.9e-12 @ 40 s; case 4 1.4e-11 @ 40 s; case 19 8.3e-12 @ 80 s.
  29/30 fully recovered given adequate observation; case 10 = TIR (non-T
  pathology). Commit e35d2ca.
- Paper figures per user directive: hero.pdf (observed dense pattern → its
  lattice line spectrum → reproduction from recovered 18 params, 4.4 s,
  2e-11) as Fig 1; svd_fresh.pdf regenerated from the package; OOD figure
  DROPPED, wedge-count subsection compressed. Compiles 9 pp clean.
- **N=500 adaptive battery** (experiments/adaptive_battery.py, seed 7777,
  ladder T=10→20→40→80): PAUSED overnight at **186/500 banked**
  (resume-safe JSONL; relaunch 5 workers: `--start {0,100,200,300,400}
  --count 100`). Interim at n=148: 79% solved @10 s; +cures mostly at 20 s;
  adaptive ≈95%; 9 unsolved, ALL certified. Two findings:
  1. **T_req under-prescribes for near-exact lattice relations** (gaps
     1.4–3.2 mHz): the formula extrapolates 3σ scaling but omits the MERGE
     FLOOR (lines closer than 0.12/T are deliberately indistinguishable →
     gap g needs T ≳ 2·0.12/g on top of σ-scaling). Fix: T_req =
     max(σ-term, merge-floor term) in certify. Cases 16/116/408/427.
  2. **2/148 'no-speeds' cases (130, 223) with no visible pathology** —
     possibly CLEAN/selection algorithmic misses, NOT information-theoretic.
     Autopsy required; if algorithmic, the paper owns an ~1–2% algorithmic
     residual class explicitly.

### DONE same evening (2026-07-18d): the analytical error-bound section

Paper Sec. "Error Analysis and Certificates" now DERIVES everything
(commit follows): Prop (error decomposition — the Newton-gap term is a
Taylor identity, not a heuristic; proof included), Cor (certificate
coverage at 3σ with stated assumptions; noiseless case = deterministic
floor bound), remarks (no-truncation with the rank-18 argument; PATH
INDEPENDENCE — acceptance ⇒ certificate regardless of initializer;
calibration testability), Prop (lattice Fisher = exactly the matrix
certify inverts; closed-form σ(N̂_i)² = 3σ_w²/(2π² f_s T³ S_i) under
separation, proof sketch via cisoid orthogonality + centered second
moment), Cor (T^{-3/2} law), Prop (pair degradation Θ((gT)^{-2}) via the
Gram eigenvalue + the MERGE FLOOR as a deliberate design constraint ⇒
**T_req = max(T(3σ/g)^{2/3}, c·C_m/g)**, c≈2 — validated: prescribes
171 s for the 1.4 mHz relation case that failed at 80 s), Prop
(detectability α_min ∝ T^{-1/2}), and an honest "derived vs measured"
paragraph (basin A7 and the constant c are measured; everything else is
computed per instance). certify.py updated with t_required() (merge
floor included). Paper now 10 pp, compiles clean.

### Original plan (kept for reference): ANALYTICAL error bounds

"We need to actually bound our error with analysis." The bounds are
currently computed (Fisher/covariance + optimality gap) and empirically
calibrated; the paper needs the DERIVATIONS as theorem-grade analysis:
1. Completion-stage bound: Gauss–Markov/CRB derivation for nonlinear LS at
   a converged/early-stopped iterate — state assumptions (local linearity,
   noise model, rank-18), derive Eq. (bounds) incl. the Newton-gap term,
   and the conditions under which 3σ coverage holds.
2. Spectral-stage: derive σ(N̂) for the lattice model (multi-line CRB),
   prove the T^{-3/2} law at fixed f_s, and derive the corrected
   T_req = max(3σ-scaling, c·MERGE_C/gap) with the merge-floor term.
3. Detectability threshold: derive the 5σ amplitude test → minimum
   detectable wedge angle formula (through the cubic gain).
4. Propagate spectral→completion: show spectral init error within the
   MEASURED basin (A7) ⇒ certified endpoint — closing the pipeline-level
   guarantee.
Then: finish the N=500 battery, add the merge-floor term to certify.py,
autopsy cases 130/223, re-aggregate, update paper Secs V–VI.

## 2026-07-20 — Pre-registration restructure: math-only paper + campaign skeleton (commit fcbe597)

User directive: "No 30 no nothing basically I just want all the hard
mathematics in. I just want big placeholders where we run millions of
simulations etc and analyze the results... the 4N+6 dimension... needs
to be SUPER HYPER RIGOROUS." Plus mid-turn: placeholder empty graphs
that say what data we will need; keep methodology exposition.

What changed in paper/main.tex (14 pp, compiles clean, 0 undefined):

1. **Every small-N number is gone.** Abstract, contributions, results,
   discussion, conclusion: no 30-case, no 26/30, no 600-ensemble, no
   noise table. Embedded A1–A8 measured values inside proofs became
   \PH{} placeholders (yellow \colorbox macro). Battery anecdotes that
   are development *history* (merge-floor episode, case-434 story,
   pinv-truncation coverage break) kept but reworded as
   "development-scale" without headline stats. Hero + SVD figures kept
   (single-instance illustrations, relabeled "representative random
   configuration"). certificates.pdf figure dropped (was 26-case data).

2. **NEW Sec VI: Scaling Theory for Arbitrary Prism Count** (dim 4P+6;
   fixed intro's wrong 3P+9). All proved:
   - Lemma (lattice population): |K(P,B)| = sum 2^j C(P,j)C(B,j) =
     Theta(P^B). Cost polynomial; readout linear in P.
   - Prop (exact crowding law): min pair gap of P uniform magnitudes:
     survival (1-(P-1)s/L)_+^P, E = L/(P^2-1) (simplex proof).
     Corollary: T_pair = c*C_m*P(P-1)/(L*delta) = Theta(P^2/delta).
   - Prop (relation-gap anti-concentration): Pr[g_rel<eps] <=
     2eps/L * |K(P,K)| = Theta(eps P^K/L), honest converse via first
     moments only. Corollary: T_rel = Theta(C_m P^K/(L delta)).
   - Prop (pigeonhole): |k.N| <= PQW/((Q+1)^P - 1) at |k|_inf<=Q —
     exponentially small; why bounded-order window is load-bearing.
   - Prop (capacity threshold): overload generic once T >~
     (C_m/f_s)Theta(P^B). Prop (detectability P-invariant).
   - Theorem (feasibility frontier): T* = O(P^max(2,K)/delta),
     Omega(P^2). Conjecture: empirical gamma=2 for P<=6.

3. **Results → Sec VII: Large-Scale Computational Campaign.**
   Pre-registered framing: sweep.py/aggregate.py frozen, plots designed
   before data. Design subsection (order-free case stream, margins at
   truth, adaptive protocol, Wilson/bootstrap stats, pinned BLAS).
   E1 atlas (1e6, zero-unexplained target), E2 calibration (1e7 checks,
   1e-4 binomial resolution), E3 exponent fits (-3/2,-2,-1/2 as point
   predictions), E4 prescription bisection, E5 P×T frontier (margin
   collapse + gamma + capacity + amplitude non-decay), E6 noise,
   E7 baselines (full ML methodology retained + oracle-speed control,
   1e4 common subset), E8 audit table all-\PH. Each E has a framed
   \PHBLOCK "PENDING CAMPAIGN DATA" empty-figure spec: axes, binning,
   overlays, data files, generator script.

Gotcha logged: python-heredoc splice via bash ate \ in tabular rows
(single backslash survived) — misplaced-alignment cascade + killed
pdflatex left corrupt aux locked by zombie process. Fix: restore \,
kill process, rm aux, clean double compile.

Next: run the campaign (sbatch commands in slurm_sweep.sh), then
replace every \PH/\PHBLOCK with data via aggregate.py; E7 needs a
baseline-scoring sweep mode (not yet in sweep.py — TODO); A1–A6/A8
audit extraction from atlas records needs an aggregator pass (TODO).

## 2026-08-12 — DETERMINISTIC error control: no statistics, validated numerics

User directive (verbatim intent): "we need to deterministically and
analytically control the error bounds. you can make physical assumptions
but you may never use statistical heuristics." This retires the
3σ/Fisher certificates as the *primary* error-control story: Gaussian
tails, s² surrogates, 5σ detectability — all statistical. Replacement:
worst-case validated-numerics certificates, computer-assisted-proof
grade.

### The framework (implemented, working)

**Assumptions — all deterministic, all stated:**
- A-data: per-sample data error |y_i − F_i(θ*)| ≤ η, a hard bound
  (sensor quantization / generator arithmetic floor). NO distribution.
- A-fp: IEEE-754 binary64 round-to-nearest semantics.
- A-libm: |libm sin/cos − exact| ≤ 1e-15 abs for |x| ≤ 1e4 (≥4× worst
  known ulp error of mainstream libms; swap crlibm for a formally
  airtight chain).
- A-blas: standard elementwise matmul error bound 2nU|A||B|.
- Physical branch margins certified PER INSTANCE over the whole box:
  no TIR (sq ≥ margin), forward propagation (sf2 > 0), non-grazing
  intersections (|1 − m·t| > 0). These are the "physical assumptions"
  — and they are *verified*, not assumed.

**Mathematics** (risley_lattice/certify_det.py docstring has the full
statements):
1. Anisotropic box X = θ̂ ± r∘RG; certified interval enclosure `[J](X)`
   via rigorous midpoint-radius interval arithmetic + first-order
   interval AD (risley_lattice/ivx.py — outward rounding via nextafter,
   containment contract per op).
2. Row-wise mean-value theorem ⇒ F(a)−F(b) = J̃(a−b), J̃ ∈ `[J](X)`.
   With ANY preconditioner C (pinv of scaled midpoint J; C needs no
   rigor), E = C`[J_s](X)` − I, β = ‖|E|‖∞ < 1 gives:
   (i) F injective on X — certified exclusion box: no second
       explanation of the data inside X;
   (ii) if θ* ∈ X: componentwise |δ_s| ≤ num + |E||δ_s|,
        num = |Cr| + η·rowsum|C| ⇒ verified fixed-point bounds b
        (downward iteration from the uniform bound, every iterate
        valid). Coverage is 1 BY CONSTRUCTION — a miss falsifies an
        assumption; there is no "unlucky draw";
   (iii) dichotomy: either |θ̂−θ*| ≤ b or θ* outside X (quantified
        ambiguity — which the failure side now exhibits
        CONSTRUCTIVELY: certify_ambiguity certifies ‖F(θ_alt)−y‖∞ ≤ η
        by interval evaluation; the alternative may be found by any
        optimizer, only the certified inequality matters — the
        deterministic replacement of the Fisher close-pair/weak-prism
        certificates).
3. Box shape by ε-inflation (r ∝ d: tiny along t-amplified speeds,
   large along weak d_W/gap), exclusion box grown outward in a
   verified chain. Search heuristic, rigor entirely in the final
   evaluated (r, d, β) triple. Path-independent as before.

**Key enabler** — the forward model per axis reduces ALGEBRAICALLY to
sin/cos/tan of affine parameter functions composed with +,−,×,÷,√:
core's arccos/degrees round-trips cancel (tan θ_new = sf0/sf2 exactly;
surface slope m = u/√(w²+1); sinφ = u/‖·‖). fmodel.py implements the
exact mathematical model; core's fp guards (1e-30 regularizer,
|sf0|<1e-12 branch, mod-360) are approximation error of the GENERATOR,
absorbed in η. Parity: 28/30 clean battery cases |Fm−core| ≤ 6.8e-10;
cases 10/30 raise certified TIR MarginError (they're the known glitch
cases — the interval model *detects* them analytically). Masked
samples patched with dummies; margins certified over retained samples.

### First numbers (case 1 smoke test; battery running)

θ̂ from TRF polish (mse 1.2e-23): certified data floor 2.0e-10;
η = 1e-8 a-priori ⇒ closed certificate, β = 0.49, 18/18 coverage,
speeds b ≈ 9e-11, angles ≈ 3e-7 deg, d_W ≈ 3.6e-6. Deterministic vs
old 3σ ≈ 1e4× looser — the honest price of worst-case + η ≫ actual
floor. At η = 2×floor the bounds tighten ~25×. Certificate cost
~0.3 s/case (forward_iv 25 ms, T=200).

**Current limitation (v1):** β has a constant part ≈ 0.4 from the
point-run J enclosure width (libm+fp slop amplified by ‖C‖ ~ 1/σ_min),
so the exclusion box only exceeds the enclosure by ~3× and is tiny
along speeds (~1e-11 scaled — far short of the 2e-15 statistical σ).
Tightening path: sharper rnd() constants, second-order (slope) forms,
per-component chain growth. The STATISTICAL certificates remain in the
paper as the tightness benchmark; the deterministic ones are now the
guarantee.

Files: risley_lattice/{ivx,fmodel,certify_det}.py,
experiments/certify_det_battery.py (30-case battery: solve18 → floor →
certify_det at a-priori η AND certified per-case floor → coverage must
be N/N → old-vs-new tightness; constructive d_W ambiguity demo).
Paper Sec. "Error Analysis and Certificates" must be rewritten to the
deterministic form (bounded-noise Corollary replaces Gaussian; Fisher
section becomes the tightness/benchmark discussion; new Prop for the
mean-value/Krawczyk certificate; constructive ambiguity replaces
3σ close-pair) — NEXT.

### Same day, addendum: the eta* threshold (important)

First battery attempt at a blanket a-priori eta = 1e-8 FAILED to close on
most cases ("eps-inflation did not close, beta ~0.5"). Diagnosis
(scratch/cert_diag): the constant fp/libm part of E is NEGLIGIBLE
(beta = 0.000 at r = 1e-13 — the interval arithmetic is essentially
free); beta is entirely box-driven and dominated by the t-amplified
SPEED columns (uniform r = 1e-9 already gives beta = 2.0, all from N_i).
The failure is REAL mathematics, not slop: at data-error eta, the
worst-case uncertainty box has speed radii ~ eta*l1C_N, and once that
exceeds ~a few 1e-9 scaled, the Jacobian's variation across the box
(second derivatives ~ (2 pi T)^2-amplified) destroys the contraction.

Consequence: each instance has a **maximal certifiable data-error level
eta*** — the linearization-validity noise threshold. Below eta*, closed
deterministic certificates exist; above it, a first-order validated
argument cannot close (would need subdivision/higher-order methods).
This is a new, honest, fully deterministic quantity with hardware
meaning: a sensor with worst-case error <= eta* inherits the
certificate. certify_eta_max() bisects for it (geometric bisection,
every probe independently verified — search heuristic, rigor in the
final triple).

Fixes that mattered: (1) seed the eps-inflation with the DECOUPLED
enclosure num = |Cr| + eta*rowsum|C| (correct anisotropy: tiny speed
radii, wide d_W/gap) — a uniform seed poisons the speed components
through the E-coupling and never closes; (2) monotone per-component
growth with dampened back-off; (3) primary certification at
eta = 2x the certified per-case data floor (A-data VERIFIED for the
synthetic generator by data_floor(), interval-certified at truth).

First 5 cases: floors 7e-11..5e-10, all certify at 2x floor with 18/18
coverage, beta 0.3-0.8, max-b 9e-8..1.4e-6 (absolute), eta* between
2.9e-9 and 5.0e-8. ~8 s/case including the eta* bisection. Full battery
running -> experiments/results/_certify_det.log + certify_det.jsonl.

### Final battery numbers (2026-08-12, experiments/results/_certify_det.log)

26/30 solved (unsolved 4/10/11/18 = the known information-limited set).
**25/26 deterministically certified, coverage 25/25 — ZERO misses**, as
the construction demands. eta = largest of {2, 1.5, 1.2, 1.05}x the
certified per-case floor that closes (floors 5e-11..7e-9). beta
0.20-0.95; bounds max-b 1.4e-7..3.4e-6 absolute; det/3sigma median
~7.5e3x (the honest price of worst-case + hard noise bound).
eta* (certifiable-noise threshold): min 5.0e-11, median 1.3e-8, max
9.8e-8 — hardware with sensor error below ~1e-8 typically inherits the
certificate at T = 10 s.

Honest residual: case 22 — eta* < 1.05x its own arithmetic floor, so
NO first-order deterministic certificate exists for it at the
generator's fp noise level (beta stalls ~0.72). Cure paths: tighter
enclosures (sharper rnd constants / slope forms), second-order or
subdivided boxes, or a cleaner generator (extended-precision y).

Constructive ambiguity demo (case 1): d_W pinned 1e-6 scaled off
(12.5x beyond the certified exclusion radius 8e-8), rest refit ->
certified sup-deviation 1.30e-6: at any data-error level above that,
the two systems are PROVABLY indistinguishable — the deterministic
replacement of the Fisher close-pair story, and a nice tightness
witness for the exclusion box (ambiguity appears ~1 order beyond it).

Paper: Sec. certify rewritten deterministic-first same day (assumptions
A-data/A-phys/A-arith, Prop validated-certificate with proof, eta*
paragraph, zero-tolerance remark, sec:constructive, E2 falsification
protocol, E6 bounded noise, abstract + contributions). Compiles clean:
0 errors / 0 undefined / 0 overfull. certify.py docstring marks the
statistical machinery RETIRED as guarantee (benchmark + scales only);
CLAUDE.md updated. Campaign TODO: sweep.py needs a certify_det mode
(E2/E6 now specify deterministic zero-miss protocols).

## 2026-08-12b — The ANALYTIC hardware map (user: "hardware-driven:
## this hardware can't work, everything else analytically SOLVED")

Directive escalation: the deterministic certificates must become
closed-form, hardware-driven verdicts. Implemented in
risley_lattice/hardware.py + experiments/hardware_map.py; paper gains
Sec. "Hardware feasibility: the analytic error map" (Prop minimax
floors + proof, Prop affine bound sheet, Cor hardware dichotomy;
19 pp, compiles 0/0/0).

**Three closed forms:**
1. **Minimax floors (two-point method).** For any direction v with
   certified segment gain g: if s·g ≤ 2ε̄, the midpoint data is
   admissible for both endpoints ⇒ EVERY method errs ≥ s|v_j|/2.
   The killer direction is phase-compensated speed (ay is exactly the
   rotation phase ⇒ v = e_N − 180T·e_ay cancels the T-amplification):
   err_N ≥ ε̄/(πTW), pair-infeasibility gap g_min = 2ε̄(Wi+Wj)/(πT WiWj),
   hardware time prescription T_hw = same/g. Worst-case resolvability
   is T ∝ 1/g — HARSHER than the statistical T^{-3/2} (adversarial
   noise). Also floors for ay (ε̄/W), ax, prism-invisibility, and the
   weak d_W↔gap direction (what this hardware can NEVER learn).
2. **Affine bound sheet.** d(ε̄) ≤ A + ε̄B (fixed point is linear +
   monotone): two certified coefficient vectors per instance bound the
   error for EVERY ε̄ ≤ η*_confirmed. Validated: sheet/direct-certificate
   ratio 1.00–1.01 (the formula IS the certificate).
3. **Closed-form η*.** β is affine along the ν-ray: two probes + ONE
   confirming evaluation (no search). Consistently 2.7–5x conservative
   vs the bisected η* — both rigorous. (Bug fixed en route: use the
   TIGHT closing box β, not the grown exclusion box's near-limit β.)

**Battery results (_hardware_map.log, hardware_map.jsonl):** 25/26
formula sheets (case 22 = the sub-floor instance, honestly refused),
**coverage 25/25 ZERO misses**. Speed floors ~1e-12 Hz at ε̄=1e-9.
Confusable witnesses certified on every instance (dev ~ 2ε̄ ✓).
Hardware classification of the battery: ε̄=1e-11 → 25 SOLVED;
1e-9 → 21 SOLVED + 4 INCREASE_T; 1e-7, 1e-5 → all INCREASE_T. Zero
IMPOSSIBLE at tol=1e-3: the minimax floors show information survives
even at ε̄=1e-5 — the 1e-7+ verdicts are certificate-reach (η*), not
information death. That honest gap (floors << η*-frontier) is the open
band a second-order/subdivision certificate would close.

Margin-safety fix: _two_point_floor now treats a physical-margin-
limited span as a valid conservative floor (case 19's TIR-adjacent
segment crashed the first run).

Status: the error control is deterministic end-to-end AND analytic in
the hardware spec: b_i(ε̄) = (A_i + B_i ε̄)RG_i for ε̄ ≤ η* (closed
form), minimax floors below, T_hw prescriptions between. Campaign
TODO unchanged (sweep.py needs certify_det + hardware-map modes).

## 2026-08-12c — Concision restructure: physics / model / error (+ placeholders kept)

User: "make this paper a little more concise... focus on the physics,
the model and the error" — then mid-edit: "We need placeholders still,
we're trying to get 10 million simulations on a computer somewhere."
Reconciled shape (backup of the pre-cut version:
paper/archive/main_pre_concise_2026-08-12.tex):

- **CUT: Sec. Scaling Theory for Arbitrary Prism Count** (~280 lines)
  → one sentence in contributions + conclusion: deferred to a
  COMPANION REPORT (with the P×T frontier experiment E5, exponent
  fits E3, and baselines E7).
- **COMPRESSED: Campaign E1–E8 sprawl (~330 lines, 10 PHBLOCK figure
  specs) → one tight Sec. "The Validation Campaign"** (~75 lines):
  frozen-protocol paragraph + four experiment paragraphs (E1 atlas,
  E2 zero-tolerance certificate falsification incl. eta*/exclusion/
  hardware-map/affine-sheet/confusable-pair records, E4
  prescriptions, E6 bounded noise) + the A1–A8 audit table — ALL
  values still \PH placeholders per the pre-registration directive.
- Abstract rewritten (~40% shorter): physics/model/error + one
  campaign sentence; no dev-scale numbers (user reaffirmed
  placeholder framing mid-edit — an interim version briefly had
  battery numbers; reverted).
- Contributions: 5 bullets → 3 (structure theory, enumeration-free
  inversion, deterministic certificates+hardware map) + a short coda
  (P-generality + A1–A8).
- Fixed all dangling refs (sec:scaling → hardware/companion wording,
  sec:baselines → companion, conclusion rewritten). The embedded
  \PH{A*}/\PH{E1*} boxes in kept proofs/tests UNTOUCHED (still
  pending campaign data). 39 \PH boxes remain — arXiv still blocked
  on the campaign by design.
- Result: 14 pp (from 19), compiles 0 errors / 0 undefined /
  0 overfull.
- Gotcha (AGAIN, same as 2026-07-20 log): bash-heredoc python splice
  ate the \ tabular row terminators in the A-audit table → 32
  compile errors + a stale main.out from a killed pdflatex caused a
  bogus "Runaway argument \@@BOOKMARK" — rm main.out + restore \.
  RULE: never splice tabular LaTeX through a bash heredoc; use Write/
  Edit tools directly.

Companion-report scope now explicitly: P-scaling theory (proofs
preserved in the archive backup), E3/E5/E7, plus their PHBLOCK
figure specs.

## 2026-08-14 — Lean formalization begins: certificate logic MACHINE-CHECKED

User (after the sabotage test settled the heuristics scare): "we need
to use the lean to nail this down impossibly tight." Toolchain: elan
4.2.3 + Lean 4.33.0 + mathlib (pinned via lake-manifest), project at
C:\Users\josep\lean\risley (OUTSIDE Dropbox — the multi-GB .lake cache
must not sync); sources mirrored to repo formal/ (README + pins).

**Nine theorems, zero sorry, build green (8710 jobs):**
- Certificate.lean (Tier 1 — the certificate logic): enclosure_bound
  (x = c − Ax, ‖A‖<1 ⟹ ‖x‖ ≤ ‖c‖/(1−‖A‖)), perturbed_injective
  (exclusion box), mulVec_mono + fixedpoint_invariant (THE invariant
  that makes every downward iterate a valid bound — the formal answer
  to "search heuristics can't fake a certificate"),
  midpoint_admissible, two_point_floor, minimax_floor (the two-point
  minimax argument end-to-end).
- PhaseCompensation.lean (Tier 2 — model algebra, previously "parity
  tested"): phase_compensation (the compensated speed direction shifts
  the rotation angle by exactly 2πδ(t−t_c) — underpins every
  closed-form speed floor), cos/sin_compensated_dev (Lipschitz
  deviation bounds), refraction_tangent
  (tan(sign(a)·arccos(b/√(a²+b²))) = a/b — fmodel's collapse of
  core's arccos round trip is now a theorem, not a parity check).

Iteration notes: first build failed on ONE goal (field_simp leftover
a²+b²−b²=a² → ring); omit-before-docstring placement; style linter
wants copyright headers. Everything else compiled first try —
mathlib's MVT/norm/matrix API covered all needs (le_div_iff₀,
lipschitzWith_cos, tan_arccos, sqrt_div, module tactic).

NEXT (Tier 3, the big one): verified interval evaluation of the
forward model in Lean — discharges A-fp/A-libm entirely, making each
battery certificate literally a Lean theorem. Route decision pending:
girving/interval (check trig coverage at |x|≤220 rad) vs bespoke
dyadic-rational intervals. Also: concrete-instance bridge (C¹-on-box
hypothesis from certified margins → apply the abstract theorems to
the 18-D model inside Lean).

### Same day: expository companion (paper/exposition.tex, 10 pp)

User asked for a followable, Tao-clarity narrative PDF: forward
problem (undergrad arc, with %% TODO hooks for personal color) ->
inverse problem + literature -> lattice insight -> algorithm -> the
ML detour (honest: AngleNet/RemainNet located the hard sub-problem,
mathematics removed it) -> hardware feasibility (floors, eta*,
affine sheet, verdicts) -> deterministic error (3 moves, sabotage
test) -> Lean (9-theorem table) -> open problems. Reuses hero.pdf +
svd_fresh.pdf. Compiles 0 errors / 0 overfull. Uses dev-scale
numbers freely (expository doc, NOT the pre-registered submission —
main.tex placeholders untouched).

### Same day: Beamer deck (paper/slides.tex, 18 frames, 16:9)

Presentation companion to exposition.tex, same arc, one idea per
frame: machine -> two problems -> forward/undergrad (with the
phi = 2piNt + ay identity flagged early) -> hero data -> hardness
(svd figure + basin fact) -> literature -> lattice insight ->
finer-lattice trap -> 5-step algorithm + battery -> ML detour +
punchline -> hardware floors -> verdicts table -> error 3
assumptions/3 moves -> can-the-certificate-lie (zero-miss + sabotage
test) -> Lean table -> open problems -> closing arc. Boadilla/
seahorse, no nav symbols. Compiles 0/0. Copies of both PDFs at
C:\Users\josep\Desktop (LOCAL desktop — user's visible desktop is
OneDrive-redirected; user explicitly wants no OneDrive).

### Same day: deck REDESIGNED around find-vs-verify (user: "THIS is
### the stuff we need... redo that beamer ENTIRELY. simple steps")

slides.tex fully rewritten, 26 frames, spacious, four parts:
I The problem. II How recovery actually works: FIND != VERIFY as the
organizing idea (overdetermined 400-vs-18 asymmetry), the 3 finding
steps (read the spectrum like a barcode / guess the boring rest /
polish), "why reading works: a theorem not a trick", what
deterministic does NOT mean (the search) vs DOES mean (the
guarantee), the audit, path independence, the sabotage test.
III Can hardware do it: THREE VERDICTS table (cannot=proved floors /
did=proved certificate / will=EMPIRICAL GAP) + the closure plan
(Lemma A deterministic spectral bound; Lemma B Newton-Kantorovich
certified convergence ball reusing ivx — basin stops being folklore).
IV Provenance: three buckets (ours outright / ours on classical
machinery incl. Lean 9 / borrowed+cited) + the two honesty notes
(short proofs, right statements; NOT proved: global uniqueness,
arrival). Closing: "Find however you like. Verify so it cannot lie.
And say out loud which is which." Compiles 0/0. Desktop copy updated.

NOTE the user's reaction sequence that produced this: heuristics
scare -> sabotage test -> find/verify explanation -> provenance
question -> "THIS is the stuff we need." The find-vs-verify framing
and honest provenance are now the canonical way to present this
work. Arrival Lemmas A+B are now user-visible commitments.

### Same day: deck rebuilt ORGANICALLY (user: no buckets, capture the
### why-complex intuition, theorems from need, humanizer, no dashes)

slides.tex rewritten again, 23 frames, single chronological arc with
NO part dividers: machine -> forward/undergrad (phi formula planted:
"file that away") -> the inverse question -> round one (FFT peaks +
enumerations, each patch named) -> round two (ML, 30%, "initialization
was the disease") -> "Look at the pattern again" (epicycles, Ptolemy,
"there is a number system whose whole purpose is circular motion") ->
"Why we went complex" (arm = a e^{2pi i N t}; Fourier because it IS
one; spin direction = sign of frequency; the sign enumeration "in the
complex signal never existed") -> lattice from Snell mixing -> then
THEOREMS AS NEEDS: lattice theorem (selection must account for every
line), readout laws (kill the angle grids), finer-lattice lemma (the
subharmonic that fooled us) -> finder assembled -> need: error ->
find-then-verify -> audit -> guarantee scope -> sabotage -> engineer's
question -> floors -> verdict -> not-yet-theorems (Lemmas A/B, global
uniqueness) -> Lean (born from our own scare) -> one integrated
provenance frame -> closing couplet ("the machine is made of
rotations, so we handed it to the number system made of rotations").
Humanizer skill applied: ZERO em/en dashes in source (verified by
grep), no bucket headers, no bold-colon lists, plain sentences.
Compiles 0/0. THE WHY-COMPLEX INTUITION SLIDE IS NOW CANONICAL for
presenting this work. Exposition.tex still has the old bucketed
structure + dashes; same treatment pending if user wants it.

### Same day: deck stripped flat + real history + new figures

Three user passes on slides.tex: (1) plain title "Blind Parameter
Recovery for Risley Prism Systems", no subtitle, no invented "years"
timeline, Ptolemy/spirograph/closing-couplet cut; (2) ALL flourish
out ("follow the light" etc.), frame titles now literal (The forward
problem / Theorem 1, needed for selection / The algorithm / Stress
tests / Hardware limits); (3) forward slide now credits BEN CAMPBELL
(the user's professor) + Joseph with the VECTOR Snell solution
(formula on slide) and states plainly the forward problem was already
solved in the literature, "ours was an independent rediscovery" —
THIS IS THE REAL HISTORY, keep it. New figures (paper/
slide_figures.py, reproducible): epicycles.pdf (arm-chain diagram,
real case-1 speeds, Okabe-Ito colors, direct labels) and
lattice_spectrum.pdf (signed-frequency spectrum of case 1, generators
marked, three integer-combination labels, staggered to avoid
collisions). hero.pdf now appears exactly ONCE (inverse-problem
slide). 23 frames, 0 errors, 0 overfull, zero dashes.
STYLE RULE from this session (applies to all future user-facing
docs): simple, basic, no flourish, no book-style title:subtitle, no
cute frame titles, no metaphors, no invented history; verify counts
shown in formulas match claims; look at every rendered page before
delivering.

### 2026-08-15 — Algorithm section expanded to a worked walkthrough

User: "this algorithm is the project essentially" — wanted each step
explained, the proof that licenses it, and a worked example. Deck now
29 frames; the single algorithm slide became seven:

  overview (5 steps + case-1 truth) / Step 1 mask (licensed by the TIR
  proposition) / Step 2 lines (licensed by the lattice theorem) /
  Step 3 generators (licensed by the finer-lattice lemma) / Step 4
  readout (licensed by phase + amplitude propositions) / Step 5 Newton
  (licensed by identifiability, full rank 18) / the instance end to end.

All numbers are REAL, traced by the new paper/walkthrough_trace.py
(reproducible, case 1 = battery_cases()[0]):
- masking: case 1 has 0 masked; CASE 10 has 12 masked with |z| up to
  896 vs 110 typical (used as the TIR example).
- lines: 8 found; table shows N3/N2/N1 at rel amp 1.000/0.567/0.314
  plus N3-N2 and N2+N3 at 0.027/0.020 (weak lines carry ~0.01 Hz
  error, refined jointly later).
- SUBHARMONIC TRAP REPRODUCED NUMERICALLY at B=4: true trio residual
  1.09e-2 vs N1-halved 6.03e-3 (finer lattice fits BETTER, exactly as
  the lemma says), while coverage prefers the true trio 42.25 vs
  41.90. Note: at B=3 the finer lattice fits worse purely because the
  order bound truncates before it can cover — the demo needs B>=4.
- READOUT FLIP demonstrated on real data: prism 1 phase -165.10 with
  ax=-4.66 (flip), prism 2 +168.14 with ax=-5.22 (flip), prism 3
  +5.12 with ax=+10.46 (no flip); phase -/+ 180 recovers ay to a
  fraction of a degree. This is the cleanest illustration of the
  phase proposition we have; keep it.
- Newton: MSE 1.25e-23, median param err 1.6e-12, worst 6.9e-11 on
  d_W (the weak direction), route "primary".

Also fixed the framing the user objected to: step 5 is described as
Newton (Jacobian + one linear solve per step, quadratic convergence),
explicitly "not a search", after the user reacted to an earlier
"guess and check" phrasing. Time complexity discussed in chat (pencil
O(M^3) is the only cubic; Newton dominates wall clock via ~2n forward
evals per iteration; nothing enumerates).

## 2026-09-06: SECOND-ORDER certificate. Reach up ~7900x; hardware at 1e-7 SOLVED 26/26

User: "take another look ... try something fundamentally different so that
we break through this." The wall: the deterministic certificate closed only
for data error eta <= eta* ~ 1e-8 (median 1.3e-8, min 5e-11, case 22 never),
so every realistic sensor level (1e-7 and coarser, pattern amplitude ~30-100)
was INCREASE_T. The hardware map was empty exactly where hardware lives.

### Diagnosis (scratch diag_beta.py, diag_norm.py; cases 1, 20, 22)

Three stacked losses in the first-order certificate, each measured:

(L1) NORM. beta = plain max row sum of Eabs, but the box radii span
     1e-11 (speeds) .. 1e-4 (glass). The speed columns dominate every row
     sum while carrying weight r_N/r_j ~ 1e-5 in the actual fixed point.
     The right contraction measure for an anisotropic box is the
     box-weighted beta_r = max_j sum_k E_jk r_k / r_j (any positive
     diagonal weighting is admissible in the Neumann/Banach argument; the
     Lean enclosure_bound is norm-generic). Alone: eta* x44-68.
(L2) DOUBLE ABSOLUTE VALUE. Eabs = |C| |J_rad| discards the cancellation
     encoded in C J = I. True |C dJ| at box vertices vs Eabs: 550x (case
     1), 3900x (case 20), 1e4x (case 22). This is the big one.
(L3) INTERVAL-AD DEPENDENCY. J_rad vs true |dJ|: median 8-9x, max 400x.

Case 20 at eta = 1e-7: beta_plain 3970 -> beta_r(Eabs) 22.7 (L1 fixed) ->
beta_r(|C| true|dJ|) 1.89 (L3 removed) -> beta_r(true C dJ) 0.007 (all
removed). The genuine Kantorovich limit of the box method (true weighted
contraction = 1) is eta ~ 1e-5 (case 20) .. 7e-4 (case 1). Everything
between 5e-11 and that was bookkeeping, not mathematics.

Structural fact, confirmed numerically: F is EXACTLY affine in d_W, gap,
bm_px, bm_py (second differences 1e-14 vs 0.1-80 in angles and speeds).
Ray directions depend only on angles and indices; positions are affine in
the distances. So the Hessian blocks among the four geometry parameters
vanish identically.

### The fix: second-order Taylor certificate

Files: risley_lattice/ivx2.py (IvDual2: value + gradient + packed symmetric
Hessian intervals, same primitives and rigor model as ivx, identities in
the docstring), fmodel.forward_iv2 (Hessian enclosure over a box; the
tracer takes a class hook), risley_lattice/certify_det2.py (the
certificate), experiments/certify_det2_battery.py.

Validation of the AD: bitwise parity of values and gradients with
forward_iv; Hessian vs finite differences 1e-7 relative; containment of
exact Hessians at 40 random interior points of a box; enclosure pessimism
median 14x (the L3 of the Hessian).

Mathematics (docstring of certify_det2 + paper Prop. validated):
  MVT on each gradient component along [0, x] in scaled coordinates:
    d_k f_i(x) = d_k f_i(0) + sum_l x_l H0_ikl + rho_ik(x),
    |rho_ik| <= sum_l |x_l| Hrad_ikl,   H0 = fp midpoint Hessian (any
    reference matrix works), Hrad = box enclosure radius (same midpoint,
    since midpoint-radius arithmetic has radius-independent midpoints).
  ENCLOSURE: |delta*| <= Phi(|delta*|),
    Phi(d) = nu + |E0| d + 1/2 (|G|[d] + |C| Hrad[d]) d,   G = C H0 EXACT
    (A-blas rounding only; this is where the cancellation is kept).
    Closure test Phi(r) <= r; iterate downward, every iterate valid
    (Phi monotone). The 1/2 is int_0^1 s ds.
  INJECTIVITY: K(r) = |E0| + |G|[r] + |C| Hrad[r]; beta_r(K) < 1 forces
    Delta = 0 (weighted-norm kernel argument).
  Search (heuristic, rigor in the final triple): eps-inflation seeded by
    nu, grown by the image Phi(r), shrunk when the nonlinear excess
    (Phi(r) - nu)/r >= 1 (beyond the fold); eta* by geometric bisection,
    each probe seeded by the previous closing box rescaled by eta ratio.
Cost: ~0.8 s per box evaluation (numpy per-op overhead; packing the
Hessian did not change wall time), ~3 min per case for the eta* bisection.

### Battery (results/_certify_det2.log, certify_det2.jsonl; 5306 s)

26/30 solved (same set), 26/26 CERTIFIED (case 22 now closes),
coverage 26/26 at 2x floor AND 26/26 at eta*_2 (zero misses).
eta*_2: min 1.3e-6 (case 20), median 1.2e-4, max 4.1e-4.
Gain eta*_2/eta*_1: min 3843x, median 7866x, max 25397x.
Bounds at 2x floor unchanged vs first order (noise-term dominated there).
Hardware (SOLVED = sensor error <= eta*_2):
  1e-11: 26/26 (first order 25)   1e-9: 26/26 (21)   1e-7: 26/26 (0)
  1e-5: 24/26 (0)   1e-4: 15/26   1e-3: 0/26.
The two 1e-5 holdouts are cases 20 and 22 (eta*_2 1.3e-6, 2.9e-6).

### What limits the reach now

The O(r^2) remainder |C| Hrad[d] d still pays the double absolute value
and the ~14x interval-AD pessimism of Hrad. Achieved eta*_2 sits 3-10x
below the true Kantorovich limit measured by vertex sampling. Next lever
if needed: third-order remainder (exact C T0 products, interval fourth
derivatives) or centered/affine forms for Hrad. The inf-norm worst-case
data model (rowsum|C| in nu) is inherent to A-data and not a loss.

### Lean: 12 theorems, zero sorry (build green, 8710 jobs)

Added to Certificate.lean: monotone_fixedpoint_invariant and
monotone_iterate_bound (the nonlinear monotone map iteration of
certify_det2; every iterate valid), weighted_contraction_zero (the
beta_r < 1 exclusion argument in the box-adapted norm; proof by the
maximal ratio |Delta_k|/r_k). formal/README.md table updated.

### Paper (main.tex, compiles 0 errors)

Prop. validated rewritten in the second-order form (eq:Kmat, eq:bounds
with Phi, eq:gradmvt, weighted beta_r, monotone iteration from r), new
"Why second order" paragraph (the cancellation argument + the affine
geometry structure), eta* paragraph ("certifiable-noise threshold",
second-order argument, seeded bisection), Prop. sheet now with
K_half = E0 + 1/2(|G|[r] + |C|Hrad[r]) on the closing box (linear map
dominates Phi on [0, r], invariant for every eps <= eta*), Cor. wording.
Placeholders untouched (campaign design unchanged); A-arith now covers
second-order interval differentiation.

### Also this session

experiments/sabotage_det2.py: regression test of the dichotomy with
corrupted answers (outcomes: refused / covered / truth outside box;
required violations 0). experiments/hardware_map.py moved to the
second-order sheet (formula_sheet2, hardware_verdict(order=2, sheet=...),
grid to 1e-3; first-order results preserved as hardware_map.jsonl).
Results of both appended below when finished.

### Same session, later: A9 + interim sabotage count

experiments/assumptions.py gained A9 (second-order interval AD): midpoint
parity with forward_iv True, Hessian vs finite differences max rel
6.1e-8, containment violations 0/40 interior points. PASS (A1-A8
unchanged: all PASS, A7 basin 29/28/26/24 of 30 at x0.5/1/2/4).
sabotage_det2 (cases 1, 20, 22; 135 corrupted answers): interim 45
trials, outcomes refused / covered only, 0 violations. The second-order
hardware map (hardware_map.py) runs at ~30 min per case because failing
bisection probes spin the full 40-iteration search; the SOLVED counts
are already fixed by eta*_2 (certificate battery); left running, log in
results/_hardware_map2.log. Search speed-up (bisection on the box scale
along the current shape instead of grow/shrink alternation) is the
obvious next engineering step; it changes no rigor.

### Sabotage test FINAL (results/_sabotage_det2.log, 2176 s)

135 corrupted answers on cases 1, 20, 22 (N1, ax1, ay1, ng1, d_W, gap,
bm_px and random directions; scales 1e-7..1e-3 of range): refused 42,
closed with truth inside the box and covered 93, truth outside box 0,
VIOLATIONS 0 (required 0). The dichotomy holds on every trial.
Exposition remark updated with these numbers.

### Hardware map FINAL, second order (results/_hardware_map2.log, hardware_map2.jsonl, 8130 s)

26 formula sheets (K_half sheets on the closing box), coverage 26/26
(zero misses), beta_half 0.40-0.44. Classification (tol 1e-3 of range):
  1e-11, 1e-9, 1e-7: 26 solved / 0 impossible / 0 increase-T
  1e-5: 24 / 0 / 2      1e-4: 15 / 0 / 11      1e-3: 0 / 3 IMPOSSIBLE / 23
The three IMPOSSIBLE verdicts at 1e-3 are certified by the minimax
floors (two-point witnesses), the first non-empty IMPOSSIBLE column on
the battery. Speed floors ~1e-12 Hz at eps 1e-9, witness deviations
~1e-9 as before. Slides table and exposition updated accordingly.

## 2026-09-07: Separable completion, two new recoveries, explicit clock ambiguity

Implemented an optional completion in risley_lattice/separable.py using the
affine geometry structure recorded on 2026-09-06. Eliminate d_W, gap, bm_px,
bm_py by bounded linear least squares at every nonlinear step (18 -> 14
nonlinear coordinates). Propagate affine ray-position coefficients; use the
smooth direction-ratio algebra from fmodel instead of the arccos/tan round
trip for initialization. A batched complex-step derivative supplies the FULL
variable-projection Jacobian, including its residual-dependent term, computed
with QR. Scale nonlinear coordinates by their box ranges. Final polishing
and acceptance still use the canonical numpy vec2pat. No certificate or
canonical forward-model code changed.

solve18(pattern) remains the original default. completion="separable" selects
the raw new engine; completion="hybrid" tries that engine, then runs the
original solver if its canonical MSE does not pass, retaining the smaller
residual. The raw reduced stage is capped at 250 evaluations and final polish
at 100 per call (smaller caller caps apply); numerical exceptions fall back
to the original completion budget. The comparison measures this combined
implementation, not an ablation of individual changes.

Full paired canonical seed-2026 battery, 200 samples / 10 seconds, same
parameter criterion as solve18_battery (max absolute error < 1e-3), pinned
BLAS, NumPy 2.3.5 / SciPy 1.18.1:
- Original: 26/30. Raw separable: 27/30.
- New recoveries: case 10, max error 1.435e-11, MSE 2.132e-24, zero rung;
  case 11, max error 2.858e-9, MSE 1.069e-22, recal+flip1.
- Raw regression: case 30 (original zero rung succeeds; raw separable fails).
- Raw remaining failures: 4, 18, 30. Original failures: 4, 10, 11, 18.
- On the 25 cases both engines solve: median paired speed ratio 1.865x;
  median original time 1.530 s, median raw separable time 0.788 s.
- Raw recovered-case median max-parameter error 1.945e-11; worst 3.673e-7
  (case 22, still certified and covered). Precision was not uniformly improved.
- Total solver time: original 788.95 s, raw 91.25 s. This aggregate includes
  shorter failure budgets; use shared-success timings for the main speed claim.
- 26/27 raw recoveries pass second-order deterministic certification at
  max(2*data_floor, 1e-12), and all 26 bounds cover the actual errors.
  Case 10 is the exception: physical TIR margin -0.08908 on retained data.
  Recovering core's TIR-clipped synthetic pattern is NOT a physical no-TIR
  certificate. The benchmark records refusal rather than claiming a guarantee.

Hybrid integration runs on cases 30, 10, 11, 1 all recover:
- case 30 via original fallback, max error 1.478e-12, certified and covered;
- cases 11 and 1 via separable, certified and covered;
- case 10 via separable, the same documented physical certificate refusal.
The paired component runs plus these integration checks support the 28/30
union (all original recoveries plus 10 and 11), with 27 certified cases.
A separate full 30-case hybrid sweep was NOT run. The unresolved union is
4 and 18. From measured component times, the hybrid median shared-success
speed ratio is 1.833x and total 476.12 s; these are DERIVED, not fresh hybrid
timings. Do not label them as a separate measured hybrid battery.

CORRECTION TO EARLIER FAILURE CLAIMS: the old blanket description of the
T=10 failures as information-theoretic limitations is not justified for
these noiseless data. Case 11 now recovers at the SAME observation length
with a deterministic certificate. Case 10's clipped numerical inverse also
recovers. These experiments do not establish identifiability at arbitrary
sensor noise, and continued solver failure on cases 4/18 is not an
impossibility proof.

Validation:
- affine/smooth versus canonical forward parity on all 30 cases: worst
  max-coordinate discrepancy / max(1, max|pattern|) = 1.443e-11;
- reduced Jacobian versus independent centered directional differences:
  worst relative error 8.535e-10 for interior cases, 2.183e-9 with active
  geometry bounds (two distinct active sets);
- forward parity at 320 samples / 16 seconds and 173 / 8.65 also passes;
- no new noise or hardware campaign performed.

Clock-free API: risley_lattice/clockfree.py, solve18_clockfree(pattern).
Requires ORDERED UNIFORM samples; returns cycles/sample, signed speed ratios,
and the other fifteen parameters in the original conventions. Phases are
relative to the first sample and still obey the existing parameter box.
The original spectral priors remain in virtual sample-index units (nominal
fundamental cutoff 0.005 cycles/sample, box maximum 0.175).
This is an explicit time-unit reparameterization of the existing problem,
NOT recovery of ordering from an image.

Constructive non-identifiability witness: phase depends on N_i*dt. Halving
all speeds and doubling dt leaves the canonical data bitwise identical
(tested on case 1, 200 samples / 10 vs 20 seconds). The one clock-free
recovery maps to both physical vectors at the appropriate dt with error
1.259e-10. Absolute Hz needs one real clock calibration; the API requires
a finite positive dt for conversion. Raw unordered photograph inversion
remains unimplemented and unresolved here.

Reproduction:
  python experiments/separable_battery.py --certify
  python experiments/separable_battery.py --hybrid --cases 30,10,11,1 --certify --output experiments/results/hybrid_checks.jsonl
  python experiments/separable_battery.py --checks-only
Results: experiments/results/separable_battery.jsonl (60 component records),
hybrid_checks.jsonl (4 integration records), separable_summary.json (measured
and derived quantities distinguished). Usage/math: experiments/SEPARABLE_RECOVERY.md.
SciPy installed locally into ignored .codex-deps for the Windows runtime.

## 2026-09-07: Static etch work separated; lattice bounds resume

The user requested the etch research remain a separate branch. It is preserved
as research/etch-recovery, commit 66200d1bd3181aa0ce656c600518b228d733c9b7,
with a standalone checkout at ../Wedge-etch-recovery. That branch retains the
complete etch research log below the original marker, code, experiments and
results, plus its shared current lattice/interval dependencies. The etch-only
files have been removed from this main checkout after verifying the committed
copy. Existing pending lattice, formal and paper changes were preserved.

Main focus resumes deterministic frequency-lattice recovery bounds, including
per-parameter precision, certifiable noise reach, exclusion regions and
constructive hardware lower bounds. Statistical heuristics remain excluded
from guarantees. The last full baseline has 26/30 solved, 26/26 certified and
covered, eta*_2 median about 1.2e-4; the separable/hybrid work above is distinct.

### 2026-09-07: L1 inverse proposals tighten all 18 deterministic bounds

Added risley_lattice/minimax.py. For the scaled Jacobian J, each row of C
minimizes ||c||_1 subject to c J = e_j^T (QR-conditioned HiGHS proposal).
The certificate needs any approximate C, not an exact LP solution: all
finite residuals enter interval E0 = |C J - I| and the second-order
Hessian products. LP tolerances supply no guarantee. Optional
preconditioner="minimax" in certify_det2/certify_eta_max2 and hardware
sheets; the pseudoinverse and default lattice recovery remain unchanged.

CORRECTION TO EARLIER TIGHTNESS LANGUAGE: rowsum|C| is inherent for fixed C
under componentwise bounded data noise. Choosing C as the L2 pseudoinverse
is avoidable and was an additional source of looseness.

Paired certificates reuse the stored standard estimates (26/30) from
separable_battery.jsonl, with noiseless synthetic observations and specified
hard uncertainty bounds. This is not a new noisy-recovery campaign.
At eta=1e-7: both versions close 26/26; truth is in each closing box and
covered in all 26 new certificates. Across 468 coordinates, old/new bound
ratio min 1.3506, median 1.72349, max 2.6902, regressions zero.
At historical numerical data floors: median gain 1.68818, no regressions.
At historical eta*_2: fresh minimax closes 26/26, fresh unseeded pinv 17/26;
shared-case median gain 2.19602. These boundary search failures do not
invalidate the historical warm-seeded certificates or prove impossibility.
No new maximal-noise search was run, so the old eta* values are unchanged.

Mask correction: the first new campaign omitted deglitch_mask; case 30 was
refused on a physical margin. It was rerun with the standard 196 retained
samples and merged into minimax_bounds.json. The other 25 evaluated cases
retain all 200 samples, so their results were unaffected. Four original
unsolved cases were skipped, not recategorized as certificate failures.

LP duals also propose coordinate-specific alternatives. Cases 1, 20, 22
at eta=1e-7: all 18 pairs per case have certified model separation <=2eta;
BOTH endpoints fit the actual observed pattern within eta; all 54 pairs
are inside the corresponding certificate boxes. Half their parameter
separation is a constructive uncertainty floor at those observations.
Upper/floor ratios: case 1 median 1.00826, worst 1.00873; case 20 median
1.03367, worst 1.11534; case 22 median 1.01731, worst 1.03416. Thus all 18
case-1 bounds are within 0.9% of the demonstrated unavoidable ambiguity.
Eight bisection steps find witnesses; no claim of universally optimal LP
solutions, witness spans, or tightness on the other 23 cases.

### Hardware accuracy correction and fixed-ceiling sheets

Found hardware_verdict's SOLVED branch checked certificate availability
but omitted the requested parameter tolerance. It now requires EVERY
outward-rounded scaled bound <= tol. Missing accuracy is unresolved
(legacy INCREASE_T label); no guaranteed observation time is fabricated.

CORRECTION to the hardware-map FINAL counts above, tol=1e-3 of each range:
saved pseudoinverse sheets give 16/0/10 at eta=1e-5, and 2/0/24 at 1e-4
(SOLVED/IMPOSSIBLE/unresolved), replacing 24/0/2 and 15/0/11. The old
24 and 15 count certificate availability, not requested accuracy. The
26/0/0 low-noise rows and 0/3/23 at 1e-3 are unchanged by this audit.
hardware_accuracy_audit.json derives the correction from saved coefficients;
raw historical sheets remain untouched. Exposition and slides corrected,
rebuilt without warnings, relevant pages rendered and visually checked.

Added formula_sheet2_at: independently certify a supplied noise ceiling and
derive the affine accuracy sheet, avoiding a fresh ceiling search. Fresh
minimax sheets confirm all 26 historical eta*_2 values. At tol=1e-3 they
meet accuracy on 26 cases at eta=1e-7, 17 at 1e-5, 2 at 1e-4. Case 3 is
newly certified at the 1e-5 accuracy target. Uniform sheets may be looser
than certificates evaluated specifically at a smaller noise level.

Reproduction and limits: experiments/BOUND_TIGHTENING.md.
New experiments/minimax_bounds.py writes full paired certificates,
actual-data witness pairs, and fixed-ceiling sheets; --summarize derives
minimax_summary.json. experiments/minimax_validation.py passes analytic
LP, accuracy verdict, and invalid noise-input checks. All new full physical
certificates/witnesses are interval checked under the existing arithmetic
assumptions. No changes to canonical physics, solver default, or Lean source.
Higher confirmed noise ceilings, global exclusion, and full-battery
coordinate lower-bound comparisons remain open; local coverage is not a
global identifiability theorem.

## 2026-09-15: Lisa's large campaign found in Gmail; preliminary report audit

Correcting the earlier email-status assessment: the Benedict Outlook thread
did not contain the latest delivery. Lisa's September 10 Gmail message in
the subject "Claude" links risley_results.tar.gz, summary.txt, analysis.txt,
and merge/finalize/aggregate/analyze scripts. Her September 8 note says the
cloud app was stopped at 669,497 runs with x18; the later analysis reports
669,574 retained cases. The 77-row difference is not yet reconciled.

The unchanged downloaded reports are saved under
experiments/results/lisa_2026_09_10/. They REPORT, not independently recounted:
669,574 noiseless cases; cumulative recovery 83.47%, 94.25%, 96.51%, 97.25%
by T=10,20,40,80; 651,172 recovered cases with x18 and 18,402 unresolved.
These last two counts sum correctly. This is substantial numerical-recovery
evidence, not a 669k deterministic physical-certification campaign, and the
exact producing solver/runner revision remains unverified.

Read the four analysis/preparation scripts via their Drive previews; none
was executed. The 221 MB raw archive download was blocked by Codex's browser;
the user was asked to save it locally. Raw-data audit remains pending at
this checkpoint. No new solver experiment or cloud run was launched.

Material interpretation issues: A1 labels T_req <= T_solved as sufficient,
which does not test recovery at T_req, and reverses the interpretation of
T_solved/T_req < 1. Its 308 unresolved cases with T_req <= 80 are statistical
prescription failures, not violations of certify_det2. Four noiseless
duration points do not prove a universal T^-3/2 recovery law or a permanent
2.75% impossibility floor. A6's printed interpretation about basin-margin
ratios near one contradicts reported ratios 0.07, 0.13, 0.20. Failure labels
remain diagnostics, not proofs of their stated causes.

Provenance issues to audit: merge key omits seed/source identity; tag priority
selects the first row; finalization drops rows missing min_cycles; parsers
skip malformed JSON. Whether these affected the reported rates is unknown.
Preserve null-x18 failures and all excluded-row counts. Do not run the
supplied merge scripts over current results: they move existing files.

Detailed source links, evidence limits, and checklist:
experiments/results/lisa_2026_09_10/AUDIT.md. Updated
paper/TIME_SERIES_RESEARCH_PLAN.md: audit/reuse this campaign first, diagnose
a stratified subset, then integrate the current hybrid/deterministic method
and perform a modest frozen evaluation. The earlier 30-case integration
gap remains real; repeating the large noiseless campaign is not the priority.

### Same session: raw archive available; independent recount completed

The archive subsequently appeared at C:/Users/josep/Downloads/risley_results.tar.gz.
Read it directly without extracting or running any member. Added the independent
read-only auditor experiments/audit_lisa_archive.py. Archive SHA256:
beb9e1e22cc0c57aacb52e4ed77566658094440e34a95793a506b46076ea8914.

Raw inventory: 24,024 JSONL files, 713,572 rows, one seed (424242), adaptive
and snr=null throughout. Deduplication under the supplied tag priority removes
43,983 rows, leaving 669,589 unique identities; 15 lack required diagnostics,
leaving exactly 669,574 retained cases. No malformed/missing-identity rows or
cross-seed key collisions were encountered. There are 204 duplicate comparisons
whose T_solved values differ (comparison count, not necessarily unique cases).
Exact source/environment provenance and this variability still need review.

Independently regenerated truth with current model.case_at and checked every
finite saved vector: 842,126 retained rungs, 7,945 null-x18 rungs, 834,181 finite
vectors; max discrepancy between stored and recomputed parameter error = 0.
No vector-shape, ladder, T_solved, or successful-final-rung inconsistency found.
Recomputed cumulative recoveries:
T<=10: 558,919 / 669,574 = 83.4738206681%
T<=20: 631,053 / 669,574 = 94.2469390986%
T<=40: 646,198 / 669,574 = 96.5088250141%
T<=80: 651,172 / 669,574 = 97.2516854000%.
All 18,402 unresolved cases and the delivered failure-class counts match.
Unresolved with numeric T_req<=80 = 308, >80 = 9,594, no numeric T_req = 8,500.

The selected records contain no singular-value spectra, actual sample masks
(only counts), or second-order deterministic boxes/bounds. No forward solve or
physical certificate was rerun. This validates the saved numerical-recovery
statistics, not physical validity, global identifiability, noisy-data accuracy,
or the newer hybrid/minimax pipeline. Case IDs are noncontiguous through 995899;
unfinished-task selection needs assessment before generalizing population rates.

Compact audit: experiments/results/lisa_2026_09_10/raw_audit.json.
All unresolved cases with full trails were saved outside Dropbox at
C:/Users/josep/.codex/visualizations/2026/09/15/01a0a318-de6d-7990-bd5a-b7352ee3b92f/lisa-raw-audit/unresolved_cases.jsonl.
Updated the evidence audit and paper plan to reflect completed recount and the
remaining provenance/integration work. Original reports and archive preserved.

### Same session: failure-driven algorithm improvement and deterministic limits

User authorized working through the downloaded failures to establish hardware
restrictions or improve the algorithm. Added a complete unresolved-tail inventory:
18,402 cases, 1,139 null final vectors, only 371 with all signed speeds within
1e-5, and 136 WRONG vectors passing the old MSE<1e-12 rule. That residual rule
is not an accuracy certificate. Fixed selections use SHA256(seed,case), two per
exclusive label combination (31 cases); no selection by new recovery outcome.

Saved-estimate separable refinement at T=10 recovered only one of those 31
(476502), whose full physical branch refuses. An FFT CLEAN ablation exposed weak
lines missed by the pencil. Added optional frontend='fft': twelve line slots,
near-unregularized B=1 subtraction, unchanged regularized higher-order lattice
selection. The existing solve18 defaults remain standard/pencil.

Added risley_lattice/windowed.py::solve18_windowed. Phase error 2*pi*dN*t makes
long-record completion sensitive to initialization. Frequencies use all T=80
samples; physical completion first uses the genuine first T=10 prefix, followed
by full-record evaluation/polish. Both candidate selection and stopping are
data-only. This is an optional bounded candidate strategy, not global convergence
or an accuracy guarantee. Full-record masked MSE is returned explicitly.

On 12 preselected archived failures, identical windowed budgets recover 2 with
pencil, 4 with FFT; the data-only retry policy has union 5. Fresh production-helper
integration reruns confirm all five: 37551 (error3.98e-11),199242(2.90e-10),
274881(3.71e-9),515381(7.91e-10),476502(3.21e-12). Only FIRST THREE pass interval
physical checks on ALL 1600 observations. Cases 515381 and 476502 fail unmasked
TIR-margin checks. All five pass second-order conditional local bounds on the
RETAINED FIRST-200-SAMPLE subset at eta=1e-8, with truth in their local boxes and
inside every bound. This does not certify omitted samples or the whole 80s
physical branch. We did not pass nonstandard data to the standard-grid certifier.

The 'rank-deficient' archived case199242 recovers: the label was not physical
nonidentifiability. Two direct full-record fitting pilots were stopped due cost:
the first had no completed row; the capped retry finished25034 and29640 in
about63/66s with neither recovered, then was stopped during37551.
Raw-basis/joint-amplitude trials on four
cases added no recovery; extra polish reduced case25034 to .00363 (still fails
.001), and55086 remained unresolved. All outcomes preserved; no invented success.
Paired development trials are not held-out rates; timing processes overlapped.

Added ambiguity.py::certify_pair for explicit-grid, interval-checked two-system
witnesses. ALL1600samples, no mask, on12 hash-selected old MSE false accepts:
12 endpoint pairs physically interval-checked;11 force some native-coordinate
worst-case error >1e-3 when eta=1e-5 model position units. BOTH endpoints fit
the actual observation at that eta. No statistical heuristic in this argument.
The remaining pair is compatible but its half-separation is too small to prove
failure of that tolerance. A negative result is not classified impossible.

Concrete hardware ambiguity: case257705(first wedge .012954deg), both systems
fit the actual80s observation within4.577e-7, but glass-index uncertainty floor
is .032146. Case470640 has glass-index floor .001403 at allowance<1.437e-7.
These are conditional nonzero-noise restrictions, not noiseless impossibility,
an optimal sensor threshold, a universal wedge cutoff, or a measured hardware
specification. All11 tolerance failures involve glass index. Independent glass
calibration/narrower priors/additional informative data are appropriate next
tests; none is yet proved sufficient. Exactly zero wedge makes its speed and
phase vanish from the model, an actual structural restriction.

Validation: analytic flat-plate two-point example, strict tolerance comparison,
actual/common-observation distinction, input/grid guards; five production-helper
integration checks with subset certificates; unchanged default hybrid successes
on seed2026 cases1,11,30. All passed, as did git diff --check. No cloud runs,
messages, commits, pushes, physical-model edits, or Lean changes.

Full mathematical argument, qualification of masks/noise/units, reproduction,
unsuccessful attempts and paper priorities: experiments/LISA_FAILURE_FOLLOWUP.md.
Saved records and source/runtime hashes: experiments/results/lisa_2026_09_10/.

### Full 18,402-case classification and a corrected identifiability distinction

User requested the classification for the whole tail or stronger theory. Completed
all18,402 cases, no omissions, duplicates or runtime errors, in527.83s using4
local processes. All1600samples/T80, no masking. Dataset/source hashes frozen.
Proved physical-branch violations:2,643. Certified admissible:15,759. EVERY
admissible case has a verified two-endpoint witness and an explicit noise
threshold at which its half-separation exceeds the historical native .001 target.
These are sufficient ambiguity thresholds, NOT optimal noise boundaries.

At eta=1e-5 model position units and native tolerance .001:2,643 physical
exclusions +6,701 certified accuracy impossibilities +9,058 unresolved=18,402.
Original campaign is noiseless: this is NOT a proof of original noiseless
failure. Counts of admissible cases with native ambiguity at eta1e-9,1e-7,1e-5,
1e-3 are0,200,6701,15365. Same stored pairs against .001*RG tolerances give
0,26,1498,2090; directions were not separately optimized for that scaled target.
Witness noise thresholds min1.774e-9,median1.461e-5,max.04435. No universal
hardware wedge cutoff or sensor specification is inferred. Witness proposals
often targetd_W(9486cases); the earlier12glass-heavy examples were a special
false-accept selection, not a description of the entire tail.

New fmodel.forward_point uses the identical interval trace with zero AD seeds,
omitting the unused Jacobian. Against forward_iv: exact value/radius parity on
56 physically passing cases and4 matching refusals across the30-case battery
atT10/T80. Physical exclusion now requires a NEGATIVE UPPER bound on a signed
condition; a failed lower bound alone is inconclusive. _check attaches the
upper bound/sample index/proved_violation metadata. Corrected misleading
MarginError prose. Existing physics/value arithmetic unchanged.

Weak-direction proposals solve a linearized cancellation problem with fixed
coordinate displacement using an SVD-based inverse Gram matrix. The prefix
Jacobian and its numerical rank are proposals only. Finite endpoints must pass
box, physical and actual-observation interval checks on all80s; the triangle
inequality supplies the error floor. No Fisher/statistical guarantee is used.
Truth proposes simulation witnesses, never initializes blind recovery.

Stronger theory:3,048 failure cases have exactly equal speed magnitudes, driven
by the generator's minimum-speed clamp creating atoms at+/-0.15. All6predeclared
collision cases29640,55086,128325,313904,73884,357166 nevertheless have CERTIFIED
LOCAL INJECTIVITY of the full18D map in nonzero boxes around truth atT10.
Contraction factors .0575--.3684. This is an oracle-centered local theorem audit,
not global uniqueness or blind recovery. Distinct speed magnitudes are NOT
necessary for local full-model identifiability; they are an assumption of the
earlier independent-generator spectral method. Do not classify equal speeds as
a universal hardware impossibility based on that initializer assumption.

New optional collision.py::solve18_collision proposes repeated signed observed
generators and bounded amplitude splits, then fits nonlinear physics. Blind
recovery on the6cases succeeds on29640(error7.137e-11) and128325(2.570e-12);
four remain unresolved. Fresh reruns confirm both; unmasked80s physical checks
pass; retained-prefix T10/eta1e-8 local certificates cover truth in their boxes.
Together with earlier windowed work:7targeted numerical rescues,5full-sample
physical. This is NOT a full18k solver rerun. Frozen classification knows5prior
rescues; derivedfindings overlays2new ones. Recovery and finite-noise ambiguity
can coexist:274881 and29640 are examples. Default solver unchanged.

Validation: all input identities/hashes accounted, zero errors;48additional
full18-seed AD replays(24witness cases,24physical violations) agree with faster
point path. Analytic ambiguity and strict-tolerance tests pass, as do new
collision recovery/physical/certificate/input checks. All results checkpointed;
no cloud, external messages, push, commit or Lean edits.

Full report:experiments/LISA_FULL_CLASSIFICATION.md. Per-case proofs, manifest,
audit and derivedfindings:experiments/results/lisa_2026_09_10/classification_all/.
OutputSHA256:a64f0f61281d4e0fe95d2d40c63d895a2dfd83c28eebd30b7e14f71790c4bcfe.
Next: collision/near-relation initializer evaluation on a frozen cohort;
application-specific hardware/noise targets; remaining9,058 unresolved at the
reference settings. Physically audit successful campaign cases before claiming
recovery rates for the physically admissible subpopulation.

## September 16 — user requires continued work on the unresolved tail

Work in progress, recorded to preserve the research decisions. The criterion
remains original noiseless native max error <.001. No noise/tolerance adjustment
is used to turn open numerical cases into impossibility claims.

New relations.py preserves a two-generator signed frequency hypothesis during
initial fitting and enumerates both physical orders for opposite-sign equal
speeds. Earlier collision.py omitted one order and released speeds prematurely.
Same six exact-collision cases improve from2/6 to5/6: new rescues313904(6.31e-13),
55086(4.31e-9),73884(7.04e-8);357166 remains open after the first continuation
and rest-grid attempts. No true parameters enter these initializers.

New frequency_candidates.py screens physical frequency triples with speeds
fixed, then releases them. Frozen stratified30-case development cohort yields
18rescues; clusters.py closes9of the remaining12 through repeated-generator
fitting followed by splitting on a prefix: combined27/30. The final3have weak
fundamentals present in the extracted line list but discarded by amplitude/
screen ranking; a broader candidate test is running. These are development
results, not held-out/population recovery rates.

The339admissible archived near-fits(MSE<1e-8) are undergoing paired saved-estimate
polish: current120-budget full-record route versus1000-budget prefix route with
canonical full verification. Three prefix pilots recover367816,693471,13901.
Controlled700-iteration ablation for367816 shows ORIGINALgradient tolerance
also recovers in509evaluations; do not attribute the improvement to disabling
gradient stopping. Hand-written Gauss-Newton line search failed on all3pilots.

Whole-admissible-population local-identifiability audit running on15,759truth
centers. Validated||C J-I||<1 proves rank, then explicit interval boxes prove
local injectivity. No inference of global uniqueness or blind recovery. One
very weak-wedge case157014 needs a weighted norm for an explicit anisotropic
box: beta_weighted=.35664, unweighted>101on that samebox. Exactly zero wedge
negative control is correctly refused. Smooth complex-step Jacobian agrees
with interval midpoint to4.4e-16relative in the control test.

Current methods, evidence paths, limitations: experiments/CLOSURE_WORK.md.
Default solver and frozen September15classification remain unchanged.

### September 16 completed theorem audit, cohort closure and full replay launch

Completed all15,759 admissible cases in1035.65s with2workers. Every case has an
explicit certified locally injective box:15,757ordinary max-norm boxes plus
weighted boxes for157014(beta=.3566373) and116873(.0701030). The latter even
failed the unweighted point test(1.166879): certificate failure was not rank
loss. Full accounting and18additional replays(16hash-selected +2weighted) pass.
No global uniqueness or blind-recovery conclusion follows from these local boxes.

Near-fit cohort339: original120-budgetfull fit124recoveries; extended1000-budget
prefix291. Glass grid adds36/48; exact u=(n-1)tan(ax) reparameterization removes
curved glass/wedge optimization valleys in further weak cases. Chain-rule test
relativeerror3.92e-8. Residual-frequency proposals repair missing weak speeds.
Three final same-speed cases13936,511874,99565 are solved by small amplitude
shares(.01/.99,.1/.9) rather than the earlier moderate splits. ALL339now recover.
The gain transformation preserves the exact forward model but uses a restricted
safe rectangle in gain/index coordinates; no global domain-completeness claim.

The30stratifiedcases close30/30after preserving all12observedlines and20screened
candidates solves260303,145328,649657. All6exactcollisiondevelopmentcases close;
357166 needs independent glass starts and achieves4.36e-8. Integrated frozen
ladder passes7/7developmentchecks and16/16new hash-selected cases excluded from
the339+30+6developmentcohorts. No tuning on the fresh16 during that run.

Independent summary recomputes every stored error and picks candidates by FULL
unmasked canonicalMSE without truth. Exactly391unique cases,391recovered,
391pass all1600physical sample checks. This is375adaptive developmentcases+
16freshpilotcases, not a population recovery percentage. Full errorcertificate
checks cover357166,649657,674223;723421 is numerically recovered but certificate
refuses the tested4.87e-9synthetic error allowance. Refusal preserved explicitly.

User's requirement to keep resolving the population: launched a6worker replay
of the remaining15,368admissiblecases viafull_recovery_campaign.py. A complete
source snapshot is imported by workers; original input and prior391evidence
are hashed. Checkpoints and atomic progress summary under
experiments/results/lisa_2026_09_10/full_replay_v1/. Initial rows recovered and
canonical residual replays pass. Full run NOT complete; never count queued cases
as solved. Any new numerical failures require further diagnosis, not relabeling.

Reports:experiments/CLOSURE_WORK.md; closure_summary.json and .cases.jsonl.
Local theorem outputSHA256:c78dbc0ed0654b2ded5a22988f3c230522819383d55acc55f8ad740d0229a793.
AGENTS.md/CLAUDE.md corrected the old universal distinct-speed identifiability
claim. Defaultsolver, physicsvaluearithmetic, Lean and external services unchanged.

### September 16 curved finite-noise witness for case 723421

While the frozen population replay continues, followed up its separate refused
error certificate. First wedge3.40225e-6deg; exact gain-coordinate nonlinear
endpoint fits fix ng1 at truth+/-.0011. Full1600sample interval endpoint checks
bound distance from ACTUAL observation by2.3147779513e-9 and2.5363433773e-9.
Thus eta2.54e-9 admits both explanations, with ng1 errorfloor.0011000000000000994
strictly above.001. This proves a noise-dependent accuracy obstruction at the
previous refused4.874e-9 allowance; no claim that any local/looser enclosure
must fail, that this threshold is optimal, or that noiseless recovery is
impossible. Extra priors may exclude a witness. Original numerical recovery
is unchanged. Truth-assisted witness generation is separate from blind solving.

Full interval-AD replay exactly reproduces the two endpoint bounds; lowereta
1e-10control correctly declines the impossibility assertion. Saved nonlinear
endpoints/sourcehashes:curved_ambiguity_723421.json and.audit.json. This improves
the prior sufficient actual-observation threshold4.35e-7 by following the curved
valley instead of taking only a linear weak-direction displacement. Reports
and canvas updated; no frozen classification or running snapshot was changed.

### September 16 first population replay failure repaired

Case271161 is the first new frozen-policy failure, error4.568,mse2.5557e-6.
Finalresidual repair found the correct near-equal speeds but no long local fit
ran afterwards. New observation-only near-relation refinement temporarily ties
the nearest signed-speed pair (within1/T), runs3000-budgetprefixfit, then releases
it. Result2.5441e-10 parametererror; helper replay and independently frozen repair
pass reproduce the result with fullphysicalchecks. Unrestricted extendedfit plus
glassgrid also recovers4.8954e-10, so no claim relation tying is necessary here.

Runningfull_replay_relation_followup.py --follow separately consumes baseline
failures fromfull_replay_v1. Sourcesnapshots/hashes/percaserows are preserved in
relation_followup_v1; summary reports baseline failures and successful repairs
separately. Originalfrozenpolicy still records271161asfailed; adaptiveevidence
mustnotbeusedtoinflate thatpolicy's own recoveryrate. Consumer stops atproducer
completion oronehourwithoutinputand supports --resume --follow. Atthischeckpoint,
85newcasescompleted:84baseline recoveries+1followup repair, combined391+85=476.
Fullpopulationrun stillincomplete; future failures requirefurtherdiagnosis.

### September 16 — user stopped the local reruns

The user explicitly instructed not to rerun these cases. Stopped the population
replay parent, its six workers, and the follow-up consumer; verified all eight
processes exited. Completed checkpoints and frozen source snapshots are retained.
Do not restart these jobs or launch further recovery reruns without fresh explicit
user authorization. Continue from the archived evidence and mathematical analysis.
Earlier statements that the full replay is running are superseded by this stop.

### September 16 — evidence-led mathematical synthesis, no new numerical runs

User reaffirmed: use existing numerical results to guide mathematical rigor;
no reruns. This pass used saved files, algebraic derivations and manuscript
editing only. No solver, forward evaluation, certificate battery, cloud job,
or stopped process was run or restarted. Three separate read-only reasoning
reviews checked the local-certificate logic, weak-wedge mechanism and manuscript
claims. The new theorem section received two mathematical reviews and corrections.

New paper/failure_geometry.tex (included in main.tex) proves:
1. In tolerance-weighted max norm with unrestricted estimator outputs, the
   optimal actual-data error is half the compatible-set diameter. Uniform
   deterministic minimax error is omega_tau(2eta)/2. Physical-output restrictions
   retain the lower bound but require a separate equality argument.
2. A weighted interval inverse-defect bound below one gives an explicit LOCAL
   Lipschitz inverse bound; no global upper bound or truth-in-box inference.
3. A flat FIRST prism has exact index/source-position compensation:
   r_n(q)=q/sqrt(n^2+(n^2-1)q^2), b(n)=b(n0)+h[r_n0(q)-r_n(q)]. Matching the exit
   state preserves the entire downstream trace. Zero wedge also hides its speed
   and phase. Later flat prisms can retain time-dependent index information.
4. On a uniformly regular admissible fixed-gain family, double integration of
   a bounded mixed derivative gives ||Psi(u,n')-Psi(u,n)||inf<=K|u||n'-n|.
   K is symbolic, not a newly measured/certified archive constant; no O(u^2),
   optimal sensor cutoff or universal wedge threshold is claimed. Saved723421
   endpoints independently supply the concrete finite-noise obstruction.
5. Temporal collisions aggregate torus coefficients, with additional sampled
   aliases; they can defeat independent spectral readout while physical local
   injectivity remains. Exact gain reparameterization changes no physical
   information when the whole domain and physical loss are preserved.

Corrected main.tex's full-gap ambiguity floor, unjustified eta/g segment floor,
necessary distinct-speed assertion, unconditional rank-P and phase/amplitude
readout claims, physical refusal versus exclusion, certificate-search ceiling,
closure versus tolerance distinction, unsupported prism-count residual claim,
universal recovery/cure-time prose and pending campaign-as-evidence wording.
Added explicit hypotheses to affine sheets. Numerical code, frozen evidence
and Lean sources were not changed. The old rewrite blueprint was archived and
replaced by an existing-evidence/analytic plan; the earlier experimental plan is
marked superseded. Main PDF has not been regenerated and remains an older draft.

Companion evidence map: paper/FAILURE_THEORY.md. Remaining work: quantitative
mixed-derivative constants, local-posterior containment/outside-box alternatives,
later-prism nuisance directions, collision initializer conditions and arithmetic/
source provenance. The saved certificates are conditional implementation audits;
preconditioner hashes and shared-primitive replays are not standalone independently
machine-checked numerical proof objects. Some weighted boxes are extremely small.
Text-only checks found no unmatched LaTeX environments or missing/duplicate labels;
git diff --check passes. Existing result links resolve. Canvas updated with the
mathematical thread; all computational reruns remain stopped.

### September 16 — global inverse design with affine elimination

User requires either a defensible explanation of the whole failure tail or an
algorithm capable of handling it. Preserved the explicit no-rerun instruction.
This pass derived an algorithm and proofs from the model; no forward-model,
solver, interval certificate, experiment, or campaign was executed.

New paper/GLOBAL_INVERSE_DESIGN.md gives four direct propositions:
1. F(q,l)=b(q)+A(q)l reduces nonlinear subdivision from eighteen to fourteen
   coordinates while retaining the complete four-dimensional affine fiber.
   Interval coefficient bounds provide a four-variable outer LP for each q box.
   Sixteen affine sign regions optionally preserve the R|z| dependence.
2. Approximate LP multipliers yield rigorously checkable exclusion and affine
   coordinate bounds, including a norm term for their dual equality defect.
3. A signed data-space direction gives a verified residual LOWER bound for an
   entire region. Numerical fits can propose directions but their local residuals
   cannot exclude regions. No new numerical lower-bound values were computed.
4. Compact regular domains, convergent enclosures, fair subdivision, increasing
   precision and complete LP feasibility processing give outer convergence and
   finite inconsistency/strict-accuracy decisions. Ambiguity needs separate
   compatible endpoint or existence proofs. Boundary decisions are not covered.

Two independent reasoning reviews checked the affine/dual algebra and global
convergence logic. Corrected the LP completeness assumption, separated regular
domain restrictions from affine elimination, and disclosed the noiseless core
versus mathematical F consistency issue. This is reviewed symbolic mathematics,
not a machine-checked theorem or newly executed numerical certificate.

The design preserves ordering and collision branches. A subset of samples can
exclude a region or bound the full-data feasible set from outside; actual-y
ambiguity witnesses must fit the full record. A coordinate-midpoint guarantee
does not itself establish physical admissibility or nonempty feasible data.
Current binary64 ivx is not the unbounded-precision backend required by the
abstract completion theorem. Restricting to positive physical margins changes
the domain and cannot silently omit boundary regions of the original prior.

Global interval inversion and variable projection are established methods;
primary references are linked in the design. No novelty is claimed for those
general methods. The proposed model-specific integration and tight directional
bounds still need an implementation and performance evidence before any fast
all-case solver claim. Fourteen-dimensional subdivision may remain prohibitive.
The 2,643 truth-side physical violations do not by themselves exclude all valid
explanations of those observations. The 15,759 local truth boxes do not give
blind initialization or global accuracy. No original failure was reclassified
or counted as a new recovery in this pass.

Updated the paper blueprint to prioritize global containment, linked the design
from FAILURE_THEORY.md, and updated the existing research canvas. Main manuscript,
PDF, numerical code, saved result records, and Lean sources were not changed in
this pass. All numerical reruns remain stopped.

### September 16 — full eighteen-parameter scope reaffirmed

User rejects weakening the problem to fourteen dimensions. Clarified the global
design, paper blueprint and canvas: all eighteen parameters remain unknown,
inferred from the same data and included in every accuracy check. The proposed
fourteen-plus-four split uses exact affine structure internally; it keeps the
entire four-coordinate compatible set and reconstructs the full eighteen-vector.
It supplies no ground-truth geometry, offsets or other calibrated coordinates.
The full-eighteen requirement does not remove the already stated regular-domain
or conditional-termination limitations. No solver or evidence files changed and
no numerical runs were performed.

### September 16 — literature search and exact algebraic formulation

User explicitly requested stronger mathematical theory for the full inverse.
Searched primary literature in real algebraic geometry, polynomial optimization,
certified homotopy, structural identifiability and spectral recovery. Three
independent reasoning subtasks and two reviews checked the resulting derivation.
No numerical evaluations, installations, certificate runs or solver reruns.

New paper/ALGEBRAIC_INVERSE_THEORY.md derives an exact polynomial graph of the
sampled reduced per-axis model. Eighteen physical coordinates remain unknown:
h=tan(pi*N*dt), p=tan(phase/2), a=tan(wedge), tan(beam), glass and geometry/source
coordinates. On dt=1/20 the transforms are invertible on the full declared
coordinate priors. Cubic rotor recurrences retain all collisions and zero wedges;
positive-root Snell equations and guarded signed ray intersections retain the
current physical branch. Additional ray states are determined auxiliaries.
Positive path length was NOT silently added; fmodel does not impose that check.

Native speed/angle tolerances have polynomial tangent-difference comparisons.
With exact rational/algebraic observations and allowances, rational tolerances
and the declared grid/branch, effective real quantifier elimination therefore
decides compatibility and quantified accuracy, including exact boundary cases.
This is stronger than the earlier interval-refinement completion theorem. It
permits ambiguous or inconsistent outcomes, not universally unique recovery.
The <= tolerance pair criterion and the archive's strict < criterion are
explicitly separated. Estimates in the strict formula are restricted to the
transformed prior box by a harmless native-coordinate clipping argument.

The ideal grid is not automatically bit-identical to np.arange timestamps.
Finite stored rational timestamps also admit a lift by a common time unit and
repeated-squaring rotation graphs, but their algebraic constants may have huge
degree. A justified timing/model/arithmetic allowance is an alternative; none
was calculated or silently added here. Exact native angles/speeds are obtained
through inverse maps of algebraic transformed outputs and need not be algebraic.

Practical candidates: sparse moment/SOS certificates and structured polynomial
homotopy, preserving full-data and physical-branch certification. Current
derivation proves neither affordable algebraic elimination, low-order SOS
exactness, bounded auxiliary variables near grazing, nor homotopy completeness.
Generic identifiability and finite-atom spectral theorems do not cover every
exceptional finite-data case. No archived failure was resolved by computation.

Reviewed corrections include axis-specific face auxiliaries, first-entry-plane
initial coordinates, pair versus estimate threshold factors and strict boundary
handling. Sources, derivation and limitations are recorded in the new note.
Updated paper blueprint/global-design cross-links and existing research canvas.
No main manuscript/PDF, numerical code, frozen evidence or Lean sources changed.

### September 16 — bounded deterministic implementation after fresh authorization

User explicitly asked to push the deterministic theory analytically or
numerically. This authorizes small predeclared checks with hard limits; the old
population replay and repair processes remain stopped. No population recovery
or new inverse run was launched. All eighteen coordinates remain unknown.

Implemented risley_lattice/algebraic_graph.py: a truth-independent sparse
polynomial graph of the reduced sampled model, exact Fraction coefficients,
symbolic algebraic prior endpoints, branch guards and rational observation
constraints. Both the cubic and optional quadratic rotor graphs are available.
The quadratic graph has 44+132*m variables (18 physical), maximum degree two;
at m=40: 5,324 variables, 6,386 equalities and 1,687 branch inequalities.
Quadratic does not mean convex or first-relaxation exact.

experiments/algebraic_graph_check.py checked five fixed systems at 40 samples:
ordinary, zero first wedge, same signed collision, opposite signed collision,
and saved 723421 endpoint. Maximum scaled equation residual 3.22e-16 and quadratic
output difference from interval-model midpoint 8.53e-14. Positive-root negative
control, exact rational observations and zero-wedge invariance passed. These
are numerical witness/parity diagnostics, not certified roots or recoveries.
Final run 2.097 s with a 180 s watchdog. Prior passes during implementation were
also bounded; total graph checks under 8 s. No forward physics was changed.

Exactness controls distinguish k/20 from stored np.arange timestamps (maximum
difference 1/5629499534213120 seconds on this 40-sample check), and exact decimal
glass bounds 13/10..9/5 from binary64 model LO/HI (each endpoint higher by
1/22517998136852480). Neither timing discrepancy nor canonical-model rounding
has a newly proved universal allowance. Angular endpoint root isolation remains
unimplemented. These distinctions are explicit in paper notes and saved checks.

Implemented risley_lattice/affine_exclusion.py: interval coefficient enclosures
over a nonlinear region retain the entire four-coordinate affine prior. The LP
only proposes a direction/multipliers. Final Farkas bounds and residual lower
bounds use exact Fraction arithmetic, including dual-equality defect and input
rounding. Coefficient proofs still inherit existing ivx A-fp/A-libm assumptions
and exact affinity. Rotor arguments are guarded; tangent guards are inherited
from ivx. Failed physical enclosures are refusals, never exclusions.

Four tiny shifted strong-speed boxes excluded at eta=1e-8; all four known-feasible
controls retained, plus a zero-wedge hidden-speed alternative. Wide-noise,
negative-multiplier and elementary-function-domain controls passed. 96 samples
per fixture, T=4.8; latest initial run 1.84 s. Independent stdlib Fraction replay
verified all four signs, bounds and stored rounding inequalities. Nonlinear
radii were about 1e-10 times prior widths, so this does not establish broad-box
pruning. Inputs are truth-assisted synthetic midpoint fixtures, not the archived
observations. No archived failure is reclassified.

paper/ALGEBRAIC_SPARSITY.md gives an explicit running-intersection tree and
auxiliary bounds on a declared regular domain. The implemented quadratic
graph's maximum bag 64 gives first-order moment block 65, independent of sample
count. The implemented cubic order-two block is 1431. Three-sample symbolic
support/connectedness checks passed. 19,200 optical blocks at 1600 samples use
329 MB for one padded packed matrix each; this is raw representation arithmetic,
not measured RAM or runtime. Low-order tightness is open. Closed equivalent
root guards are distinguished from genuinely restrictive positive optical
margins needed for the compact sparse-SOS convergence argument.

formal/Risley/AlgebraicLift.lean adds 9 local lemmas, checked successfully by
lake env lean Risley/AlgebraicLift.lean in C:/Users/josep/lean/risley, Lean 4.33.0,
exit 0, no diagnostics, no sorry. Full Mathlib imports were slow and stopped;
minimal imports completed. No cache download or .lake build in Dropbox.
Repository/external Lean sources and entrypoint match. This proves local
rotation/Snell/intersection/tangent identities, not full graph equivalence.
An independent sparse-rational checker also passed 6 identities and 4 negative
controls. Saved source hashes were independently checked against current files.

Implementation results and remaining obligations: paper/ALGEBRAIC_PROGRESS.md.
Raw proof/diagnostic records: experiments/results/algebraic_2026_09_16/.
The existing research canvas and paper blueprint now reflect fresh bounded
authorization and current results. Main manuscript/PDF and original archive
evidence were not changed in this pass. A practical complete full-18 inverse,
global uniqueness, and an affordable all-case decision guarantee remain open.

The fixed width follow-up then checked three shifted fixtures at five radius
fractions of each nonlinear prior width: 1e-8, 1e-6, 1e-4, 1e-3 and 1e-2.
All fifteen checks completed: eleven exact-verified exclusions and four interval
physical-margin refusals. Largest excluded radius fractions were 1e-4 for
29640 and 1e-3 for 367816 and 723421. All four affine coordinates retained their
full priors. The truth-centered feasible control at 1e-4 was retained.
Refusals are inconclusive, not physical invalidity proofs. Charged numerical
time was 3.84 seconds under a 120-second cap, including a conservative two-second
charge for a Dropbox checkpoint interruption; completed checks were preserved.
This establishes wider regional pruning on synthetic fixtures, not global
coverage or archived recovery. Results: affine_exclusion_widths.json in the
same evidence directory.

### September 16 — full-prior optical theorem and capped global relaxations

Fresh "go go go" authorization was used for bounded deterministic tests with all
18 physical parameters unknown. No archive recovery campaign was restarted and
no archived failure was newly resolved. Full report and links:
paper/DETERMINISTIC_GLOBAL_PROGRESS.md.

Main mathematical result: paper/GLOBAL_OPTICAL_MARGINS.md proves that one
transmitted, forward per-axis prism sends incoming vertical unit component z to
t >= z^2/(2*n). The original stored prior is enclosed by n <=181/100 and z0>=8/9;
delta_(i+1)=(50/181)*delta_i^2 yields positive air-exit bounds approximately
0.2182661483, 0.01316025179 and 0.00004784315669. Glass slope <=5/4 and exit-face
slope <=1/3 imply slope-form propagation denominator >=7/12. The unnormalized
graph denominator bound is 14/39 and the unit-normal bound is 224/663; these are
different conventions. Exact recurrences give finite Cartesian positions and
signed path lengths. The conservative final position bound is about 84 million
model distance units, not a hardware tolerance or useful recovery guarantee.

This CORRECTS the earlier claim that Cartesian auxiliaries could become
unbounded through grazing on this particular three-prism prior. No additional
hardware restriction is needed for these forward/intersection bounds. Exact
feasible homogeneous intermediate scales cannot vanish on the rational prior.
The theorem applies wherever the selected transmitted, forward branch is
admissible; it does not prove a positive exit Snell-root/TIR margin, continuous
admissibility, inverse conditioning, global uniqueness or recovery. Relevant
algebraic/projective/global-design notes and the paper blueprint were corrected.

Added formal/Risley/ProjectiveLift.lean (three lemmas) and OpticalMargins.lean
(three lemmas). External checks in C:/Users/josep/lean/risley completed in
10.109 s and 14.469 s, exit 0, no diagnostics or sorry. Repository/external
sources and entrypoint are synchronized. These supplement the previous nine
algebraic lemmas; complete physical-prior mapping and graph equivalence remain
paper arguments. No Lean build occurred inside Dropbox.

New risley_lattice modules: projective_graph.py (bounded quadratic homogeneous
graph), optical_bounds.py (exact derived auxiliary bounds), polynomial_lp.py
(rational McCormick relaxation), poly_dual.py (exact residual-corrected LP
bounds), moment_cuts.py (exact affine products and nonnegative square cuts),
highs_proposals.py (persistent numerical LP proposals) and sparse_moment.py
(numerical SDP proposals). The LP verifier passed 49 controls; moment cuts
passed 21. Projective graph parity checked three four-sample fixtures, maximum
scaled equation residual 3.06e-16 and output difference 1.42e-14. These parity
checks are numerical diagnostics. Exact optical bounds tightened 232 auxiliary
coordinates on a four-sample check without observed containment violations.

All global tests used one fixed synthetic fixture, exact ideal dt=1/20 and
position allowance eta=1e-6. Truth generated observations only; no local truth
box, known coordinate, initialization or calibration was supplied to a global
optimizer. Angular outer intervals enlarge the native prior, and the relaxed
graph includes closed chi>=0. All 18 parameters were free throughout.

Two-sample SDP: 17.58 s total, 15 s solver cap; four observations only, an
implementation diagnostic. Ten-sample SDP: 35.27 s total, 25 s solver cap;
20 observations, 1730 graph variables, largest moment matrix 19 by 19. Both
statuses optimal_inaccurate, with no useful speed narrowing. The ten-sample
physical moment matrix had numerical rank 18 and its mean had maximum scaled
graph residual about 0.659. No physical solution or exact SDP bound was obtained.
Tested bags were constraint supports plus the physical-parameter bag, not the
previously derived size-65 Cartesian junction tree. No sparse-hierarchy
convergence claim applies to this prototype bag selection.

Ten-sample LP plus 144 exact square cuts: 89.0 s, 10931 lifted variables,
40 objectives, nine exact certificates and 31 time-limited proposals without
certificates. Follow-up with proved optical bounds and persistent HiGHS basis:
82.06 s under a predeclared computation budget, 32/36 coordinate objectives
attempted, 31 numerical time limits; all 32 finite proposals yielded exact
residual-corrected bounds. Four source-position objectives were unattempted.
Neither LP study narrowed any encoded physical prior interval. Independent
stdlib Fraction replay verified all 41 certificates and their LP prefixes,
source hashes and residual corrections in 4.53 s. This establishes no useful
narrowing within the caps, not intrinsic failure of every first-order method.
No speed advantage from basis reuse is established. Local .codex-deps gained
CVXPY/SCS/HiGHS dependencies; existing NumPy and SciPy versions were preserved.

Finally experiments/projective_exact_witness.py certified one exact transformed
rational point compatible with both saved ten-sample studies. 80-bit outward
dyadic Fraction intervals and integer isqrt prove 429 strict guards, 120 finite
nongrazing intersections and all 20 output errors <=
17804599111/1208925819614629174706176 <1.473e-14 <eta. It completed in 1.140 s
under a 60 s hard cap. The independent read-only audit passed. Exact inner boxes
prove original-prior membership. The native coordinates are the inverse-atan
image of the recorded rational point, not necessarily the displayed generation
theta. Existence follows from composing well-defined exact operations and
graph identities, not from equation intervals containing zero. This enclosure
uses no floating-point/libm accuracy assumption; Python integer/Fraction/isqrt
correctness and the paper's model-equivalence arguments remain dependencies.
It is a known feasible forward witness, not blind recovery or uniqueness.

All records are in experiments/results/algebraic_2026_09_16/. Existing result
records were preserved; Dropbox output-write repairs are explicit metadata,
not hidden repeated solves. The research canvas includes the theorem, exact
witness and bounded negative results. Main manuscript/PDF and archived campaign
evidence were not changed in this pass. Next priority: derive stronger physical
consistency identities or eliminate intermediate variables, and demand a
nontrivial exact full-prior bound before scaling any global solver.

### September 16 — exact elimination and a data-dependent collective bound

User authorized the next mathematical step ("lets do it"). All 18 physical
unknowns were retained. No archived solver population or optical battery was
restarted. Main result: paper/ELIMINATION_PROGRESS.md, with derivations in
PRISM_ELIMINATION.md, RAY_TRANSFER_ELIMINATION.md and SCAN_EXCURSION_BOUND.md.

NEW DATA-DEPENDENT EXCLUSION: for the same saved fixed_regular ten-sample data
at eta=1/1000000, every compatible system satisfies
max_i |tan(ax_i)| >1933/250000=.007732. A rigorous native-angle lower bound is
7611035824702023/17187500000000000 degrees, approximately .4428239025281177.
Thus at least one wedge magnitude exceeds .442 degrees. All other fifteen
parameters retain their full original priors. This is a collective exclusion
of the all-small-wedges cube, not a per-prism bound, individual recovery,
global uniqueness theorem or classification of archived failures.

Proof: compare each candidate with its same-parameter all-flat system, whose
scan is constant. On wedge tangent radius r<=1/60, coarse Snell induction
establishes |X_air|<3/5, Z_air>4/5 and positive optical margins independently
of a failed interval computation. Tangential Snell gives cumulative horizontal
deflection <=i*(101/100)*r; exact scalar slope Lipschitz bounds give a rational
position-error recurrence D4(r). The coordinate excursion is <=2*D4(r).
The saved x range minus 2 eta is about 20.92915472536, whereas twice the envelope
at r=.007732 is about 20.92757473647. Exact strict gap:
1019625855099547255962039366912580429 /
645337358555532202920362849075200000000 >0.

risley_lattice/scan_excursion.py and experiments/scan_excursion_check.py use
stdlib Fraction only; the fixed denominator 1e6 scalar radius search took
.016s, with zero optical forward evaluations and zero inverse optimizer calls.
The next grid radius fails this sufficient inequality, which is inconclusive
rather than a feasibility claim. Independent proof/code/data audit passed.
The saved array is identical to the preceding projective/optical global tests,
so their exact compatible forward witness applies. Deterministic eta and the
reduced per-axis model are explicit hypotheses. Evidence: scan_excursion_bound
and scan_excursion_audit JSON records in the existing algebraic results folder.

NEW PRIOR-WIDE IDENTITIES: let x be incoming horizontal air component and (u,t)
outgoing, B=sqrt(n^2-x^2), Q=sqrt(1+secondary^2), V=primary. The complete
direction equations are outgoing unit norm, Q(u-x)=V(B-t), and transmitted
guard E=Qt-Vu>=0, with B,Q,t positive. The closed zero-root boundary is an
outer enlargement; a rational forward wrong-root counterexample proves the
guard cannot be discarded. With C=B-t and D=QB-Vx, derive
D^2-E^2=(1+a_i^2)*(n_i^2-1), shared across both axes and all samples;
Q(D-E)=(1+a_i^2)*C; and uniform 24/85<=C<=151/100. No nonzero wedge or distinct
speed assumption enters. Six free-polynomial identities, six rational controls
and two negative branch controls passed in .907s under a 10s hard cap.

EXACT POSITION ELIMINATION: Pnext=A*P+3*Bg+G*T with A=B*E/(t*D),
Bg=E*x/(t*D), T=u/t. Composing three stages gives
Y=K*(source+6*beam_tangent)+3*H+gap*J+d_W*T3. All four affine parameters
remain unknown; this eliminates auxiliary states rather than calibrating or
discarding physical coordinates. New transfer proof gives
0<=A_i<=min(2,1+1/(3*delta_in)); caps are 11/8, 2, 2. Consequently 0<=K<=11/2,
a uniform source-position amplification bound at fixed remaining parameters.
This does not establish inverse conditioning or a positive exit TIR margin.

Implemented risley_lattice/reduced_transfer_graph.py: 903 variables at 10 samples
versus 1730 for the previous projective graph, 18 unknown physical coordinates,
no internal positions/heights or separate X_g,Z_g direction pairs, maximum
degree 2. The scaled glass component B remains as a refraction auxiliary. Includes
shared prism contrast/gain and adjacent-rotor dot/cross identities. Numerical
parity on six 10-sample fixtures (including zero wedges and signed collisions)
had maximum output difference 4.2633e-14. Final v3 check took .172s under a 30s cap.
Earlier .203s and .157s diagnostics are retained: v2 fixed exact-rational
observation conversion; v3 added the stronger gain caps and identities. These
are numerical consistency checks, not root or recovery certificates.

One predeclared joint-objective LP study used saved observations only and
minimized sum_i tan(ax_i)^2, WITHOUT supplying the analytic excursion cut.
The reduced graph plus objective had 904 original and 6910 lifted variables.
Three proposals, each capped at 4 solver seconds, with two rounds adding 96 exact
square cuts completed in 5.437s; all three numerical statuses were optimal.
All 18 parameters stayed free. Exact residual-corrected bounds gave no useful
positive objective lower bound; the retained bound was the prior zero.
This does not prove an exact mathematical relaxation optimum of zero or an
all-method impossibility. Source hashes, exact LP coefficients, dual proposals
and cut witnesses are saved in reduced_transfer_bounds.json/.lp.json.gz.
The successful analytic sample-coupling inequality was stronger than this
tested relaxation for this objective; a recovery-speed advantage is unproved.

Added formal/Risley/PrismElimination.lean with three local lemmas, compiled
once externally in 10.094s under a 45s cap, exit 0/no diagnostics/no sorry. Exact
normal-contrast, gain-difference and positive-gain implications are checked;
physical mapping, uniform transfer cap and excursion theorem remain paper
proofs. Repository/external sources, imports and README are synchronized.

Updated current research canvas and progress-note links. Main manuscript/PDF,
canonical forward model, old proof records and original archive are unchanged
by this pass. Next priority is regional exclusion using differences between
samples with shared nuisance parameters, combined with the reduced graph.
Require new certified exclusions before expanding solver budgets. A practical
complete full-18 inverse remains open; no archived case was reclassified here.

The new excursion_cuts.py helper compiles the audited exclusion into six
alternative strict signed-wedge branches (a UNION, never their conjunction),
plus the weaker necessary quadratic cut sum_i a_i^2 >=
3736489/62500000000=.000059783824. Graph type/prior checks protect the stated
scope; a failed excursion criterion returns no cut. Six exact signed-branch
controls, coefficient checks and a constant-data no-exclusion control passed
with zero forward evaluations and zero solver calls. The controls ran below
the clock's reported resolution; no speed claim is made from that value.
Source hashes and exact constraints: excursion_cuts_check.json.

Final independent audits passed: scan_excursion_audit.json reconstructs the
exact saved-data recurrence and source provenance in .375s;
reduced_transfer_audit.json replays all three LP certificates with their exact
row prefixes and all 96 appended square cuts in .438s. Neither invokes an
optical model or numerical solver. Read-only review of excursion_cuts.py also
passed: the quadratic non-strict bound is a valid weakening, and the six strict
halfspaces are correctly alternatives. All current report source hashes,
Python syntax, local links and external/repository Lean copies were checked.

## 2026-09-16: User correction — full18 recovery, physical weak-prism dictionary

The user explicitly rejected collective wedge bounds and graph reductions as
a substitute for recovering all eighteen physical parameters or resolving the
archived failures. Refocused this pass on actual case recovery. No population
replay was restarted. All numerical work used one development case, a frozen
three-case pilot, and a separate bounded repair of its one failure.

READ-ONLY COUNT CORRECTION: actual saved JSONL rows give500 distinct earlier
recoveries:391 prior cohort cases,108 successes among109 stopped-replay rows,
and the separately repaired replay failure271161. Stale summary checkpoints
showed499. Thus before this pass15259 of15759 physically admissible original
failures had no saved recovery;2643 additional original failures have proved
physical exclusions. Original failure total18402. Old diagnostic labels are
heuristics, not causal theorems. Counts and hashes:
experiments/results/full18_target_2026_09_16/archive_target_audit.json.

NEW METHOD: risley_lattice/physical_weak_dictionary.py. At a saved background,
zero the weakest estimated wedge and differentiate the entire downstream
optical chain with respect to its two Cartesian rotating-normal components.
The first-order signal D_N*c includes physical sideband modulation. Project
off14 nuisance tangent columns; solve2 phasor coefficients in the native signed
phase sectors; search at most1121 signed frequencies and refine at most5 minima.
The saved glass/background are initialization proposals, not known quantities.
All18 coordinates are released in polish_extended:14 nonlinear includingall3
glass,4 unknown affine coordinates, then canonical all18 refinement. No true
parameters are passed to the worker. Numerical proposal code is not a certified
frequency selector. A proposed small-MSE integration gate was withdrawn: it
would reject two of the successful new cases. No change was made to default
solve18 or the stopped campaign.

DEVELOPMENT CASE320811: first proposal plus58 prefix nfev recovered all18;
max native error7.370845156451367e-8, canonical MSE2.3994710343113236e-25.
Physical interval checks retainall1600 samples/80seconds. Worker computation
1.046s, supervised worker1.906s; neither includes input preparation. These are
one-case timings, not a benchmark. Original failed weak speed3.4494 was repaired
to2.0536368, with an extremely small physical wedge. Independent exact saved-
error/hash audit passed. Frozen runner experiments/full18_targeted_recovery.py.

FROZEN FOLLOW-UP: SHA256 selection physical-weak-pilot-v1:<seed>:<case> over5294
eligible records selected162450,316177,428374. Eligible means preexisting
certified_admissible status, finite savedx18, min|savedax|<.01degrees, no earlier
recovery/probe record. Preexisting physical status uses simulation truth;
true parameter values and saved errors were not selection criteria. Algorithm
and manifest frozen before model calls. Each worker capped90s externally,
75s between stages,5 completions of at most600 prefix nfev each. Runtime module
hash81abff74a0a66d7df929642e42c5e3115a5b630cfbcb154dd24df5c621ce67bc.

Frozen result2/3:316177 maxerr5.094591415399918e-12,MSE4.4727790125916244e-26;
428374 maxerr1.5351453441780905e-10,MSE3.7152099939531236e-25. Both first
dictionary candidates.162450 failed after5 candidates: maxerr17.1241740566,
MSE1.9788181565e-8; result preserved. Supervised worker times9.969,1.938,1.688s
for162450,316177,428374 respectively; preparation saved separately. No timeout.
Independent read-only auditor reconstructed all eligible/excludedIDs and the
selection order, checked bytes/hashes, exact18 errors and full physical-check
metadata. Audit passes for the valid recorded failure as well as the successes.

ADAPTIVE ORDER REPAIR162450: the dictionary had already found missingN=.15;
its initial profile improved99.977%. Truth-side diagnosis showed the weak prism
in the wrong physical slot. Transfers do not commute, so a reordered block is
a distinct model proposal. New separate runner froze the observation-selected
failed estimate and triedall5 nonidentity permutations in lexical order,
permutingN/ax/ay/ng consistently and releasingall18 on completion. All5 outcomes
saved; full canonical MSE and physical checks alone selected(1,2,0). Maxerr
3.968779083152185e-9,MSE5.459981509901538e-24;13.047s including supervisor/input
setup under60s hard worker cap. Original frozen failure unchanged. Independent
audit confirms exact observation-byte reuse, parent estimate,all5orders,
source/input/truth hashes, exact18 errors and full1600 physical metadata.
Diagnosis used truth; candidate enumeration and selection did not. This is an
adaptive repair, NOT a3/3 frozen pilot. No optical calls in either auditor.

PROVENANCE: all4 observations regenerated with current case_at/vec2pat from
archived IDs; original cloud observation arrays and exact executable revision
are unavailable. Workers receiveonly x0/observations NPZ; truth stored separately.
Reported recoveries concern these regenerated current-model case records, not a
bitwise replay of the original cloud experiments. Positive interval physical
checks were performed by workers; independent saved-evidence audits do not
recompute optical interval arithmetic or prove parameter accuracy with noise.

CURRENT ACCOUNTING:504 distinct saved numerical recoveries of admissible
original failures,15255 admissible cases without saved recovery,2643 physical
exclusions. Most remaining cases are unprocessed after the campaign stop, not
demonstrated failures of the new method. Local injectivity ofall15759 is a
separate result; finite-noise ambiguity does not resolve noiseless failures.

MATHEMATICAL RESULT: paper/PHYSICAL_DICTIONARY_CERTIFICATION.md gives a
conditional deterministic exclusion theorem: if r=A_N*c+e with||e||<=epsilon,
any frequency cell with validated minimum profile distance>epsilon is excluded.
Wrong projected signal subspaces separated by>2epsilon cannot win. Continuous
cells use d_lower(N0)-rho*L*h, with explicit optical-template derivativeL.
The note proves convex tangent lower bounds for the2D coefficient fit and an
error budget including measurement, background/glass, Taylor remainder and
arithmetic errors. Current fitted scores are upper bounds; background coverage
and rigorous numerical hypotheses have NOT been established on the4 recoveries.
No universal recovery/uniqueness theorem is claimed. First-order glass/gain
confounding requires full nonlinear completion.

paper/FULL18_RECOVERY_TARGET.md preserves the complete-inverse research route:
exact affine elimination, minimal polynomial subsystem, full start-fiber/path
accounting, exact real/physical certification, and separate singular/noisy-set
handling. Algebraic degree and a practical runtime remain unknown. Updated
paper/FULL18_RECOVERY_PROGRESS.md, physical dictionary derivation, paper plan
and existing status canvas around actual18-parameter recovery. Main manuscript,
PDF, canonical physics and previously frozen numerical sources unchanged.

Final read-only verification passed:7 Python sources parse,47 source-hash
bindings remain unchanged,15 result-file hash links match,all3 independent
audit reports pass, and23 relative links in the4 new research notes resolve.
No additional model calls were used for these checks. The existing canvas was
updated using its existing components; a rendered UI/typecheck was unavailable.

## 2026-09-16: Stop case hunting; universal full-18 theory is the requested target

The user explicitly rejected the four-case repair strategy as the research
direction and requested a theory covering every degeneracy and the complete
eighteen-parameter problem. Individual-case recovery runs are now stopped as
well as the population replay. Do not interpret the earlier bounded-test
allowance as authorization for another recovery cohort.

This pass performs mathematical reasoning and primary-source verification
only. The target is one compiled inverse relation over observation space:
classify inconsistent data, return an accurate compatible physical estimate
where one exists, and certify failure of the accuracy requirement otherwise.
All eighteen physical unknowns remain represented, including unobservable
coordinates on genuinely ambiguous fibers. Singularities and speed collisions
must remain in the domain; generic-root assumptions are insufficient.

The distinction is unavoidable: exact degeneracy can remove information, so
no method can force unique recovery there. This is not an explanation of the
locally injective archived tail. Finite decidability of the complete inverse
does not establish affordable runtime or resolve any unprocessed archive row.

NEW UNIVERSAL THEORY: paper/UNIVERSAL_FULL18_THEORY.md now states and proves
the complete decision relation with free observations and allowance. Exact
real quantifier elimination partitions the data into inconsistent, accurately
recoverable, and nonempty-but-unresolvable classes under the stated output
convention. CAD selection supplies a compatible physical estimate on success
or a symbolic adversary against proposed estimates on failure. It retains
singular, positive-dimensional and zero-wedge strata, strict physical guards,
native-unit tolerances and all eighteen physical coordinates. Strict/open-set
and physically constrained estimates require the full quantified criterion;
coordinate midpoints and two-point ambiguity witnesses are not complete in
those settings. The universal partition/selectors have not been computed.

STRONGER STRUCTURAL COROLLARY: for fixed three-prism optics, fixed exact uniform
sample step, fixed original prior and fixed rational native tolerances, eliminate
the fixed-size instantaneous optical trace once into a Boolean sign predicate
Psi. Its degree and polynomial count are fixed constants, currently unknown.
Substitute U_k+iW_k=a(1+ip)^2(1+ih)^(2k)/[(1+p^2)(1+h^2)^k]. Denominators are
positive and degrees grow linearly in k. An n-sample compatible-set formula
therefore uses only 18 physical variables, O(n) polynomials of degree O(n),
and polynomial encoding size. No sample-specific ray variables remain.
For rational observations/eta, exact feasibility uses 18 variables and the
accurate-compatible-center decision uses 36 (estimate plus possible truth).
Fixed-dimensional CAD yields a deterministic polynomial bit-complexity bound
in n+B, with potentially astronomical fixed exponent and preprocessing cost.
This avoids treating the 903-variable lift as an unavoidable decision dimension.
The one-sample predicate is NOT computed and no practical speed is established.

Two independent mathematical reviews checked this reduction. Limits: the
bound concerns rational data, or one fixed coefficient field; fixed optics,
grid and tolerances; samplewise physical conditions; componentwise bounded
noise. It does not establish polynomial-size compilation over all free observed
coordinates, or polynomial bit complexity for arbitrary binary timestamp grids
whose common-step exponents may be enormous. Exact uniform-grid versus stored
timestamp and floating-output discrepancies remain explicit input obligations.

The same note proves an exact flat-prism indistinguishability example and a
continuity obstruction to uniform positive-noise recovery even for arbitrarily
small nonzero wedges. Neither argument classifies the locally injective archive.
A separate compact-semialgebraic injective-map corollary gives a global Holder
inverse bound without requiring a nonsingular Jacobian (Lojasiewicz theory).
Useful constants and injectivity are not supplied automatically. Primary
sources: Basu's real-algebraic-geometry survey and Basu--Mohammad-Nezhad 2024.

Next target is explicit symbolic construction and size assessment of the ONE
instantaneous compatibility predicate, preserving all branches. This is a
universal model construction, not another case-specific recovery protocol.
No numerical experiments, archive case evaluations or optimizer calls in this
pass. Existing recovery counts remain unchanged.

## 2026-09-16: Explicit polynomial full-18 compatibility construction

The authorized next step was symbolic model construction, with both population
replays and individual archived-case experiments stopped. This pass constructs
the actual polynomial sign predicate promised by the universal theory. It does
not solve an observation record or change any archived recovery count.

OPTICAL ELIMINATION: paper/EXPLICIT_OPTICAL_RELATION.md derives a homogeneous
three-prism recurrence with nine positive radicals per axis. Internal ray
positions are eliminated by exact affine transfer composition. The transfer
requires the factor r=1+V^2+W^2 in r*E*(B*P+3*X); independent polynomial checks
reject the mutant that omits it. Strict radicand/forward guards and nonzero
intersection denominators preserve the selected mathematical fmodel branch.
The comparison (numerator-threshold*denominator)*denominator preserves its sign
for either nonzero denominator sign. Zero wedges, zero speeds and coincident
speeds require no division or special generic-case assumption.

risley_lattice/exact_optical_predicate.py implements exact radical-sign
elimination with factored rational polynomial circuits. For A+B*sqrt(R), R>0,
the signs of A, B and A^2-B^2*R determine the result, including cancellation.
No conjugate-norm division is used; dependent and perfect-square radicals are
permitted. Every declared root-domain guard remains explicit. Independent
controls passed 1,176 exact sign comparisons and 6,245 guarded comparisons,
including invalid radicands, and twelve free-polynomial optical identities.
These checks and source review are not a proof-assistant proof of the compiler.

PRESERVED LIMIT: the first direct two-axis squared-band lowering reached its
500,000 arithmetic-node cap at x_observation_band after 18.25 seconds. Its
incomplete construction.json and radical source are preserved in
experiments/results/universal_symbolic_2026_09_16/. The successful construction
shares one axis/threshold template, rather than hiding that capped attempt.

COMPLETED TEMPLATE: exact_optical_axis.py and compile_optical_axis.py produced
optical_axis.polynomial.json.gz in 13.328 seconds: 119,105 reachable arithmetic
nodes, 16,850 sign nodes, 11,197 polynomial atoms, and structural degree upper
bound 17,408. Compressed size 1,186,530 bytes; SHA256
834447c6d223aeff706dddb74db42c2a49be3b2a6f77436fff3c87e6bd54597c.
Independent serialized-DAG inspection verified exact rational coefficients,
root-free arithmetic, dependency order, counts, degree bound, source hashes,
nineteen threshold-independent physical guards, and the exposed comparator.
The template's comparator entry accepts all signs intentionally; consumers
MUST constrain its sign for the desired lower/upper observation threshold.

EXACT PRIOR: exact_prior.py represents all eighteen native-transformed prior
coordinates, with rational or real-algebraic endpoints. Exact Sturm isolation
specifies each tangent constant, including root choice. The default glass
bounds preserve the original literal binary64 endpoints; exact-decimal glass
bounds are a separately named domain. The current speed chart supports exactly
Delta=1/20. Closed coordinate endpoints and open isolating intervals have
different meanings and remain explicitly distinguished.

FULL18 BINDING: exact_rotor_binding.py implements
U_i+iW_i=a_i*(1+i*p_i)^2*(1+i*h_i)^(2*k)/D_i,
D_i=(1+p_i^2)*(1+h_i^2)^k>0. Each template polynomial is transformed using its
numerator and three denominator exponents; positive denominator clearing keeps
all sign/equality tests exact. Both axes, all four observation-band inequalities,
eta>=0 and the exact original coordinate prior are explicitly conjoined. All
eighteen physical unknowns remain shared, including glass, geometry and beam.
No radical or internal ray variable remains in the polynomial arithmetic.

compile_full18_predicate.py materialized the symbolic k=1 sample in 12.125
seconds under an external 55-second watchdog: 426,042 arithmetic nodes, 64,156
sign nodes, 42,541 polynomial atoms, and 43 sign-conjunction entries plus the
eighteen-coordinate prior. Its degree upper bound is 60,416; compressed size
4,191,046 bytes. The saved full18_sample_1.polynomial.json.gz SHA256 is
d477e6009c11e30d536c418708fb006356d06d3a472e40141f901c3ff3697210.
full18_binding.json binds both source hashes and the input template/prior hashes.
The API accepts multiple distinct nonnegative indices; only the single symbolic
k=1 record was materialized here, with no observation data. One sample is not
claimed to identify eighteen parameters. Degree grows with the maximum sample
index; the O(n) degree theorem requires consecutive or suitably bounded indices.

INTERPRETATION: this is a concrete quantifier-free compatibility representation
for the strict mathematical model, including degenerate inputs, with an exact
full18 substitution implementation. It is not a dense polynomial expansion, a
CAD decomposition, a universal observation-space partition, an inverse selector,
a practical runtime guarantee, or a proof that all archived failures are now
resolved. The degree figures are conservative circuit bounds, not exact degrees
or solution counts. Floating acquisition/model discrepancies and between-sample
physics remain the input obligations described in UNIVERSAL_FULL18_THEORY.md.
The next mathematical implementation is the complete inverse decision/selection
step, with structural simplification and realistic cost assessment. No optical
forward evaluations, inverse optimizer calls or archive-record reads occurred
in this pass; exact algebra controls and symbolic construction were the checks.

Independent full18 artifact audit passed in 2.025 seconds and is reproducible
with experiments/exact_rotor_binding_audit.py. It verifies all source/input/
output hashes, exact prior embedding, all eighteen live physical symbols, the
four signed observation constraints, coefficient exactness and DAG structure,
and independently expands the three saved small denominator expressions.
It does not replay every large substitution or evaluate an optical parameter
point. Final read-only checks parsed eleven Python sources, verified twenty-four
source/input hash bindings and twenty-six relative document links.

The additional source-bound exact_rotor_binding_check.json passed independent
free-polynomial rotor identities at k=0,1,2,7, seventy-two synthetic exact
rational value/sign comparisons and seventeen invalid-input rejections. This
checks denominator scaling, powers, constant terms, cancellations and the
eighteen-coordinate prior interface without loading the optical template.

## 2026-09-16: Exact simplification with all18 retained; degree bottleneck remains

The user requested pushing the exact simplification. This pass used symbolic
construction, exact algebra controls, source/artifact audits and local Lean
proofs only. Population replay and individual archived-case experiments remain
stopped. No optical forward calls, observations, archive reads or inverse runs.

NEW OPTICAL LEMMAS: paper/EXACT_SIMPLIFICATION_LEMMAS.md proves that the original
prior makes Q/B root domains and tilted intersections automatically regular.
The selected exit root itself implies strictly positive outgoing vertical
direction; a separate forward guard is redundant. With |beam|<=1/2,
|V|<=1/3 and 13/10<=n<=181/100, the FIRST exit radicand divided by Q^2 is at
least 413/24000. Thus only the SECOND and THIRD exit-radicand guards are
nontrivial per axis. Those two guards remain strict. The output denominator
is positive, so sign((T-qL)*L) is replaced by sign(T-qL). These equivalences
require the exact original prior and the actual rotor map; they do not apply
to arbitrary unrelated instantaneous inputs. Source/recurrence comparison
confirms the unchanged numerator, denominator and all nine root radicands.

formal/Risley/ExactSimplification.lean machine-checks three local lemmas:
automatic outgoing forward direction, positive-denominator inequality
equivalence, and positive rotor denominators. The external build completed with
exit zero and no diagnostics, sorry or admit; both source copies are identical.
Evidence: results/simplification_2026_09_16/lean_exact_simplification_check.json
under experiments/. This is not formal verification of the complete compiler,
prior-to-hypothesis map or inverse method. Six additional free-polynomial
identities and exact rational constants support the optical proof.

GENERIC SIGN REDUCTION: new exact_sign_simplify.py preserves zero and negative
factors while decomposing root-free product signs, inferring positive sums,
and extracting common factors before radical sign elimination. Its exact
controls passed 1,098 sign comparisons and 5,635 guarded comparisons. No
statistical estimate is used. The frozen base compiler is unchanged.

MEASURED AXIS CONSTRUCTION: prior-only specialization gives 10,829 polynomial
atoms; adding exact structural sign reductions gives 9,901 versus the original
11,197. The structural result has 116,309 arithmetic nodes, 15,106 sign nodes
and degree upper bound 17,408 (unchanged), constructed in 13.578 seconds.
The named template keeps nineteen physical guard slots for compatibility;
seventeen are proved constants and only E2/E3 are nontrivial. These results
and all source hashes are saved under experiments/results/simplification_2026_09_16/.

ROTOR-NORM ABLATION: the exact identity U_i^2+W_i^2=a_i^2 allows replacing
verified 1+V_i^2+W_i^2 nodes by 1+a_i^2 before denominator clearing. New
exact_rotor_simplify.py implements this with domain and source-pattern checks;
synthetic identities and negative controls passed. It is correct, but its
materialized k=1 artifact grew to 473,588 arithmetic nodes and 4,448,047 bytes,
with 38,507 atoms and degree upper 60,416. This path is retained as an audited
alternative, not selected as the smaller representation.

SELECTED REPRESENTATION: use the prior-specialized structural template with
the unchanged original rotor binder, then remove only accepted literal-constant
guard entries. prior_structural_plain_full18_1.polynomial.json.gz retains all
eighteen unknowns, the exact original prior, the four strict later-exit tests,
eta>=0 and all four observation bounds. It has 416,712 arithmetic nodes,
58,712 sign nodes, 38,507 polynomial atoms, nine sign-conjunction entries plus
36 coordinate-bound comparisons, and 4,083,364 compressed bytes. Construction
took 13.094 seconds; this is not an inverse runtime. Its SHA256 is
1e2f27f1635c6caa91629c1eaac346938c3adbeb2355cadf341006a763b0ccb9.
selected_result.json records the selection and comparison. Relative to the
frozen full18 k=1 artifact, atoms fall 9.5%, arithmetic nodes 2.2%, compressed
bytes 2.6%, and redundant top-level entries fall from 43 to 9. The maximum
syntactic degree upper bound remains 60,416. No degree or inverse-speed gain
is established. Only one symbolic sample was materialized, with no data.

PRESERVED UNSUCCESSFUL VARIANT: exact_distributive.py expands squares of at most
four terms and flattens scalar-times-sum expressions. Eleven free-polynomial
identities, three cancellation controls and four input checks passed. Its one
optical symbolic construction hit 500,000 arithmetic nodes at the threshold
comparison after 30.172 seconds. No complete output was produced; the report
and logs are retained, without increasing the cap or rerunning it.

WHAT REMAINS: structural analysis attributes almost all degree growth to the
observation threshold expression (axis degree upper 17,408), while physical
guards were at most 512 even before simplification. Generic expansion and the
rotor-norm shortcut did not remove this bottleneck. The next substantial
reduction must exploit the threshold/algebraic structure before repeated norm
elimination, with the complete full18 inverse decision and accuracy question
still required. No case recovery, global uniqueness, practical all-case runtime
or additional archived-failure resolution follows from this pass. See
paper/EXACT_SIMPLIFICATION_PROGRESS.md for the retained representation and
the measured tradeoffs.

Final independent selected-artifact audit passed in 2.490 seconds, saved as
exact_plain_binding_audit.json with a reproducible Python checker. It verifies
source/input/output hashes, original prior and all18 variables, all nine exact
conjunctions, thirty-four accepted constant removals, correct observation/beam
axes, root-free coefficient grammar and complete dependency reachability after
pruning. Both selected and norm-shortcut artifacts pass their respective audits;
only the smaller plain binding is selected. Read-only final validation also
checked forty-two source/input hash bindings and four completed output hashes,
then the final selected-audit source hash and updated document links. No
additional construction or optical evaluation was used for these checks.

## 2026-09-16: Executable exact full18 decision queries; no optical decisions run

The user requested substantive progress toward resolving every failure. This
pass kept the standing prohibition on population replay and individual case
hunting. Work comprised exact symbolic construction, scalar algebra controls,
synthetic real-algebraic solver decisions and read-only source/artifact audits.
No optical forward evaluation, archived record, measured observation, inverse
optimizer or full optical satisfiability decision was used.

LAST-INTERFACE ELIMINATION: exact_threshold_axis.py constructs the observation
threshold without the third exit root E. Writing C=E*P+A*D*u*L and
E^2=r*H-A^2 gives the exact conjugate norm r*N, where
N=A^2*((q*D*L-Q*K)^2+(G*D*L-V*K)^2)-H*P^2. Positivity of r,D,L leaves an
exact ternary sign rule in sign(A*u), sign(P), sign(N), including all zero
cases. The strict third-exit radicand condition remains. This is eight
constructed roots per axis, with no physical unknown removed. Six exact
free-polynomial identities and 75 scalar sign controls (eleven exact zeros)
passed. One capped compile completed in 13.922 seconds, producing 119,223
reachable arithmetic nodes, 14,945 sign nodes, 9,861 polynomial atoms and
degree upper bound 16,896, versus 17,408 for the previous axis template.
Arithmetic nodes and compressed size increase slightly: this is a modest
representation improvement, not an inverse speed result. The 1,177,406-byte
artifact SHA256 is
92601bfadbdfdb3c650ca671fa8dd6f8c05671372dfccf6a7c5fe3a8237c90fd.
structured_threshold_audit.json independently verifies the source/formulas,
coefficients, dependencies, remaining guards, counts and hashes without
recompilation. Proof: paper/STRUCTURED_THRESHOLD_ELIMINATION.md.

SPARSE OPTICAL EQUATIONS: exact_smt_graph.py exports the same strict physical
branch as polynomial real constraints with explicit ray auxiliaries. Its
symbolic k=1 export has 18 physical unknowns, 30 trace auxiliaries and seven
shared constants/data symbols, 457 arithmetic definitions, 116 assertions and
30,303 bytes. Polynomial degrees after definition inlining are at most 14 for
the optical constraints and 20 including the prior constants. This does not
give an eighteen-variable degree-14 representation: the trace auxiliaries
are deliberately retained. They are determined by the positive-root branch.
The exporter supports more exact grid indices; only symbolic k=1 was exported
and checked here. One sample is not claimed to identify eighteen parameters.
Evidence: experiments/results/exact_smt_2026_09_16/graph_check.json.

NATIVE ACCURACY: exact_native_accuracy.py converts all eighteen native-unit
comparisons exactly, without floating trigonometric thresholds. For an angle
threshold p*pi/q it defines tan(p*pi/q) by the imaginary part of (1+i*T)^q
and a strict rational isolating interval. A repeated-squaring complex circuit
uses O(log q) auxiliary variables with quadratic constraints. Machin bounds
for pi, rational Taylor enclosures and finite-root spacing greater than 3/q
select the intended root. Four small independent Sturm counts, known tangent
values, all18 coordinate comparisons and strict/closed boundary controls
passed. The illustrative angle pi/180000000 uses 76 auxiliaries; its algebraic
degree has not thereby become small. Isolation has an explicit 256-term
budget and can fail for extreme exact inputs. The surrounding caller requires
the trusted original prior for both parameter vectors. Caller-supplied rational
tolerances are a convention; 1/1000 is not silently equated with the binary64
literal .001 used by an archived computation.

EXACT DECISION BACKEND: installed official z3-solver 5.1.0.0 into the isolated
ignored .codex-deps/z3_exact directory. The wheel origin and SHA256 are saved in
experiments/results/exact_backend_2026_09_16/z3_install.json. New
exact_real_backend.py restricts inputs to polynomial real arithmetic and uses
exact NLSat or quantified NRA, with exact zero handling and bounded hidden
worker processes. The original 12 synthetic decisions and nine invalid-input
controls passed in 3.328 seconds. A subsequent resource-error classification
fix has its own final-source-bound seven controls and four regressions; the
original evidence remains intact. Resource exhaustion returns UNKNOWN, never
an impossibility conclusion. SAT values are exact rationals or real algebraic
root representations. UNSAT is currently trusted Z3 output: the proof-enabled
probe did not supply an independently checkable proof. This is not a Lean-
verified decision backend, and synthetic timings give no optical runtime.

COMPLETE QUESTIONS NOW IMPLEMENTED: exact_recovery_queries.py builds a separate
compatibility query and an exists-compatible-estimate / forall-compatible-truth
native accuracy query. All18 estimate coordinates remain free existential
unknowns. Every competing physical coordinate and every competing trace
auxiliary is universally bound. Definitions are local nested lets; shared
algebraic caps are anchored by the positive compatible-estimate conjunct.
Independent source reviews confirmed this scope, the exact native comparisons
and strict boundary behavior. The classifier requires feasibility SAT before
reporting that accuracy is impossible for a compatible estimate, so an empty
solution set cannot produce a vacuous accuracy claim. Any resource failure
remains unresolved. Exact transformed models carry explicit inverse-atan
expressions for the native angles and speeds. No rounded-output guarantee,
arbitrary-center minimax claim or independently checked obstruction certificate
is inferred.

The saved symbolic full optical queries were parsed, polynomial-type checked
and scope checked in 0.390 seconds, with ZERO solver.check calls. The feasibility
query has 55 declared constants and 116 assertions. The accuracy query has
276 declared constants, 228 assertions and one universal quantifier binding
48 variables (18 competing physical plus 30 trace auxiliaries). It retains
all18 free estimate coordinates, with no leaked free competing variable. Its
illustrative native tolerances are exact 1e-6; this does not change the archived
success criterion. No observation values were supplied. Full evidence and
source/output hashes: experiments/results/decision_2026_09_16/
recovery_queries_check.json and native_query_proof_review.json.

STATUS: there is now executable code connecting the full physical equations,
native accuracy predicate, exact decision backend and exact model extraction.
No actual optical inverse query has been executed, no additional archived
failure is resolved and no practical all-case runtime is established. The
universal observation-space partition and independently checkable decision
certificates remain uncomputed. The next substantive barrier is tractable,
verifiable optical decision, not another declaration that decidability alone
solves the archive. See paper/EXACT_DECISION_ENGINE.md for the full contract and
the distinction between implementation, checked syntax and observed recovery.

The final tangent-to-backend integration controls passed eight synthetic
decisions in 1.297 seconds (four SAT, four UNSAT, no UNKNOWN). They verify the
generated constant circuits for tan(pi/4)=1 and tan(pi/6)=1/sqrt(3), exact model
extraction, exclusion of wrong defining facts, and strict versus closed
comparison at exact equality. Each worker had a three-second hard cap. The
complete queries, answers and final source hashes are saved in
decision_2026_09_16/native_tangent_backend_check.json under experiments/results/.
No optical graph, observation value or archive was used by these controls.

Final read-only verification passed forty source/input hash bindings, six
completed-output hashes, Python syntax for eighteen sources, and fifty-eight
relative document links. The previously selected full18 artifact is unchanged.
Evidence: decision_2026_09_16/final_provenance_check.json under experiments/results/.
This verification ran no compiler, algebra control or decision solver again.

## 2026-09-16: Research handoff requested

Created HANDOFF.md at the user's request. It records the full18 objective,
standing stop on population/targeted recovery reruns, current archive evidence,
the exact decision implementation's untested optical status, input/provenance
obligations, and the proposed priority of a useful model-specific global bound.
The user challenged the prior pass's lack of recovery progress; the agent
acknowledged that infrastructure and modest algebraic reductions did not deliver
new recoveries or population-wide failure bounds. The handoff preserves this
distinction for the successor. All nineteen local links were checked. No new
research computation, experiment authorization or external task was created.

## 2026-09-16/17: Outside mathematical attack; reverse optics and exact affine fibers

The user requested a powerful outside perspective and a theory/algorithm for
the entire full18 inverse. Read HANDOFF and the latest log, then split three
independent investigations across global geometry, optical structure and
observability. Primary literature was checked for structural identifiability,
algebraic solving, Prony collisions, set-membership inversion, optimal recovery,
Hamiltonian optics, conic relaxation and layer stripping. No stopped population
or individual recovery run was restarted. Work used mathematical derivation,
exact scalar/polynomial controls, synthetic exact decisions and read-only saved
evidence. No new optical scan or inverse optical decision was evaluated.

REVERSE OPTICAL RESULT: OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md derives a reverse
angular relation with d=sqrt(n^2-h^2), d^2>=69/100 on the original prior. Critical
transmission becomes the strict guard chi>0; chi is not a reverse radical or
denominator. A global secant bound, bounded rank-one Hessian and exact convex
hull of this one root graph are proved. The latter uses a second-order cone
plus a four-corner lower hull. The synthesis proves the uniform vertical
relaxation gap <=(42761/40960)*(width_n^2+width_h^2). This is a bound on a root
relaxation, not the whole optical feasible set or full18 inverse error. A
quadratic bidirectional prism block retains backward direction constraints and
forward position propagation with denominator td>=(4/5)*delta_i. The exact
symplectic identity A*f'=1 links position gain and ray angular derivative.
Outgoing angles remain unobserved latent variables; no global confinement or
recovery follows yet. Nine polynomial and four rational controls passed.

AFFINE GEOMETRY RESULT: OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md uses strictly
positive source-position coefficients to eliminate both unknown source offsets
exactly, giving a polygon in the shared (d_W,gap) plane plus full reconstruction
intervals for both offsets. It derives the exact deterministic infinity-norm
affine-fiber residual and its planar convex minimax formulation. All18 unknowns
remain represented; fixed-q polygon exclusions must be verified across a whole
nonlinear region to give global exclusions. One polynomial identity, nine
rational bounds and 100 synthetic scalar minimax controls passed and are saved.

FORWARD-BOUND OBSTRUCTION: the same note constructs an explicit compensated
weak-first-prism family approaching downstream critical transmission, inside
the strict original prior. Its gain/glass mixed derivative diverges. A review
caught and fixed the state definition: use the second prism's fixed flat entry,
not the first tilted exit without its changing height. The result rules out
one uniform forward mixed-derivative/Hessian bound over this prior. Continuity
extends the divergence to arbitrarily small nonzero first wedges; merely
removing the exactly flat stratum does not fix it. Compact regular-family
bounds remain valid.

ACCURACY DECISION RESULT: OUTSIDE_CENTER_GEOMETRY_2026_09_17.md replaces the
simultaneous exists-center/forall-compatible-system question by coordinate
extrema/attainment followed by one compatible-center feasibility query. For
strict native tolerance, center interval endpoints are excluded exactly when
the corresponding opposite extrema are attained. There are 18 projections or
36 global extremal problems, NOT 36 guaranteed SAT calls. Those projections
remain the global bottleneck. A noncompact counterexample proves finite witness
cuts need not terminate at a strict-boundary obstruction. 24 synthetic exact
decisions passed. Two earlier input-typing failures and their source versions
are retained; no optical equation or observation was used in these controls.

WEAK-PHASE RESULT: OUTSIDE_OBSERVABILITY_2026_09_17.md proves an explicit
all-time obstruction with all parameters unknown: if all wedges <= 2 degrees,
both beam angles <= 5 degrees, and one wedge <= .008 degrees, an inward phase change
of .003 degrees alters either ideal output by less than 20449/2067187500 < 1e-5 at
every time. At ideal y=F(theta), eta=1e-5, any estimator has worst native phase
error at least .0015 degrees. Uniform physical margins are proved throughout the
subfamily, with exact response constants 1352, 1208, 1043. The .005 degree version
has more discrepancy slack. Independent optical review and exact Fraction
controls passed. This is an infinite-family finite-noise bound, not a noiseless
failure explanation. A read-only tally of all 18402 saved classifications found
6 admissible specifications within the 2 degree/5 degree regular subfamily and
ZERO satisfying its weak-wedge condition. No archive classification was added.

Synthesis and recommended mathematical architecture:
paper/OUTSIDE_SYNTHESIS_2026_09_17.md. Evidence and reproducible controls:
experiments/results/outside_2026_09_17/. The original physical model, frozen
solver/decision sources and manuscript were not modified. Recovery counts
remain 504 saved and 15255 admissible without saved recovery. A practical all-case
inverse, global confinement of the nonlinear coordinates and a new noiseless
archive resolution are still unproved. HANDOFF now links these developments.

NONUNIFORM EXTENSION, SAME PASS: OUTSIDE_PHASE_ENVELOPES_2026_09_17.md and
experiments/outside_phase_envelopes.py extend the weak-phase proof to independent
wedge envelopes and a beam envelope. The direction bound uses the monotone
corner of the input/normal/index box, with index monotonicity invoked only
after maximizing the normal to its nonnegative corner. Exact dyadic root
brackets, rational sine bounds and finite-difference recurrences prove physical
margins and all-time response constants. No selected optical trajectory is
simulated. Unclosed envelopes return inconclusive, not physical exclusion.
The final 100 synthetic scalar controls bind source/proof hashes; the earlier
pre-proof report and its source snapshot remain preserved.

Only after freezing that source, a read-only full sweep of the 18,402 saved
classifications checked all 15,759 admissible specifications. It obtained
11,605 all-time envelope certificates and 4,154 inconclusive envelopes. The
phase change .003 degrees supplies a worst-case native phase floor .0015
degrees at ideal y=F(theta), eta=1e-5, for 444 specifications. Of those, 443
overlap the previous saved finite-noise obstruction flags. The source formula
was not changed or tuned after reading these results. The sweep took 17.015
seconds for scalar inequalities and input processing; this is NOT an inverse
solver timing. No scan generation, truth regeneration or optical inverse
decision occurred. Report: outside_2026_09_17/phase_envelope_archive_audit.json
under experiments/results/, with exact cap/constant/bound records and hashes.

These are population-linked analytic results on ideal mathematical outputs,
not 444 new recoveries or original-observation classifications. No new bound
between those ideal outputs and original or regenerated floating observations
was established. The actual-observation count 6,701 and saved recovery count
504 remain unchanged; nonzero-wedge noiseless failures are not explained by
these finite-noise obstructions.

Independent read-only phase-envelope review passed 33,081 checks with no
findings: all 444 retained rows/source lines, exact binary64 angle caps, full18
original prior, inward phase alternatives, rational bound arithmetic and
both rational/binary64 .001 tolerance comparisons. It independently recomputed
the Machin pi enclosure used in the bounds; it did not rerun optical scans or
the envelope recurrence. The 11,605 aggregate envelope results and stored M
coefficients are provenance/consistency checked, not independently recomputed.
Evidence: outside_2026_09_17/phase_envelope_readonly_review.json under results.

## 2026-09-17: Executed mathematical attack; contraction theorem, sharp limit, exact ambiguity

After discussing a staged attack, the user authorized execution and parallel
agents. Three mathematical agents and the coordinating agent worked on state
contraction, global exclusion, exact ambiguity and structural alternatives.
The standing stops were preserved: no optical evaluations, inverse decisions,
new archive reads or recovery campaigns. The synthesis is
paper/ATTACK_SYNTHESIS_2026_09_17.md.

STATE CONTRACTION: paper/ATTACK_STATE_CONTRACTION_2026_09_17.md supplies an
explicit interval operator whose computed ray-state and affine-coefficient
widths contract when the fourteen nonlinear physical coordinates shrink. It
needs no physical midpoint or truth initialization, and no independent ray
subdivision. All four affine physical coordinates retain their complete fibers.
Only their own shrinkage would force the full position intervals to shrink.
The uniform finite-horizon rate is O(rho^(1/4)); an exact double-critical
construction proves this exponent is optimal even for measured positions and
strictly physical epsilon versus 2epsilon pairs. Raw reverse-root hulls can
retain a false root at fixed parameters; an explicit counterexample shows why
the shrinking state bounds are necessary. Sixty-eight exact scalar controls
passed; an initial cap-saturation assertion failure is preserved with its source.

STRONGER PRIOR MARGINS: paper/ATTACK_PRIOR_MARGINS_2026_09_17.md improves the
first transmitted-root bound to chi1>1/5 and vertical air bounds to
(1/2,1/12,1/440). First-exit regularity was known earlier with weaker constants.
No later critical-root margin is assumed. Twenty-six exact scalar checks and
independent mathematical review passed. These constants improve enclosures,
not demonstrated inverse performance.

GLOBAL RESIDUAL: paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md combines signed
source-eliminated inequalities with a compact four-variable affine LP fallback.
The regional lower-bound error is controlled by C_F(T)*rho^(1/4), including
zero source gains at the closed critical boundary. There are 106 exact
synthetic/scalar checks. Review corrected the finite-covering scope: forbidden
regions must retain their entire affine rectangle, and classifying wholly
nonphysical cells has an extra cost not bounded by the residual gap alone.
Earlier notes/reports and both corrections are preserved with source hashes.
The illustrative T=10, gap=1 sufficient uniform partition is 2^2058, about
10^619.5 cells. This conservative upper-bound calculation fails to provide a
practical guarantee; it is not actual runtime or a lower bound on adaptive
work. Positive-gap conditional termination remains valid with its domain and
strict-boundary obligations. Practical global confinement is still missing.

EXACT NOISELESS AMBIGUITY: paper/ATTACK_EXACT_AMBIGUITY_2026_09_17.md derives a
stationary-first-prism/source gauge. Three first-prism shape/index coordinates
vary while exact beam angle/position compensation preserves the ray entering
prism two. An explicit fullprior family has all wedges between1 and2degrees,
downstream speeds1 and3Hz, and an exactly identical nonconstant all-time scan.
Endpoints with first wedge1 versus2degrees force a worst-case error at least
0.5degrees already at eta=0. A stationary prefix of k prisms has at least3k
local source-compensated directions under the stated interior/strict conditions.
This is a stationary-prefix stratum, not ambiguity among the locally injective
archived truth centers. Seventeen polynomial and23 rational controls passed.

STRUCTURAL ALTERNATIVES: paper/ATTACK_RAY_COORDINATES_2026_09_17.md derives
regular face/transfer formulas from incoming/outgoing rays using sigma=xu+Bt,
with n^2-sigma>=39/100. Six reference ray angles replace six physical angles
off zero-wedge strata; all18 parameters must still be reconstructed. One
regular reference cannot remove critical projections at other samples. Thirteen
symbolic/scalar checks and two independent reviews passed. A useful global
collection of such charts remains unproved.
paper/ATTACK_BRANCH_VISIBILITY_2026_09_17.md proves that with fixed upstream
state and an independent final rotor, the last position generates exactly the
last transmitted root's quadratic extension. A simple complex zero proves
nonsquareness even after adjoining both quadratures and both projected normal
cosines. Seventeen polynomial and10 rational checks passed; an initial scalar
test-construction TypeError and its source were preserved. Independent
function-field review passed. This does not recover the unknown upstream field,
resolve collisions, or imply uniqueness from finite samples.

NEXT OBLIGATION: observation-dependent signed separators across substantial
parameter regions, or a finite-data structural separation theorem, must supply
the global confinement that the conservative modulus cannot make practical.
The new proofs are not full Lean formalizations. No recovery or original-data
classification counts changed:504 saved recoveries,15255 admissible without a
saved recovery. No practical all-case full18 inverse is claimed.

## 2026-09-17: Continued attack; observations exclude critical optical layers

The user requested continued attack and deferred T10 until T1-T9 are complete.
Three mathematical agents and the coordinating agent worked in parallel.
No optical evaluations, inverse decisions, new observation fixtures or archive
classifications were produced. Synthesis: paper/ATTACK_CONTINUATION_2026_09_17.md.

OBSERVATION-FORCED MARGINS: ATTACK_OPTICAL_SEPARATORS_2026_09_17.md proves on
the original full18 closed transmitted relation that |Y_axis|<=50 implies
chi2>3/3250 and chi3>1/25 at that sampled ray. All eighteen coordinates remain
unknown; signed internal propagation is retained. Near-critical source gain
vanishes while positive gap/workpiece terms force a large displacement. This
is a global exclusion before finding an inverse. The measured condition
|y|+eta<=50 is sufficient; apply it to every sampled coordinate for uniform
sampled margins. Unsampled times and arbitrary recentering are not covered.
No observation array was checked here. Forty-eight exact controls passed and
three independent mathematical reviews found no issues.

CONTRACTION AND CLOSURE: ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md uses
these data-implied margins to give O(rho) computed coefficient widths instead
of the unrestricted fourth-root rate, preserving all four affine fibers.
Its sampled domain is compact and strictly physical. If a proposed output's
strict native .001 box contains all compatible systems, every nonempty closed
coordinate-violation region has an attained positive residual gap. Critical
closure ghosts cannot cause the earlier zero-gap pathology on this class.
No useful gap size or tolerance-equality decision follows. The conservative
T=10 constant is approximately 9.44439348241222e14; illustrative gap 1 gives
level 51 and 2^714 cells instead of old level 147 and 2^2058. This sufficient
partition is still impractical, and additional physical-domain classification
cost remains unbounded. These are not measured times or lower bounds.
Five hundred sixty-four exact controls passed. An independent 47-check review
binds final proofs/reports and verifies constants, counts and compactness.

FINITE-LAG EXCLUSION: ATTACK_OBSERVATION_SEPARATORS_2026_09_17.md proves the
increment bound 2*sum(V_i*|tan ax_i|*|sin(pi*N_i*tau)|). With all nuisance
priors and sum|tan ax_i|<=.08, returns within .001 turns force increments below
.322212. Larger noise-adjusted data increments exclude the entire speed/wedge
region through a three-variable LP. No observation was used to choose the
constants. Two hundred twenty-five exact controls passed. Review corrected
one strict sign at zero speed; the initial proof/report and corrected binding
are preserved. This is a necessary constraint, not complete localization.

FINITE-GRID OBSTRUCTION: ATTACK_FINITE_DATA_2026_09_17.md fixes speeds 10/3 at
exact t_k=k/20. Six rotor configurations compress the record to 12 outputs,
while an explicit strictly physical 13-dimensional nonspeed cube has radius .01.
Borsuk-Ulam gives systems with equal entire grid scans and native separation
.02, hence arbitrary-estimator worst error at least .01 at some noiseless data.
All wedges lie between .99 and 1.01 degrees, all speeds are nonzero, and the
cube's scans are nonconstant. The pair is not located or evaluated. Seven-state
variants and generic local fibers are also derived. Literal binary64 timestamps
have a separate finite-noise transfer: midpoint allowance<4.506e-12 or clean
endpoint allowance<9.012e-12. Floating optical outputs still require their own
discrepancy certificate. Nearby distinct speeds receive a finite-noise corollary
only. One hundred thirteen scalar controls and independent proof reviews passed.

OUTSIDE THEOREM: ATTACK_GENERIC_SAMPLING_2026_09_17.md applies Sontag's analytic
identification theorem to 37 generic distinct times on a connected full18 family
with a common strict analytic interval. It distinguishes whole traces modulo
all-time equivalence; no given grid, parameter uniqueness or noise tolerance
is certified by genericity. Primary-source reviews passed. Sampling redesign
remains optional; the original observation contract is unchanged.

STATUS: T5 has substantive large-region exclusions, but complete confinement
is missing. T6 resolves one boundary issue on a declared observation class and
adds ambiguity, but complete exceptional decisions remain missing. T7 has cheap
tests and a better exponent, but no useful all-case computation. Next attack:
regular non-returning compatible regions surviving these constraints. T10 is
deferred. Counts remain 504 saved recoveries and 15,255 admissible specifications
without a saved recovery. No complete inverse or new population result is claimed.

## 2026-09-17: Regular-region attack; guarded quartic, complete affine elimination, cubic noise limit

The user requested more mathematical attack toward closure. Three independent
agents and the coordinating agent worked on optical monotonicity, coupled
global inequalities, exact decision boundaries and a new noise obstruction.
No optical evaluation, inverse decision, archive input read or recovery campaign
occurred. T10 remains deferred until T1-T9 are complete. Synthesis:
paper/REGULAR_ATTACK_SYNTHESIS_2026_09_17.md.

TERMINAL INVERSE: REGULAR_OPTICAL_BOUNDS_2026_09_17.md proves a positive terminal
slope derivative dY/dm>=144G/2125 when |Y|<=G, for fixed incoming momentum,
position, index and workpiece distance. The exact guarded polynomial has degree
at most four and at most one physical root in that band. Compatible scalar
slope width is at most85/288 times output-interval width. This conditional
optical inverse retains the unknown upstream arguments and all shared rotor
constraints; it does not turn the full18 inverse into a12-dimensional problem.
A separate observed |Y|<=50 bound forces final vertical direction>sqrt(21)/11,
about.4166, instead of prior-only1/440. Forty-five exact controls and three
independent mathematical reviews passed without substantive findings.

EXACT AFFINE FIBER: REGULAR_COUPLED_EXCLUSION_2026_09_17.md appends four identity
prior rows to the exact scan matrix. Every five-row signed cofactor inequality
is necessary, and together they are sufficient for existence of all four
affine coordinates within their original priors/noise bands. The augmented
matrix has rank4 even when the optical rows lose rank. Smaller circuits extend
to these cofactors. This applies Rockafellar's classical elementary-vector
principle; generic affine elimination is not presented as newly invented.
Native Cramer/noise inequalities and a sharp synthetic moving-cofactor example
are proved. Its global residual is1/6, and allowance1/8 excludes its entire
nonlinear interval while every fixed output hyperplane fails. This does not
demonstrate equivalent global optical confinement. All14 nonlinear coordinates
remain free.113 exact controls and independent reviews passed. One determinant
orientation wording clarification preserves the initial proof and report.

DIRECT PHYSICAL EXCLUSION: REGULAR_SIGNED_CONE_2026_09_17.md proves on each
same-sign beam/normal region that V=sigma*(x0+sum((n_i-1)*s_i)) satisfies
sigma*Y>=-5+50V/sqrt(1-V^2). This gives a quadratic necessary condition directly
in beam, glass, wedge, phase and speed coordinates, preserving all geometry
and source-position priors. Unknown-sign complementary regions remain.
An explicit ordinary full18 region with wedge tangents[.12,.125], small beam
components, and all remaining original priors is uniformly strictly physical
at every time, yet has Yx(0)>.025. A retained yx(0)+eta<=.025 excludes the whole
region without fitting. No observation was read.32 exact controls, root and
independent mathematical reviews passed.

CUBIC NOISE OBSTRUCTION: REGULAR_CUBIC_NOISE_2026_09_17.md fixes a centered
vertical source as a witness family, with first wedge<=.9degrees and other
wedges<=2degrees. Every member has a fullprior alternative changing first
index by.003 and first wedge to hold(n-1)sin(alpha) fixed. The exact directional
derivative is -s^3*(n+1)/(c+chi)*(1+n*s^2/(c*chi)). Its linear response cancels;
the surviving cubic term and exact downstream secant inequalities give the
alltime position difference bound47948497487161/5762400000000000000<8.322e-6.
At ideal y=F(theta), eta=1e-5, both explanations are compatible and every
estimator has worst native error>=.0015. All speeds may be distinct/nonzero;
all starting wedges may be>=.5degrees, and the altered wedge remains>.49.
Noiseless equality is not asserted. Arbitrarily long records cannot defeat
this deterministic noise obstruction. Floating outputs still need their own
certified discrepancy allowance.39 exact controls and three independent
reviews passed; no archive population coverage was measured.

DECISION AUDIT: REGULAR_DECISION_THEORY_2026_09_17.md credits existing exact
equality-inclusive algebraic decidability and coordinate-center geometry.
Compact moderate compatible sets have at most36 attained extrema witnessing
all arbitrary accurate centers, but finding them is a global problem. A new
identity-map counterexample proves arbitrary center/counterexample iteration
can continue forever at strict tolerance equality. The valid schedule4^-k
replaces an explicitly rejected2^-k scratch schedule. A credited weak-phase
corollary, with an alltime output bound below5, rules out uniform positive
parameter separation on the regular moderate distinct-speed class. No new
finite200-sample completeness or useful Pfaffian bound is claimed.115 exact
controls passed; the initial syntax failure/source and metadata-check failures
remain documented, with no failed optical experiment hidden or rerun.

EVIDENCE AND STATUS:344 primary exact symbolic/scalar/synthetic controls passed;
independent proof and source-binding reviews are separate. New audit artifacts
live under experiments/results/regular_attack_2026_09_17/. Before updating the
living handoff, diary, roadmap and existing target display, their exact prior
versions were snapshotted so preceding audit hashes remain reproducible.
No full Lean formalization or new optical benchmark was performed. T5 gained
exact complete affine inequalities and an ordinary optical-region exclusion,
but useful complete nonlinear confinement is still missing. T6 has additional
obstructions and a sharper termination requirement; T7 remains without useful
all-case execution. T4/T8/T9 remain unfinished and T10 deferred. Historical
counts remain504 saved recoveries and15,255 admissible specifications without
a saved recovery. No complete inverse or new archive resolution is claimed.

## 2026-09-17: T5-only sprint; fixed completion gate not passed

The user required one existing target per sprint with fixed acceptance criteria,
then authorized continued work on T5. The sprint did not close T5, and no other
remaining major target was crossed off. The verdict is recorded directly in
paper/T5_SPRINT_VERDICT_2026_09_17.md. T10 remains deferred. No optical model
evaluation, inverse decision, observation-array read, archive input or recovery
campaign occurred. The original full18 prior and strict native .001 target
remain unchanged.

AFFINE EXTREMUM COVER: T5_AFFINE_EXTREMUM_COVER_2026_09_17.md proves that every
one of the 36 attained native coordinate extrema has a witness at a vertex of
the four-affine fiber. Signed four-active-band Cramer charts cover those
vertices and the entire nonlinear feasible projection. A division-free compact
completion replaces selected bands by exact endpoint faces and applies the
complete cofactor criterion; rank-zero chart points retain genuine feasible
fibers. This requires a compact compatible set, supplied by the moderate
observation class, and is not an attained-extremum theorem on arbitrary open
physical domains. Exact synthetic examples show active determinants can tend
to zero despite identity augmentation, continuous affine selectors can fail,
and abnormal stationarity can retain whole singular feasible sets. The atlas
does not compute the nonlinear extrema. Eighty-two exact controls passed;
independent mathematical review found no substantive issue.

TERMINAL ROTOR: T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md reconstructs the last
rotor conditionally from its exact normal sequence. It retains zero wedge's
entire speed/phase fiber. At nonzero wedge, two exact grid normals determine
the rotor triplet subject to all later recurrence and prior tests. With noise,
at fixed speed the initial normal lies in two planar convex intersections of
rotated rectangles and signed disk sectors. Observation-band clipping is
essential; a root at the measured center need not exist. Fifteen outer unknowns
remain. The transformed Jacobian is a positive row rescaling of the original,
so conditional twist does not prove upstream identifiability. An irreducible
coefficient-specialized quartic also rules out a universal rational quadratic
factorization shortcut. Eighty exact controls and independent review passed.

BUFFERED EXCHANGE: T5_BUFFERED_EXCHANGE_2026_09_17.md proves that inner radius
.0009 and strict outer radius .001 require at most 325 counterexample additions,
retaining at most 36 witnesses. Complete global center and witness queries are
prerequisites. Inner-radius failure is not a .001 obstruction. A two-sided
scheme eventually decides strict accuracy away from exact minimax equality on
compact compatible sets, conditional on terminating global queries. Equality
and useful inner cost remain unsolved. Even exact empirical minimax centers
can loop forever at equality. The 180 exact synthetic controls and independent
reviews passed; no optical query was executed.

FINITE-HORIZON ROUTE: T5_FINITE_HORIZON_2026_09_17.md tests polynomial/Nash
observability as an outside route. A fixed-reference ideal can plateau and
then grow; an exact two-state counterexample prevents using that plateau as
a stopping certificate. Paired-state pullback invariance is the sound repair
in a preserved Noetherian function ring. No 200-sample optical horizon follows.
A fixed compact synthetic rotating system with a principal-root output has
arbitrarily delayed information despite strictly positive roots at every
integer sample and uniform prefix margins. It is not an optical realization;
the common invariant analytic domain is precisely the missing hypothesis.
Sixty-eight exact controls and independent reviews passed.

EVIDENCE AND VERDICT: 410 primary exact controls passed. These are symbolic,
scalar, finite-field and synthetic checks, not an optical benchmark or full
Lean formalization. The prior living status files were snapshotted before
updating the handoff, roadmap and existing target display. The sprint audit
binds final sources and the preserved preceding audit artifacts. The unresolved
core is a certified global nonlinear feasibility/witness and boundary mechanism
with useful cost. Another conditional inverse or excluded region cannot count
as T5 completion. Counts remain 504 saved recoveries and 15,255 admissible
specifications without a saved recovery.

## 2026-09-17: Full-power T5 attack; finite witness construction replaces the oracle

The user asked for a sustained full-power attack until significant breakthroughs.
Three parallel mathematical agents and the coordinating agent developed and
independently reviewed a constructive global route. Fixed target T5 remains
open: no optical global decision or useful execution bound was produced. No
remaining major target was crossed off, and T10 remains deferred. Read
paper/T5_FULL_POWER_VERDICT_2026_09_17.md. No optical evaluation, inverse decision,
observation array, archive input or recovery campaign ran. The native strict
.001 tolerance, full18 unknowns, full original priors and physical order remain.

FINITE ACTIVE-BLOCK CONSTRUCTION: T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md
replaces the previously unspecified multivariate feasibility oracle in theory.
Primary positive infinitesimal floors preserve every strict condition;
independent smaller constraint-level perturbations give regular active strata;
still smaller independent objective perturbations give finite saturated complex
critical systems. At an optimal four-affine vertex, at most18 constraints are
active and at most14 are additional to the affine basis. Only the selected
scalar optical blocks enter candidate generation; all retained observations,
prior rows and branch guards remain exact filters. Nine homogeneous optical
roots per scalar block give at most361 variables including multipliers and
saturation. The complex finiteness proof covers all saturated sheets, not only
isolated real physical points.

Groebner/quotient-algebra identities, trace-radical reduction, a separating
linear form, rational univariate representation, exact root/sign determination,
ordered standard parts and positive floor specialization specify terminating
operations. Original conditions are rechecked after the smaller perturbations
are removed. Full-set endpoints require a floor-limit; strict output witnesses
instead require positive floor specialization. This is a specialization of
classical critical-point methods, not a new decidability claim. The optical
engine is not implemented. A synthetic singular nonrational replay exercises
the finite root construction and a limit where raw rational substitution fails.

EXACT CENTER/EQUALITY: T5_MINIMAX_ATTACK_2026_09_17.md turns the original native
accuracy condition into exact shifted chart faces plus one common slack.
The slack is a fifth affine variable, leaving14 nonlinear coordinates. Its
positive feasibility is equivalent to a compatible accurate output; endpoint
attainment decides strict versus weak faces. At most19 constraints are active,
but an affine basis must contain one slack-dependent nonoptical row. Therefore
at most18 optical blocks and363 variables suffice. The same finite construction
handles this query. A compact disconnected regular-root example proves that
positive perturbed slack can have original limiting value zero; an open-set
example proves that accurate centers for every floor-restricted set need not
work for the full set. Exact limits and original attainment queries are
essential. The final positive slack must itself receive the strict floor.

GROUPED DEGREE BOUND: Preserving nonlinear, affine, root and multiplier groups
changes rotor-degree growth to D^14, where D=28(6K+7), rather than raising D to
the number of all auxiliary variables. With l affine coordinates and R roots,
the coefficient bound is C_l(r,R)*binomial(14+R,14)*D^14*28^R. Saturation adds
no multiplicative degree factor to this grouped count. Root and observability
independently derived the same coefficient formula and integer totals. At
K199,m400 the exhaustive upper candidate sums are about5.97e374 and9.04e377,
still unusable as practical guarantees. They are not runtimes, necessary work,
or lower bounds. Coefficient growth and algebraic limits have additional cost.

PHYSICAL DOMAIN TOPOLOGY: T5_DOMAIN_TOPOLOGY_2026_09_17.md proves that sequential
last-to-first wedge flattening retracts the strict physical prior onto its
all-flat convex subfamily. Both axes and every retained time stay transmitted;
signed propagation and all original bounds are respected. Thus the physical
domain is contractible. Compatible observation fibers need not be. Under a
matched full-rank witness, one fixed18-scalar subrecord is generically finite
to one, excluding lower-dimensional critical/prior-boundary images. This does
not prove uniqueness, classify a particular record, or transfer literal-time
rank certificates to an ideal rational grid.

NEW EXACT MOVING AMBIGUITY: T5_OPTICAL_CLOSURE_ATTACK_2026_09_17.md combines
quadrature and scalar optical reflection. Speeds(1,1,-3) on exact20Hz timestamps
give20 distinct joint rotor configurations but only10 independent scalar slots.
An11D native cube has every wedge in[.99,1.01]degrees, all-time exit roots>.99,
output magnitudes<14 and a provably nonconstant scan. Borsuk-Ulam gives an
identical-grid pair separated by.02 and native minimax floor.01. One speed
collision remains; no three-distinct-speed theorem is claimed. Strict optical
regularity is distinguished from inverse rank: these families have compatible
continua and do not classify the archived locally injective truth centers.
Literal-time transfer is only a separate finite-noise inequality, with no
floating-output discrepancy certificate inferred.

VERDICT: The theoretical oracle has been replaced by a specified finite
algebraic construction, including the final strict accuracy decision. Useful
optical confinement and execution are still absent. The next obligation is
complete support/region exclusion and degree reduction that makes this route
usable, without reintroducing guessed active sets or unexamined solutions.
All preceding frozen artifacts and prior living status versions were preserved.
Initial control failures (a structural expression comparison, an insufficient
pi lower bound, and an unavailable SymPy import) remain recorded with their
sources; no optical experiment failed or was rerun. Counts remain504 saved
recoveries and15,255 admissible specifications without a saved recovery.

FINAL EVIDENCE: The four final reports pass472 exact controls: global156,
minimax223, optical symmetry/inequality72 and topology21. Each proof received
independent review; the construction and grouped bound received multiple
independent reviews. These are exact scalar/synthetic checks and mathematical
reviews, not optical inverse validation or new Lean formalization. The final
provenance/status audit is experiments/results/t5_full_power_2026_09_17/audit.json.
The target canvas has source-level content checks only; no host-rendering or
TypeScript check is asserted. T5 remains open under its unchanged criterion.
