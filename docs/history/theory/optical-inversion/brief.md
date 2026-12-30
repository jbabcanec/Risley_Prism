> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/BRIEF.md)

# Brief for the two-prism theorem attack (2026-09-28)

## Current requirement: finite input precision (2026-09-30)

The user requires relief from extreme precision in the supplied scan data.
Input accuracy is a constraint on the inverse problem, not a quantity the
proof may make arbitrarily stringent to obtain its conclusion. Internal
arithmetic accuracy is separate: computing more digits does not create
more accurate observations.

Use an explicit hard input allowance eta, fixed BEFORE deriving the
recovery guarantee. As an initial research benchmark, use eta=1e-8 in
the model's native position units and retain the existing native-coordinate
target epsilon=.001. This benchmark is an assistant-selected working
target, not a precision supplied by the user or an achieved result. Actual
rounding and measurement errors must both fit inside eta. Retain the
existing 200 timed positions as the working input protocol unless the
user changes what information is given; a longer-record theorem must
still state its length separately.

The required conclusion is that every physical specification compatible
with the supplied information and its hard error bound lies within epsilon
of the returned specification, on explicit broad hardware and excitation
conditions. A valid impossibility result may show which conditions must
change. Exact reconstruction of the parameters under positive input
uncertainty is not the claim.

Do not count an algorithm as meeting this target by shrinking eta after
the proof, requesting exact real-valued input, assuming unmeasured optical
derivatives or Fourier coefficients as data, or substituting a local
certificate for exclusion of distant compatible systems. If an intermediate
coefficient or invariant has a precision bound, identify that input level
explicitly; it is not automatically a bound on the recorded positions.

Status: this precision-constrained full18 theorem is OPEN. Y proves a
global algebraic shape inverse at the coupled-jet level. W's extreme
finite-record guarantee does not meet this working benchmark. X proves
that some broader noise claims fail through physical near-cancellation,
so a useful regime also needs quantitative distinguishability over the
actual observation window. No existing result here proves that merely
requiring nonzero, distinct or individually fast rotors is sufficient.

Constructive expansion, 2026-10-01: AA_two_screen_angular_inverse.md and
AB_two_screen_geometry.md prove a different, controlled measurement
protocol for the canonical model. Under their R5 and exact-control
assumptions, 52 paired-plane screen positions give global full18
compatible-pair diameter below .001 with hard coordinate error 1e-8.
AC_vector_layer_stripping.md gives an exact algebraic inverse for full
3D vector Snell optics using fifteen controlled configurations, known
actuator order and nonzero incoming transverse incidence at each stage.
Its finite-noise reach is unproved. These explore changed measurements
(and, for AC, changed physics); neither supersedes the original passive
200-position target or assumes that the user approved changing its input.

Current assembly, 2026-09-29: J_assembly.md and N_native_accuracy.md
prove the explicitly longer-record P=2 target, including all native
physical competitors and 1/1000 native accuracy. The original K=200
T5 criterion is not achieved. The instructions and original targets
below are preserved as the brief; later results supersede its status
descriptions of individual interfaces.

Wedge-range extension, 2026-09-29: P_full_wedge_range.md replaces the
fixed 5.74-degree lower cutoff by a family of explicit scale-dependent
theorems covering every nonzero angle in [-18,18]. The finite speed
test and physical-sample hypotheses remain. Exactly zero has a proved
fourteen-coordinate ambiguity. A fixed algebraic speed pair works at
every wedge scale, and an all-time obstruction proves that a common
positive noise threshold cannot hold as nonzero wedges approach zero.

Read this whole file before doing anything. Then read the files it points to.

## 0. What this is and what it is not

Goal: a theorem, with explicit constants, that the Risley prism inverse
problem is solved on a declared domain. "Solved" means: from one finite
record of the scan, every physical specification compatible with the record
within a hard error allowance lies within an explicit distance of one
constructively computable specification, or an explicit obstruction says why
not. We start with one and two prisms (P = 1, P = 2), then P = 3.

This is pure theorem-and-proof work. The following are forbidden and will be
discarded: running any solver on synthetic or archived cases, success rates,
recovery counts, statistical or probabilistic arguments, "author/audit pass
counts", manifests, and any claim not proved in the note. Numerics are
allowed only as part of a proof: exact symbolic verification of an identity
(sympy), exact rational arithmetic, or a validated interval enclosure that
proves one explicit inequality over one declared box (a computer-assisted
proof, labelled as such). Truth-initialized fits are never evidence.

Every statement is labelled: Theorem or Lemma (proved in the note, with the
proof), Proposition (proved, routine), Conjecture (state the evidence), or
Open. Every constant is explicit or is an explicit function of declared
regime constants. If a step needs a hypothesis, state it as a hypothesis.

Writing style (the user's standing rule): plain, no flourish, no em dashes,
no metaphors, no invented history, no adjectives about your own work.

## 1. The model, exactly

Notation follows `IDENTIFIABILITY_THEORY_2026_09_18.md` section 1 and
`RAY_STATE_INVERSE.md` section 1. Read both.

Prisms i = 1..P in physical order along the optical axis z. Each prism has a
flat entry face and a tilted exit face; both faces rotate together at
signed speed N_i (Hz) with phase ay_i (deg) at t = 0. The wedge angle is
ax_i (deg); write A_i = sin(ax_i) and gamma_i(t) = ay_i (rad) + 2 pi N_i t.
Glass index n_i in [1.3, 1.8]; surroundings index 1.

The scan is traced per axis. For the x axis the exit face of prism i has
tilt sine s_i = A_i cos(gamma_i); for the y axis, c_i = A_i sin(gamma_i).
Along one axis a prism with tilt sine s (phi = arcsin s) acts on the ray
direction theta (angle to z) by

    a = arcsin(sin(theta_in) / n),  c = arcsin(n sin(a + phi)),
    theta_out = c - phi,

equivalently, in horizontal direction components a = sin(theta_in),
b = sin(theta_out): with B = sqrt(n^2 - a^2), v = sqrt(1 - b^2),
Z = a b + B v, Delta = b - a, C = B - v, L = sqrt(Delta^2 + C^2),
the face is (s, cos phi) = (Delta/L, C/L) and the branch guards are C > 0,
Z > 1 (RAY_STATE_INVERSE section 1; this is the exact converse: face from
two rays). Position transfer through a prism, with entry position P on the
entry face (measured on the axis), exit position on the exit face and
propagation over a gap G to the next entry face:

    M = B (Z - 1) / (v (n^2 - Z)),  H = a (Z - 1) / (v (n^2 - Z)),  tau = b/v,
    P_next = M P + 3 H + G tau.

Geometry constants (fixed in the model): source to first entry face 6,
prism thickness 3, gap g between consecutive prisms (one unknown, shared),
workpiece distance d_W after the last exit face. Beam: angle beta (deg, per
axis) and position p (per axis) at the source plane. So for P prisms the
unknowns are

    N_1..N_P, ax_1..ax_P, ay_1..ay_P, n_1..n_P, d_W, g, beta_x, beta_y, p_x, p_y

(4P + 6 unknowns; 14 for P = 2, 18 for P = 3; corrected 2026-09-29, the
first version said 3P + 6). Prior box: |N| <= 3.5,
|ax| <= 18, |ay| <= 18, n in [1.3, 1.8], d_W in [50, 200], g in [2, 15],
|beta| <= 25, |p| <= 5. Physical order is part of the specification and is
NOT a symmetry (a permuted order sits in a different basin).

The floating-point reference is `reverse_problem_v2/core.py`; the exact
mathematical model with certified branch margins is
`risley_lattice/fmodel.py` (`_trace_axis`). Branch conditions, per face:
tir: 1 - (n_r cy)^2 >= margin; fwd: sf2 >= margin; graze: |1 - m t| >= margin.
A "declared regime" is: the prior box intersected with tir >= d_tir,
fwd >= d_fwd, graze >= d_graze at every sample (or on the whole torus, say
which). Standard values used so far: (0.05, 0.10, 0.10). You may declare
stronger regimes when needed; say so.

Record: K = 200 samples at 20 Hz, t_k = k/20, k = 0..199 (T = 10 s). Each
axis observed with a hard error bound |y_k - F_k(theta)| <= eta. (The
archived campaign used 80 s / 1600 samples; results that need longer
records are welcome; state the record length as a parameter.)

Torus function: gamma = (gamma_1..gamma_P) in T^P, G_theta(gamma) =
(G_x, G_y) the position as a function of the phases; the scan is
G_theta(ay + omega t), omega_i = 2 pi N_i. Fourier coefficients zeta_m,
m in Z^P; the scan's spectrum is the set of lines m . N (Hz), aliased
mod 20 Hz. A prism with A_i = 0 is a plate: it contributes no line and its
phase is invisible. When cos(gamma_i) = 0 the x axis sees prism i as a
plate of index n_i (exactly: s_i = 0), and similarly sin(gamma_i) = 0 for
the y axis. These plate states are the basis of layer stripping.

## 2. What is already proved (do not redo; cite and use)

In `IDENTIFIABILITY_THEORY_2026_09_18.md`:
- Theorem T (section 1): position increasing in every tilt sine, exact
  scalar criterion, regime corollaries.
- Lemma A (polarization of lattice lines), Lemma B (first-harmonic sign),
  Lemma D (generator dominance: the largest line is a generator; the rotor
  rule "largest line, then largest line outside the module generated so
  far" is correct; explicit margin 0.1817 |A_i| (g_x + g_y)).
- Lemma C (shape from flat-configuration Taylor coefficients, general
  incidence, uniqueness via singularity radii sin beta = S/P,
  tan alpha = C/(P cos beta), A = cos alpha / P; r(n) = (n^2 - n + 1) /
  (2 (n - 1)^2) strictly decreasing breaks the dilation ambiguity).
- Chain position (section 2.4 end): the number of plate terms in each
  single-rotor response identifies the position of that rotor in the chain.
- Section 2.6 layer stripping: constructive inversion of the ideal record;
  only the last prism needs an unstable step (continuation to radii);
  prisms upstream then have EXPLICIT formulas
  F = 2 c_1^2 T / (2 c_2 - c_1^2 T), A = c_1 / F, n^2 = ((F+1)^2 + T^2)/(1+T^2).
- Theorem 3 (section 2.7): one inert prism; exact fibers.
- Theorem 1 (ideal record, class T, nonzero wedges, rationally independent
  speeds: determined); Theorems 1', 2' (continuous trace, any window,
  analyticity in t); Theorem 2 (sampled, qualitative constants).
- Section 6: T5 open under its criterion (explicit constants at K = 200).

Other proved pieces:
- `STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md`: at NORMAL incidence, the
  one-prism response X(u) = d t(u) + Q (1 - m(u) t(u)) is inverted by the
  exact identity z_i = C (x_i + Y) - D sqrt(x_i + Y) (odd part squared),
  divided differences, and ONE strictly monotone scalar solve; explicit
  loss factors; deterministic interval readout. Unknown incidence is open.
- `LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md`: the one-prism response
  satisfies an implicit polynomial relation with at most 25 coefficients;
  33 distinct squared tilts determine it; free-coefficient readout is
  catastrophically ill-conditioned (do not go that way).
- `CHAIN_POSITION_ALGEBRAIC_2026_09_22.md`: algebraic degree identifies
  chain positions.
- `RAY_STATE_INVERSE.md` section 1: exact face-from-two-rays formulas and
  position transfer (quoted above), all denominators positive on the
  branch. Section 3: one-to-one correspondence of the lifted formulation.
- Exact ambiguities known: zero wedge (phase invisible, Theorem 3); first
  plate glass/source ambiguity (`FAILURE_THEORY.md`); rational relations
  among speeds; with wedges (+6,+6,-6) and slow speeds the workpiece
  distance is indistinguishable over [50, 200] at any positive allowance
  (`RAY_STATE_INVERSE.md` section 7); an exact all-active saddle of the
  200-sample least-squares objective exists (`WIDE_ANGLE_RESEARCH_2026_09_27.md`).
- `T5_HUNT_PLAN_2026_09_21.md`: torus coverage of the 10 s record (about
  0.7 rad) and steps A to E of the long-record route.
- 2026-09-28 (this session): a wrong physical order of the prisms is a
  separate basin of the least-squares objective with scan RMS about 0.3
  units at 10 to 17 degree wedges (observed, not proved).

## 3. The targets

Each agent owns one letter. Write your note to
`paper/P2_THEORY_2026_09_28/<LETTER>_<short_name>.md`. Any exact check
script goes in `experiments/p2_theory_2026_09_28/<LETTER>_*.py` (sympy or
exact rational or validated intervals only; no optical batteries; never
import `solve18`/`solve9`). Do not edit any other file.

A. Rotor with explicit finite-record constants (P = 2, then P = 3). From
   K samples with allowance eta, explicit confinement of (N_1, N_2, ay_1,
   ay_2): make Lemma D quantitative for a finite record (leakage of the
   other lines through the finite window; amplitude estimation error), so
   that the speeds are confined to explicit intervals and the phases to
   explicit arcs. State the hypotheses (line separation, record length).

B. Coefficient recovery with explicit constants (any P). Let E be the
   K x L matrix E_{k,m} = exp(2 pi i (m . N) t_k) over the lattice set
   |m|_1 <= Kmax. Prove an explicit lower bound on its smallest singular
   value from the minimum circular separation delta of the frequencies
   m . N mod 20 Hz and K, via the large sieve / Montgomery-Vaughan
   generalized Hilbert inequality (two-sided: K - 1/delta' <= ... <= K +
   1/delta' with delta' in cycles per sample) or Ingham-type inequalities.
   Conclude: with the least-squares estimate from the K samples, |zeta_hat
   - zeta|_2 <= (sqrt(2K) eta + tail) / sigma_min, with the truncation tail
   treated as bounded noise. Give the exact statement and the citations
   (Montgomery and Vaughan 1974, Selberg; state which version you use and
   prove any adaptation). Then evaluate the condition delta' > 1/K for our
   record: what separation in Hz does it demand, and for P = 2 with |m|_1
   <= Kmax how many lines is that.

C. Analyticity strip and Fourier tail (P = 2, then P = 3). In a declared
   regime, prove explicit sigma_i > 0 and M such that |zeta_m| <= M
   exp(-sum_i sigma_i |m_i|): complexify each gamma_i, bound the distance
   from the real torus to the nearest branch singularity (TIR: n sin(a +
   phi) = +-1; forward: sf2 = 0; graze: 1 - m t = 0) in terms of the
   margins, and apply Cauchy estimates with an explicit sup bound of the
   position on the complex polystrip. Give the resulting explicit tail
   bound sum_{|m|_1 > Kmax} |zeta_m|.

D. Pointwise reconstruction and plate-state reduction (P = 2). Using B and
   C as black boxes with their stated constants, prove: the torus function
   is known at every gamma with explicit error eps_G(eta, K, Kmax, delta,
   sigma, M). Then state exactly the reduction at the plate states of
   prism 1: for the x axis at gamma_1 = pi/2 (and 3 pi/2) the record
   equals the one-prism response of prism 2 to an incoming ray of direction
   beta_x and position p_x + 6 tan beta_x + 3 tan(arcsin(sin beta_x / n_1))
   + g tan beta_x (prove this plate displacement from the transfer
   formulas), and the same for the y axis at gamma_1 in {0, pi}. Write the
   resulting one-prism data (both axes) with its error, as input to E.

E. THE CRUX. One-prism inverse with unknown incidence and unknown entry
   position, explicit modulus. Data: the x-axis one-prism response
   X_x(gamma) for all gamma (from D) with sup error eps, and the y-axis
   response X_y(gamma); unknowns A, n, d, beta_x, beta_y, Q_x, Q_y (seven;
   A, n, d shared by the axes). Uniqueness is Lemma C. Wanted: an explicit
   L such that any two parameter sets in the regime whose responses differ
   by at most eps in sup norm differ by at most L eps in each parameter
   (or the best explicit Holder-type bound you can prove). Routes to try,
   in this order: (1) extend the divided-difference identity of the
   structured inverse (odd/even parts in u) to nonzero incidence by
   centering at the tilt u* where the outgoing ray is undeviated, or by
   using both axes; (2) Taylor coefficients at u = 0 for both axes and the
   explicit formulas of Lemma C with explicit remainder control by Theorem
   T's derivative bounds; (3) an explicit lower bound on the smallest
   singular value of the 7-parameter Jacobian of the sampled response over
   the regime, proved by analysis or, if necessary, by a validated
   interval enclosure over the declared box (label it a computer-assisted
   proof; the box has seven dimensions; exploit monotonicity to reduce).
   Report honestly if only a conditional or partial modulus is reachable.

F. Upstream prism with explicit Lipschitz constants (P = 2). Given the ray
   entering prism 2 (direction and position) as a function of gamma_1 with
   explicit error, invert prism 1 and the beam: (A_1, n_1, beta, p, g) by
   the explicit formulas of section 2.6 (F = 2 c_1^2 T / (2 c_2 - c_1^2 T)
   etc.) or better ones; prove their Lipschitz constants on the regime,
   with finite differences replacing derivatives where the data are
   sampled in gamma_1. Include the case T = 0 (normal incidence into prism
   1) with an explicit alternative.

G. Physical order with explicit separation (P = 2). Prove a lower bound,
   explicit in the parameters and regime, on the sup-norm distance over
   the torus between the true response and the response of the swapped
   order with the SAME rotor and shape parameters (or with the best
   competing shape: state which), so that the order is decided from the
   record with allowance eta whenever eta is below the bound. Use the
   plate-count argument of section 2.4 or the algebraic-degree argument of
   `CHAIN_POSITION_ALGEBRAIC_2026_09_22.md` and make it quantitative.

H. Clever track: exact algebraic structure of the Fourier coefficients
   (P = 1 first). The one-prism response is an algebraic function of
   z = exp(i gamma); hence its generating function is algebraic and its
   Fourier coefficients satisfy a linear recurrence with coefficients
   polynomial in (A, n, d, Q, incidence). Derive the recurrence (or the
   annihilating differential operator), determine how many exact
   coefficients zeta_k identify the parameters, and study whether this
   gives an exact finite inverse from Fourier data with a provable
   modulus, or whether it inherits the free-coefficient ill-conditioning.
   Also examine the exact torus averages (mean of the response, mean of the
   square) as closed-form invariants. Anything exact and new here is
   valuable; say clearly what is proved and what is conjectured.

I. Exceptional set for P = 2 with quantitative nonresonance. Classify
   exactly what is determined when N_1 = +-N_2, when N_1/N_2 = p/q with
   small p + q, and when a wedge is zero (Theorem 3 analogs with proofs).
   Then replace "rationally independent speeds" by an explicit
   nonresonance condition sufficient for the lines |m|_1 <= Kmax to be
   delta-separated mod 20 Hz (as B needs), and give the measure of the
   speed pairs in the prior that violate it.

## 4. Report format

Finish with a report to the orchestrator of at most 400 words: the exact
statements you proved (hypotheses, constants), what is conjectural, what is
open, what you found wrong in existing notes (if anything), and the path of
your note. No success rates, no adjectives.
