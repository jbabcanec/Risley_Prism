> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_RECORD_RESEARCH_2026_09_27.md)

# Primary-source research: finite records, Prony methods and collisions

September 27, 2026. This note records external research read during the
full18 attack. It does not report optical observations, recovery trials,
or a new full18 guarantee. Primary arXiv full texts were fetched and read;
local evidence copies are listed below.

## 1. The directly usable deterministic finite-sample theorem

Celine Aubel and Helmut Bolcskei, *Deterministic Performance Analysis of
Subspace Methods for Cisoid Parameter Estimation*, ISIT 2016,
[arXiv:1604.07196v1](https://arxiv.org/html/1604.07196v1).

Theorem 1 analyzes the actual finite model

    x_tilde[n] = sum_{j=1}^q alpha_j*z_j^n + e[n],
    n=0,...,N-1,  |z_j|<=1.

The number q is supplied; N>=2q and q<=L<=N-q. For its matrix-pencil
case, the compressed pencil must be regular and

    gamma = sqrt(min(L,N-L))*||e||_2 /
            (alpha_min*sigma_min(V_L)*sigma_min(V_(N-L))) < 1.

Theorem 1(10)-(11) then gives a deterministic matching bound in the
chordal metric, depending explicitly on gamma, amplitude ratio and the
two Vandermonde condition numbers. Corollary 2 converts it to Euclidean
node bounds under the additional displayed d<1/sqrt(2) hypothesis.
No Gaussian noise, Fisher matrix or asymptotic N assumption is required.
The paper also treats ESPRIT, with its own stated matrix and perturbation
hypotheses; the matrix-pencil statement above should not be silently
substituted into a different implementation.

Transfer to this project: the remainder e must include BOTH measurement
error and the rigorously bounded difference between the exact optical
record and the particular finite exponential model used. Its energy
bound, the nonzero amplitude floor, the node count and the Vandermonde
lower bounds must hold throughout any region being certified. An FFT
peak list, a reference-truth tail, or a small empirical fitting residual
does not establish those premises for every physical competitor.

The theorem supplies a sound conditional rotor-localization gate. It
does not prove that a fifteen-degree optical record consists of three
cisoids. Exact collisions give repeated Vandermonde columns, and weak
wedges can remove the required amplitude floor. Those branches must be
retained in the full physical model when the gate fails.

## 2. A sharper separated-node conditioning ingredient

Ankur Moitra, *Super-resolution, Extremal Functions and the Condition
Number of Vandermonde Matrices*,
[arXiv:1408.1681v4](https://arxiv.org/html/1408.1681v4).

Theorems 1.1 and 2.3 prove, with the paper's Vandermonde indexing and
minimum wrap-around node separation Delta,

    kappa(V_m)^2 <= (m+1/Delta-1)/(m-1/Delta-1),
    provided m > 1/Delta+1.

Theorem 1.2 and the quantitative Theorem 2.8 apply this to a modified
matrix-pencil reconstruction with deterministic noise tolerance. The
important usable item is the explicit Vandermonde conditioning control,
which can replace a loose generic inequality when its actual indexing
and unit-circle hypotheses match the implementation.

It remains a separated-node result. Normalized frequency separation is
the speed difference divided by the sample rate, with wrap-around;
native hertz, the paper's m, and the actual Hankel dimensions cannot be
interchanged. The theorem gives no collision guarantee and cannot
authorize a narrower rotor prior for the universal task.

## 3. What the near-collision theory actually says

Dmitry Batenkov, Gil Goldman and Yosef Yomdin, *Super-resolution of
near-colliding point sources*,
[arXiv:1904.09186v2](https://arxiv.org/html/1904.09186v2).

Theorem 2.10 establishes minimax rates for a finite spike train with a
single approximately uniform p-node cluster and separated other nodes.
Definition 2.5 requires cluster pairwise separations between tau*h and h
and positive separation from other nodes. The proof's inverse-Jacobian
steps require positive lower bounds on every relevant amplitude; see
Proposition 5.4 and Appendix D. Use those componentwise hypotheses in a
transfer rather than relying on the theorem display's abbreviated
amplitude-norm notation.

For Delta=tau*h and SRF=1/(Omega*Delta), under the stated bandwidth
conditions and epsilon<=c*(Omega*Delta)^(2p-1), the THEOREM BODY gives

    cluster node error  ~ (epsilon/Omega)*SRF^(2p-2),
    cluster amplitude error ~ epsilon*SRF^(2p-1).

Outside the cluster the respective rates are epsilon/Omega and epsilon.
The constants depend on the declared class parameters. The abstract's
node exponent differs from the theorem body; the exponents above are
read from Theorem 2.10 and the main-text display, not copied from the
abstract. These are worst-case class rates, not assertions about every
individual geometry or a full optical native-coordinate error floor.

Two especially relevant limitations are explicit in the paper:

* The observation contract is a Fourier function on the WHOLE interval
  [-Omega,Omega], with bounded error. The proof uses varying real
  decimation factors and different measurements to remove aliases.
* Remark 5.1 identifies the minimal finite sampling rate needed for the
  same rates as further work. It does not establish our particular 200
  equally spaced measurements. Exact collisions Delta=0 are excluded.

Thus importing this theorem alone would leave precisely the finite-record
bridge the project still needs. Its useful lesson is to distinguish
cluster localization from recovery of every individual frequency, and
to keep amplitudes/hardware correlations when the latter is ill-conditioned.

## 4. A recent algorithm, and its unproved broad-case step

Rami Katz, Nuha Diab and Dmitry Batenkov, *Decimated Prony's Method for
Stable Super-Resolution*, IEEE Signal Processing Letters, 2023,
[DOI:10.1109/LSP.2023.3324553](https://doi.org/10.1109/LSP.2023.3324553),
[arXiv:2210.13329v4](https://arxiv.org/html/2210.13329v4).

Algorithm III.1 varies the decimation factor, solves small Prony systems,
lists aliases, and uses a histogram to select common frequency bins.
This is computationally appealing for proposing near-collision rotor
regions. The paper's correctness theorem is more limited than its title
might suggest: Theorem 3 treats the SINGLE cluster containing all nodes,
with a further technical assumption specified in the appendix. Remark 2
explicitly says that correctness for the general case remains a conjecture.
The discussion of general alias selection also invokes high probability.

Consequently its histogram is not an admissible deterministic exclusion
criterion for this project. It can propose a region; exact interval
root enclosures and consistency against retained observations would have
to certify it. The required g(lambda*k) samples must be present or have
a separately certified interpolation allowance. Arbitrary real lambda
does not become available from the fixed grid by renaming the sample index.

## 5. The older integer-decimation/homotopy route is more grid-compatible

Dmitry Batenkov, *Accurate solution of near-colliding Prony systems via
decimation and homotopy continuation*,
[arXiv:1501.00160](https://arxiv.org/html/1501.00160).

Definition 4 uses the actual subsequence m_(p*k) with INTEGER p, so this
sampling operation can be performed on a fixed record without invented
samples. Theorem 3 treats the regime where all nodes form a cluster,
with positive distinct-node separations, known multiplicities and
nonzero leading coefficients. Section 3 builds a small Hankel-type
polynomial system in the decimated nodes and uses homotopy to locate its
isolated solutions. Theorem 5 is a small-noise conditioning/recovery
statement under the preceding assumptions, with constants depending on
the known multiplicity structure.

The paper explicitly retains spurious-solution pruning and p-th-root
alias selection; decimation does not remove them. Nor does an exact
speed collision in the optical chain automatically produce the known
polynomial-in-time multiplicity model assumed by generalized Prony.
The ordered physical prisms remain distinct unknown hardware even if
some frequencies coincide.

## 6. Concrete next work supported by these sources

The most defensible imported idea is a *certified integer-stride rotor
proposal stage with cluster branches*, coupled to the full physical
constraints already in the repository.

1. Use only available strides p with (2q-1)*p<=199. For a pure q=3
   exponential model this allows p=1,...,39, but q must include the
   actually retained modes; optical harmonics cannot be discarded by
   declaring q=3.
2. For each physical region, bound its structured optical remainder
   and combined observation error before applying a finite-N theorem.
   Keep all coefficients tied to the same glass, beam, geometry and
   wedge parameters. This is the hard physical bridge, not an external
   theorem supplied by these papers.
3. Where amplitude and Vandermonde bounds pass, use deterministic
   pencil/Prony root enclosures, retain EVERY allowed alias, and intersect
   with other retained strides. Interval intersection replaces histogram
   frequency voting as the certificate operation.
4. Where those bounds fail, preserve a cluster/zero-mode branch instead
   of excluding it. The exact terminal-event and full optical relation
   must still account for those branches. For example, a two-cisoid pair
   can be written exactly as

       exp(i*mu*t)*(A*cos(delta*t) + i*C*t*sinc(delta*t)),
       A=a_minus+a_plus, C=delta*(a_plus-a_minus).

   The relation C=delta*(a_plus-a_minus) and amplitude bounds must remain.
   Letting C vary freely at delta=0 creates a different confluent model.
   This reparameterization is a conditioning option, not permission to
   merge physical prisms or discard their nonlinear mixed harmonics.
5. Certify every proposed full18 candidate with the exact physical map
   and complete-record residual. A well-localized harmonic fit remains
   insufficient for glass/geometry reconstruction.

This identifies a concrete use of external results without pretending
they already solve the outer fifteen coordinates. A small, exact
integer-stride/alias control would be the next implementation step;
before any optical execution, the remainder and cluster branches need
an explicit theorem and the existing campaign stops must be respected.

## Evidence and current status

Full primary-source HTML text was fetched on September 27, 2026. Files
under `experiments/results/universal_attack_2026_09_27/research/` include
`1604.07196_clean.txt`, `1408.1681_clean.txt`, `1904.09186_clean.txt`,
`2210.13329_clean.txt`, and `1501.00160_clean.txt`. The clean copies retain
the articles' TeX math strings. Separate abstract copies were saved for
the first three papers. The DPM DOI/title was verified through Crossref
and its substantive claims checked against the full primary text.

No claim here changes the recovery ledger, certifies a fifteen-degree
inverse, closes finite-record full18 localization, or proves a useful
all-case runtime. The new executed terminal event sweep is documented
separately in `FINITE_RECORD_ATTACK_2026_09_27.md`.
