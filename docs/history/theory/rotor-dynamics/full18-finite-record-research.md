> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md)

# Finite unknown-frequency recovery: the missing analytic-tail bridge

September 27, 2026. New v12 research, following the frozen v1–v11 work.
No optical state, record, observation, expression, derivative box or
forward evaluation was generated. The external full texts below were
read; this note separates their hypotheses from the missing optical
premises. Nothing here establishes blind full18 recovery from 200 samples.

## 1. What is already proved, and what this note adds

`IDENTIFIABILITY_THEORY_2026_09_18.md`, Section 3, already distinguishes
continuous rational independence from independence **with the sampling
rate**. Its compactness argument gives target-dependent finite record
lengths and tolerances, without proving that 200 samples suffice.
Its coefficientwise leakage bounds and ideal torus-identification argument
are also prior work. The current seven-degree results establish optical
margins, response monotonicity and useful known-outer-hardware inverse
theorems; they do not supply unknown rotor frequencies.

`FINITE_RECORD_RESEARCH_2026_09_27.md` already read the finite Prony,
matrix-pencil, near-collision and decimation papers. The September 22
constructive notes already use seven-point Prony in narrow frequency
windows and a three-tone remainder on a restricted roughly 0.45-degree
hardware family. This note does not rename those results.

The additional contribution is an explicit three-torus truncation/counting
lemma, with the actual 200-sample and integer-stride budget; a sampling
alias example inside the native frequency range; and a precise generic
obstruction to obtaining blind frequency recovery from analyticity and
positive response derivatives alone. Newly read quasiperiodic-averaging
papers help identify which missing constants cannot be omitted.

## 2. What the primary theorems actually permit

**Finite exponential sums.** Aubel and Bölcskei,
*Deterministic Performance Analysis of Subspace Methods for Cisoid
Parameter Estimation*, [arXiv:1604.07196v1](https://arxiv.org/html/1604.07196v1),
Theorem 1, is directly finite and deterministic. Its input is

\[
 \widetilde z_k=\sum_{j=1}^{q}\alpha_j\zeta_j^k+e_k,
 \qquad 0\le k<n,
\]

with supplied node count (q), (n\ge2q), and (q\le L\le n-q).
For its matrix-pencil algorithm, the compressed pencil must be regular and

\[
 \gamma=\frac{\sqrt{\min(L,n-L)}\|e\|_2}
 {\alpha_{\min}\sigma_{\min}(V_L)\sigma_{\min}(V_{n-L})}<1. \tag{1}
\]

Theorem 1(11) then gives a matching bound in chordal distance; Corollary 2
has a further (d<1/\sqrt2) premise for its Euclidean conversion. The error
must include the optical-model truncation remainder, not just measurement
noise. Three physical rotors do not imply (q=3).

Moitra, *Super-resolution, Extremal Functions and the Condition Number of
Vandermonde Matrices*,
[arXiv:1408.1681v4](https://arxiv.org/html/1408.1681v4), Theorems 1.1/2.3,
bounds the condition number using the **wrap-around** separation
\(\Delta\), with the paper's indexing:

\[
 \kappa(V_m)^2\le
 \frac{m+1/\Delta-1}{m-1/\Delta-1},\qquad m>1/\Delta+1. \tag{2}
\]

This is a useful finite conditioning ingredient. It requires separation
of the retained harmonic nodes, not merely separation of the three rotor
speeds. Theorem 1.3's bad-conditioning construction concerns a general
finite-spike class; it is not an optical ambiguity theorem.

Batenkov, Goldman and Yomdin, *Super-resolution of near-colliding point
sources*, [arXiv:1904.09186v2](https://arxiv.org/html/1904.09186v2),
Theorem 2.10, requires a finite spike train, nonzero amplitudes, a specified
near-collision cluster with positive separations and separated other
nodes. Its observation contract is the Fourier function on the **whole**
interval \([-\Omega,\Omega]\), equation (1.3). Under the small-noise
condition of order \((\Omega\Delta)^{2p-1}\), the theorem body's cluster
node error is of order
\(\epsilon\Omega^{-1}(\Omega\Delta)^{-2p+2}\); the amplitude error has
power \(-2p+1\). Remark 5.1 leaves the minimum finite sampling rate for
those rates open. These results explain the cost of near collisions, but
do not certify our 200 fixed samples or exact collisions. These three
primary sources were reread from the retained full texts.

**Quasiperiodic averaging.** Das and Yorke, *Super convergence of ergodic
averages for quasiperiodic orbits*, Nonlinearity 31 (2018), 491–501,
[DOI:10.1088/1361-6544/aa99a0](https://doi.org/10.1088/1361-6544/aa99a0),
[primary full text](https://arxiv.org/html/1506.06810v5), was newly read.
Theorem 1.1 requires a smooth conjugacy to a torus rotation, a smooth
observable/window and a Diophantine rotation vector. Equation (6) requires

\[
 |\ell\cdot\rho-a|\ge C_\beta\|\ell\|^{-d-\beta}
 \quad(\ell\ne0,\ a\in\mathbb Z),\qquad C_\beta>0. \tag{3}
\]

Theorem 3.1 gives error \(C_m n^{-m}\) when the differentiability order
\(M>d+m(d+\beta)\). Its constants require the map, observable, window and
small-denominator information; the asymptotic result is not a uniform
numerical tolerance at (n=200). Corollary 2.1's frequency calculation
also requires a supplied smooth unit-degree torus-valued observable and
a consistent smooth increment lift (A1/A2). A raw two-coordinate scan of
three rotor phases has not been proved to supply these. Corollary 2.2
uses the rotation vector in its Fourier demodulation. Thus neither
corollary is a ready blind frequency estimator for the present model.

**Frequency-map analysis.** Laskar, *Frequency map analysis and
quasiperiodic decompositions*,
[arXiv:math/0305364v3](https://arxiv.org/html/math/0305364v3), was newly
read. Definition 2 selects a correlation maximum **in a neighborhood of
the desired frequency** using a continuous integral over \([-T,T]\).
Theorem 1 requires the stated decay of the window transform and its first
two derivatives, and convergence of
\(\sum_k|a_k/\Omega_k^s|\) for (s=0,1,p), where
\(\Omega_k=k\cdot\nu-\nu_1\). It obtains a (T^{-p-1}) asymptotic
frequency error; Theorem 2 refines its expansion. A finite-grid transfer
needs a quadrature error contract, a certified peak neighborhood and
small-denominator-weighted tail bounds. This is useful guidance on the
right remainder, not a global 200-sample guarantee.

## 3. An explicit analytic-to-finite-sum transfer lemma

Let \(H\) be a complex-valued, \(2\pi\)-periodic function on a
three-dimensional torus. Suppose it has a holomorphic extension to
\(|\operatorname{Im}\theta_j|<\rho\), uniformly bounded by \(M\).
The same \(\rho,M\) must hold for every hardware point in a region if
the conclusion is used to exclude that whole region. Put (r=e^{-\rho}).
Contour shifting in each coordinate gives

\[
 |c_\ell|\le M r^{\|\ell\|_1}.
\]

For exact times (t_k=k/20), the response has the finite-sum approximation

\[
 H(\phi+2\pi Nt_k)=
 \sum_{\|\ell\|_1\le K}
 c_\ell e^{i\ell\cdot\phi}
 \left(e^{2\pi i\ell\cdot N/20}\right)^k+R_k,
 \qquad |R_k|\le\tau_K, \tag{4}
\]

where, with \(s=K+1\),

\[
 \frac{\tau_K}{M}=
 r^s\left[
 4\left(\frac{s^2}{1-r}+\frac{2sr}{(1-r)^2}
       +\frac{r(1+r)}{(1-r)^3}\right)+\frac{2}{1-r}
 \right]. \tag{5}
\]

Proof: the shell \(\|\ell\|_1=j>0\) contains \(4j^2+2\) integer
vectors. Sum the coefficient bound and differentiate the geometric series
twice. This proof is independent of any optical evaluation.

The potential node count through degree \(K\), including DC, is

\[
 Q_K=\frac{4K^3+6K^2+8K+3}{3}.
\]

For \(K=1,2,3,4,5\), it is respectively **7, 25, 63, 129, 231**.
Thus a generic full fourth-order shell already exceeds the \(q\le100\)
budget of the finite-sum theorem for 200 samples. Removing DC by first
differences leaves up to 128 fourth-order nodes but only 199 differences,
which still fails its sample-count premise. This is a limitation of this
black-box transfer, not a lower bound for the structured optical inverse.

Exact aliases must first be merged by equality of sampled nodes, adding
their complex amplitudes. Those sums may cancel. The actual \(q\) is the
number of distinct **nonzero** resulting nodes; it is not automatically
\(Q_K\). Both support and a positive amplitude floor need certification
or explicit branches. For a \(q\)-node subsequence with integer stride
\(p\), the minimum \(2q\) samples fit only if

\[
 (2q-1)p\le199. \tag{6}
\]

At the full shell counts \(q=7,25,63\), the largest admissible strides are
15, 4, 1. Consequently a third-order full-shell model has no stride larger
than one available to the cited \(2q\)-sample method. Arbitrary real
decimations from continuous-observation theorems are unavailable here.

If the complex signal is \(X+iY\), and the deterministic RMS error on
**each** of the 200 real coordinate sequences is at most \(\eta\), then

\[
 \|e\|_2\le20\eta+\sqrt{200}\tau_K. \tag{7}
\]

Any timestamp, model or numerical discrepancy requires its own additional
allowance. Combining (7) with (1) is a precise conditional transfer.
It still needs node count, merged amplitude bounds, singular-value bounds,
and the cited algorithm's pencil hypotheses. To obtain speed bounds it
also needs a certified assignment of the recovered harmonic nodes to the
three physical generators, including every permitted alias. Equations
(4)–(7) alone do not perform that assignment.

The relevant finite-order separation is

\[
 \Delta_K(N)=\min_{\ell\ne j,\ \|\ell\|_1,\|j\|_1\le K}
 \operatorname{dist}((\ell-j)\cdot N/20,\mathbb Z). \tag{8}
\]

Positive separation of the three fundamental speed magnitudes does not
bound (8). A failed amplitude/separation gate retains zero-wedge,
collision and resonance branches; it cannot discard them from full18.

## 4. An exact sampling alias within the native frequency range

Consider only the symbolic frequencies

\[
 N=\left(\sqrt{10},\sqrt{11},
 \frac{20-\sqrt{10}-2\sqrt{11}}3\right). \tag{9}
\]

They are positive, distinct and less than \(7/2\). For example,
\(3<\sqrt{10}<16/5\), \(33/10<\sqrt{11}<10/3\), and
\(152/45<N_3<52/15<7/2\); also \(N_3>10/3>N_2\).
The three frequencies are rationally independent: relative to the
independent basis \(1,\sqrt{10},\sqrt{11}\), their coefficient matrix
has determinant \(20/3\). Nevertheless

\[
 N_1+2N_2+3N_3=20.
\]

The two degree-three modes \(\ell=(1,2,0)\) and \(j=(0,0,-3)\)
therefore have exactly the same node on the \(k/20\) grid. This makes
\(\Delta_3(N)=0\) before merging, despite continuous rational
independence. A nonzero alias to DC needs total order at least six under
\(|N_i|\le7/2\), because five times \(7/2\) is less than 20; the
relation above attains six.

This illustrates the sampling-rate exception already present in the
September 18 theorem. It does **not** assert that either harmonic is
nonzero in a particular optical system, nor construct two optical
systems with the same scan.

## 5. Why smooth positive responses cannot alone recover unknown rotors

Here is a generic obstruction, with no optical model or sampled values
instantiated. Fix finitely many distinct times and choose an interior
frequency/phase such that all scalar cosine nodes are distinct; choose
them so that all sine nodes are distinct as well. The excluded choices
lie in finitely many trigonometric coincidence sets, so such choices
exist. Write the nodes in either channel as \(x_k\). A nearby different
frequency produces distinct nodes \(x'_k\).

There is a unique polynomial \(P\) of degree at most \(n-1\) such that

\[
 P(x'_k)=x_k-x'_k\quad\text{for every }k.
\]

As the frequency perturbation tends to zero, the interpolation matrix
converges to an invertible matrix and its right-hand side tends to zero.
Thus all coefficients of \(P\) tend to zero. On any fixed compact complex
neighborhood, \(P\) and its derivative converge uniformly to zero.
Consequently \(h(x)=x+P(x)\) is analytic with \(h'\ge1/2\) on
\([-1,1]\) for a sufficiently small nonzero perturbation, yet
\(h(x'_k)=x_k\) for the entire finite record. Any fixed analytic norm
bound with slack above the baseline also survives.

For three rotors, take the baseline response \(H(s_1,s_2,s_3)=s_1+s_2+s_3\)
in each channel, perturb the first frequency, and add the corresponding
one-variable correction to \(s_1\). All three partial derivatives remain
positive and uniformly bounded below; both channels keep their exact
finite records. This statement permits an independently unknown analytic
response in each channel. It is **not** a member-of-the-canonical-model
claim: the physical model has shared finite-dimensional glass, geometry
and phase constraints that these interpolating polynomials need not obey.
Nor does the construction supply a prescribed nonlocal frequency error.

It does prove that analytic continuation, positive wedge derivatives and
finite sample count, by themselves, cannot establish the desired blind
frequency uniqueness. A valid full18 proof must use quantitative physical
coefficient constraints or the original coupled equations.

## 6. Concrete next target and limits

The strongest justified spectral target is to certify, over candidate
seven-degree **physical** regions with all unknown hardware retained, a
structured finite-node representation with at most 100 nodes and a
uniform remainder small enough for (1). One route is an explicit complex
neighborhood/branch bound yielding \((\rho,M)\), followed by (5); a more
promising sharp route may exploit the actual optical coefficient
relations to avoid retaining the entire fourth-order shell. The existing
real radical margins establish neither the necessary numerical strip
width/norm nor a sufficiently small third-order tail. These quantities
have not been proved or evaluated here.

Even a successful local spectral gate requires exact alias/support
branches and physical consistency checks, and cannot be complete on the
whole prior using a positive amplitude/separation premise. The existing
source-bound cofactor/cover machinery remains the fallback for the
retained branches. This is an actionable missing-bound problem, not an
assertion that a generic spectral algorithm already closes full18.

## Evidence

The new source index is
`tmp/full18_finite_record_research_2026_09_27/source_index.json`; it records
URLs, inspected theorem sections and hashes for the new Das–Yorke/Laskar
full texts and the three retained finite-recovery texts. The small exact
control `experiments/full18_finite_record_research_2026_09_27.py` checks
shell counting, the closed tail identity, sample/stride budgets, and the
symbolic native-range alias. It executes no optical model or observations.
