> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_INVERSE_THEORY.md)

# An exact algebraic route for the full 18-parameter inverse

September 16, 2026. The original derivation below used literature and symbolic
reasoning only. Subsequently authorized bounded implementation checks are
recorded separately in [ALGEBRAIC_PROGRESS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_PROGRESS.md), with the
sparse decomposition in [ALGEBRAIC_SPARSITY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_SPARSITY.md).
This is a mathematical formulation and research assessment,
not a demonstrated fast algorithm. The derivation concerns the declared reduced
per-axis optical model, not independently validated three-dimensional optics.

## Finding and recommendation

The strongest lead is **real algebraic geometry**: rewrite the sampled optical
model as polynomial equations and inequalities, retaining every physical branch
condition. This gives a complete decision framework for finite data, including
boundary cases that successive interval bounds alone might never settle.
All eighteen physical parameters remain unknown. The additional variables below
describe intermediate ray states; their values are forced by the physical
parameters on the selected branch.

This advances beyond the interval-search design in
[GLOBAL_INVERSE_DESIGN.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_INVERSE_DESIGN.md). It supplies more structure
and a different termination theorem. It does not establish practical runtime.
The priority is the exact formulation and its sparse algebraic structure, then
applicable global certificates or root methods. Generic full-size algebraic
elimination is not yet a credible production solver.

## 1. An invertible change of coordinates preserves all eighteen unknowns

First use exact sampling times t_k=k*Delta with Delta=1/20. Let phi be the
rotation phase in radians, alpha the wedge angle, and beta a beam angle. Set

\[
h_i=\tan(\pi N_i\Delta),\quad p_i=\tan(\phi_i/2),\quad
a_i=\tan\alpha_i,\quad b_x=\tan\beta_x,\quad b_y=\tan\beta_y.
\]

Together with three glass indices, d_W, gap, and two source positions, these
are eighteen transformed physical coordinates. Their bounds are

\[
|h_i|\le\tan(7\pi/40),\quad |p_i|\le\tan(\pi/20),\quad
|a_i|\le\tan(\pi/10),\quad |b_x|,|b_y|\le\tan(5\pi/36).
\]

Each tangent is one-to-one on its interval. Recover the original units by

\[
N_i=\frac{\arctan h_i}{\pi\Delta},\qquad
ay_i=\frac{360}{\pi}\arctan p_i,\qquad
ax_i=\frac{180}{\pi}\arctan a_i,
\]

with beam angles 180*atan(b)/pi. These are coordinate changes, not known
calibrations, priors narrowed to simulation truth, or removed parameters.
All displayed prior endpoints are real algebraic numbers because their angles
are rational multiples of pi. Their exact representations can be used in real
algebraic algorithms; rounded decimal constants alone do not provide exactness.

The declared mathematical glass prior is exactly [13/10,9/5]. These endpoints
are not the exact binary64 rationals stored by `model.LO/HI`; reproducing the
literal floating-point prior requires substituting those rational endpoints.
The graph uses the exact decimal mathematical prior. This boundary distinction
and the separate timestamp distinction must remain explicit in any comparison
with archived numerical results.

## 2. Rotations become polynomial recurrences

Write the tilted-normal components at sample k as

\[
U_{ik}=a_i\cos(2\pi N_i k\Delta+\phi_i),\qquad
W_{ik}=a_i\sin(2\pi N_i k\Delta+\phi_i).
\]

The tangent half-angle identities give the exact polynomial equations

\[
(1+p_i^2)U_{i0}=a_i(1-p_i^2),\qquad
(1+p_i^2)W_{i0}=2a_ip_i,
\]
\[
(1+h_i^2)U_{i,k+1}=(1-h_i^2)U_{ik}-2h_iW_{ik},
\]
\[
(1+h_i^2)W_{i,k+1}=2h_iU_{ik}+(1-h_i^2)W_{ik}.
\]

**Lemma 1.** These equations determine exactly the sampled normal components
above for every allowed transformed physical vector.

**Proof.** The initial equations are the sine/cosine half-angle identities.
The next two apply rotation through 2*atan(h_i)=2*pi*N_i*Delta. Induction gives
every sample. Both cleared factors, 1+p_i^2 and 1+h_i^2, are positive, so the
equations neither lose solutions nor introduce a denominator branch. They also
imply U_ik^2+W_ik^2=a_i^2.

The displayed equations have degree at most three. Repeated speeds need no
special separation assumption, and zero wedge remains allowed. When a_i=0,
U_ik=W_ik=0 and the hidden speed/phase ambiguity is preserved correctly.

## 3. The optical trace also has polynomial graph equations

This construction follows the mathematical recurrence in
[fmodel.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/fmodel.py). It does not use the clipped branches
of a numerical candidate finder.

For each prism use R_i^2=1+a_i^2, R_i>0. For the x-axis exit face at time k use
(Q_ik^x)^2=1+W_ik^2, Q_ik^x>0, and define its sine and cosine by

\[
s^x_{ik}R_i=U_{ik},\qquad c^x_{ik}R_i=Q^x_{ik}.
\]

For y use separate auxiliaries (Q_ik^y)^2=1+U_ik^2, Q_ik^y>0,
s_ik^y*R_i=W_ik and c_ik^y*R_i=Q_ik^y. Only R_i is shared between axes.
The slope is U/Q^x on x, W/Q^y on y. Flat entry faces use s=0,c=1 and slope
zero. These relations reproduce the normalized face geometry because
U^2+W^2=a^2. The following single-axis equations use its corresponding Q,s,c.

Use (X,Z) for a unit incident ray direction and (P,H) for its position on one
axis. At the first entry plane, with beam tangent b, impose

\[
X=bZ,\quad X^2+Z^2=1,\quad Z>0,
\quad P=b_{\mathrm{pos}}+\mathrm{SRC}\,b,\quad H=\mathrm{SRC}.
\]

At an interface, introduce

\[
w=-cX-sZ,\quad v=n_r w,\quad \chi^2+v^2=1,\quad\chi>0,
\]
\[
X_{\mathrm{out}}=-cv-s\chi,\qquad
Z_{\mathrm{out}}=-sv+c\chi,\qquad Z_{\mathrm{out}}>0.
\]

Use n_r*n_i=1 at air-to-glass entry and n_r=n_i at exit. The strict condition
chi>0 chooses the positive transmitted square root and enforces a positive TIR
radicand. The output Z inequality preserves the current forward-ray branch.

For the next surface, let V/Q be its slope (V=U or W as appropriate; V=0,Q=1
for a flat face). With its base height H_base, impose

\[
P'=P+\lambda X_{\mathrm{out}},\quad
H'=H+\lambda Z_{\mathrm{out}},\quad
Q(H'-H_{\mathrm{base}})=VP',
\]
\[
QZ_{\mathrm{out}}-VX_{\mathrm{out}}\ne0.
\]

H_base uses the same fixed source distance, thicknesses, two gaps and final
workpiece distance as the model. The nonzero condition is exactly the nongrazing
intersection condition after multiplication by positive Q*Z_out. It makes the
intersection unique. Do not add lambda>0: the current mathematical branch does
not impose that additional condition on the signed propagation step.

Repeat these equations at each ordered interface, for each axis and time.
At the workpiece impose y_kr-eta<=P_kr<=y_kr+eta. Keeping every positive-root,
nonzero-denominator and forward-direction guard is essential. Squaring the
equations while dropping guards would produce extra, unphysical solutions.

**Proposition 2 (exact sampled algebraic representation).** On the stated
parameter priors and strictly admissible branch, the finite collection of these
polynomial equations and inequalities corresponds one-to-one to the physical
parameter vectors compatible with the observations, after projecting away the
auxiliary variables and applying the inverse coordinate map.

**Proof.** Lemma 1 supplies unique normal components. Positive square-root
guards supply unique face and transmitted-direction values. Initial direction
normalization is unique. Each interface preserves unit direction, as direct
substitution shows. The guarded intersection equation then has exactly one
solution. Induction over the interfaces reconstructs precisely the forward
trace. Conversely, a physical trace supplies every auxiliary value and satisfies
every equation. Observation inequalities are the original componentwise error
conditions. Physical prism order is preserved throughout.

This is a handwritten derivation reviewed independently for the rotation,
branch and coordinate logic; it is not a machine-checked equivalence or an
executed symbolic implementation. Auxiliary variable count grows with samples.
Further arithmetic-operation auxiliaries can make each polynomial degree at
most two, but trading degree for more variables does not establish low cost.

## 4. Native-unit accuracy is an algebraic question too

All transformed angular coordinates x above satisfy |x|<1 on the prior. Thus
1+xx'>0. For 0<=kappa<pi/2 within the possible angle-difference range,

\[
|\arctan x-\arctan x'|>\kappa
\iff (x-x')^2>\tan^2(\kappa)(1+xx')^2.
\]

For separation beyond twice a native tolerance tau, use kappa=2*pi*Delta*tau
for speed, kappa=pi*tau/180 for phase in degrees, and kappa=pi*tau/90 for wedge
or beam angles in degrees. If 2*tau is at least the coordinate's full allowed
width, its violation test is identically false. For the other seven coordinates
(glass, geometry and positions), the tests are ordinary polynomial differences.
For rational native tolerances these tangent constants are again algebraic.

**Corollary 3 (finite decision in principle).** With exact rational/algebraic
observations and allowances, rational native tolerances and the stated grid,
effective real quantifier elimination can decide:

- whether any admissible 18-parameter system fits the actual observation;
- whether two distinct physical parameter vectors fit it;
- whether a compatible pair differs by more than twice a native tolerance;
- whether there exists an estimate meeting specified strict or non-strict
  native tolerances for every compatible system.

**Reason.** Proposition 2 and the comparison formulas express each question by
a finite first-order formula involving polynomial equalities and inequalities
over real algebraic coefficients. Effective real quantifier elimination applies.
For the strict accuracy criterion, explicitly use

\[
\exists z\in B_{\mathrm{transformed}}\ \forall (x,\mathrm{aux}):\quad
\mathrm{Compatible}(x,\mathrm{aux};y,\eta)
\Longrightarrow \bigwedge_{j=1}^{18}|\theta_j(x)-\theta_j(z)|<\tau_j,
\]

replacing every displayed angular comparison by its polynomial form. Here
B_transformed is the transformed physical prior box. Clipping an estimate into
the native prior ranges cannot increase its distance to a permitted true
coordinate, so this restriction loses no unrestricted-output accuracy solution.
Requiring z itself to satisfy optical constraints is a separate, expressible
requirement. Establish nonemptiness first to avoid a vacuous accuracy claim.

Estimate-versus-truth comparisons use tau, rather than the pair separation
2*tau: their kappa values are pi*Delta*tau_N, pi*tau_phase/360, and
pi*tau_angle/180 respectively. For a strict comparison, a tolerance greater
than the full coordinate width makes it automatically true. At equality with
that width, retain the strict polynomial comparison; opposite endpoints can
still fail it.

Nonemptiness and absence of a pair separated by more than 2*tau imply an
unrestricted-output accuracy guarantee **<=tau**, by the coordinate-midpoint
theorem in [failure_geometry.tex](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/failure_geometry.tex). This does not replace
the archive's strict <tau convention. A universal strict guarantee must use
the corresponding quantified formula. Exact algebraic representations of
transformed estimates, followed by the stated inverse coordinate maps, may be
needed for boundary outputs. Native angles and speeds need not themselves be
algebraic; a rounded decimal estimate needs its own check.

This corollary needs no generic distinct-speed assumption, isolated-root
assumption or uniform positive margin away from the branch boundary. Strict
physical inequalities are themselves permitted. It gives finite decidability,
not a feasible runtime bound. It does not assert unique recovery in ambiguous
systems, assign causes to the old failure labels, or certify all archived data.

The algorithmic basis is established mathematics:
[Basu's author-hosted survey, Section 2.1](https://www.math.purdue.edu/~sbasu/raag_survey2011_final-sep4-2014.pdf)
and [Basu--Pollack--Roy's quantifier-elimination paper](https://doi.org/10.1145/235809.235813).
The Risley formulation and application above are our direct derivation, not a
theorem about this instrument contained in those references.

## 5. Timing and arithmetic are part of the theorem

The compact recurrence assumes exact t_k=k/20. Current fmodel creates binary64
timestamps with np.arange. Those are not automatically identical to the ideal
rational grid. Either use an explicitly justified timing-discrepancy allowance,
or represent the stored grid exactly. No discrepancy bound was computed here.

Every finite set of binary64 timestamps is rational and commensurate: write
t_k=m_k*delta for a common positive rational delta, then represent the rotor
powers by repeated-squaring polynomial graphs. Choose delta small enough that
N_max*delta<1/4 to preserve the simple pair-comparison branches. This extends
the decidability argument to the exact rational timestamps. The algebraic prior
constants may then have enormous degree and the base rotation may be very close
to identity; this is a formal extension, not a practical recommendation.

Likewise, a saved "noiseless" floating-point observation is not automatically
an exact value of the mathematical forward map. At eta=0 the system may be
inconsistent. The declared allowance must account for justified arithmetic,
timing and model discrepancies; it must not be silently enlarged to make an
algorithm succeed. Every uncertainty comparison uses the actual observation.

## 6. Which theories might make this practical?

### Sparse polynomial optimization: the first certificate route to study

Moment/sum-of-squares methods replace a polynomial optimization problem by a
sequence of convex semidefinite relaxations. Lasserre's theory supplies global
bounds with convergence under its assumptions. The sparse CS-TSSOS hierarchy
exploits which variables and monomials interact. Our time recurrence and optical
chain have an explicit decomposition in ALGEBRAIC_SPARSITY.md. Initial bounded
tests are recorded in DETERMINISTIC_GLOBAL_PROGRESS.md.
[Lasserre 2001](https://web.mit.edu/~a_a_a/Public/Publications/refs_for_seb_blog/Lasserre.pdf),
[CS-TSSOS](https://arxiv.org/abs/2005.02828).

For a compact formulation, one must establish bounds on auxiliary variables
and the required Archimedean property, not merely cite the bounded eighteen
physical priors. GLOBAL_OPTICAL_MARGINS.md now supplies finite Cartesian bounds
from this actual prior; the earlier generic warning about unbounded grazing
states does not apply here. Sparse convergence conditions and useful low
relaxation order still require care.
Finite convergence under standard optimality conditions is available in
[Nie's theorem](https://arxiv.org/abs/1206.0319); those conditions are not proved
for all our weak or coincident cases. An SDP solver's floating-point status
alone is not an exact certificate.

### Polynomial homotopy: a candidate engine for isolated solutions

Polynomial homotopy follows solution paths from a solvable system to the target
system. Certified tracking exists, with path regularity and conditioning
requirements. Full solution counts and singular or positive-dimensional
components remain separate obligations. [Beltran--Leykin](https://arxiv.org/abs/1105.5992).

Our observation equations are overdetermined. Certifying a square subset does
not certify the remaining equations. Duff--Hein--Sottile give certification
methods using extra global algebraic information; their theory identifies a
concrete obligation instead of allowing a small residual to substitute for
proof. [Primary paper](https://arxiv.org/abs/1812.02851).

### Structural identifiability: useful for explaining exceptional sets

Differential-algebraic theory reduces generic identifiability for rational ODE
models to finite algebraic questions. It could guide an analysis of which
physical combinations become hidden. Its generic, ideal continuous-output
results do not automatically apply to every finite noisy record or exceptional
collision. [Hong--Ovchinnikov--Pogudin--Yap](https://arxiv.org/abs/1801.08112).

Modern spectral and confluent-Prony theorems are useful for frequency proposals
and conditioning, but their finite-atom and amplitude assumptions do not give
a global inverse for the full nonlinear Snell model. The polynomial optical
formulation retains its harmonic interactions directly, without a spectral
truncation or a distinct-fundamental assumption.

## 7. Immediate mathematical deliverables

1. Expand the handwritten graph formulation into a fully indexed specification
   matched to every branch and sample-time convention in fmodel; establish the
   exact equivalence and native-coordinate tests in a reviewable proof.
2. Analyze the sparse dependency graph and algebraic degree before choosing a
   computational engine. Determine whether useful global certificates need
   manageable blocks and low degree. Low degree alone is insufficient.
3. Use the existing weak-prism and collision examples as logical tests of the
   theorem: their allowed branches and known ambiguity mechanisms must survive
   the representation. A theorem that discards them would not meet the task.
4. Derive an all-solution or global-exclusion certificate under stated practical
   conditions. Preserve the exact decision theorem as the completeness basis,
   and distinguish it from any unproved speed claim.

This search provides a substantially stronger theoretical direction than
adding numerical restarts. It does not show that a generic algebraic package
will process the archived tail quickly. All eighteen unknowns remain in scope,
and all numerical reruns remain stopped.
