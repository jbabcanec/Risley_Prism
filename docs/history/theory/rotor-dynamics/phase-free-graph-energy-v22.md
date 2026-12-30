> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PHASE_FREE_GRAPH_ENERGY_V22_2026_09_27.md)

# Paired-axis graph energy and collective rotor confinement

This v22 result removes unknown phases from a finite-row necessary bound
and uses the original shared RMS error only once. It instantiates no optical
observations and evaluates no optical or rotor expression. The generic
certificate does not authenticate its optical hypotheses.

The September 17 `ATTACK_OBSERVATION_SEPARATORS` already proves simultaneous
return exclusions, collective speed/wedge bounds and a three-variable LP.
The September 18 T5 ordering verdict identifies synchronized mixed-sign
blind families and proposes quantitative differences. The v11 finite-lag
cones retain a shared response factor; v16/v20/v21 retain shared original
noise in row combinations. None of those generic ideas is claimed new here.
The new composition is the exact paired X/Y circular identity, graph energy
with one original noise operator, and the newly proved global half-margin
pair estimate. Its sufficient near-return exclusion needs no phase search
or frequency separation. It is not complete confinement of ordinary speeds.

## 1. Physical pair premise and phase elimination

Both endpoints of each used edge, on both axes, must have the original
three half-margin exits. The new v22 clipped effective-sine path and native
half-margin derivative bounds give

\[
 |F_{l,a}-F_{k,a}|\le
 d\sum_{j=1}^3 C_j |A_j|\,|u_{l,a,j}-u_{k,a,j}|,
 \qquad C=(57/2,18,6).                                      \tag{1}
\]

Here \(A_j=\sin(ax_j)\), \(u_{k,x,j}=\cos\gamma_{kj}\),
\(u_{k,y,j}=\sin\gamma_{kj}\), and
\(\gamma_{kj}=2\pi N_jt_k+\varphi_j\). All other coordinates, including
the same unknown distance, gap, source, beam and glass, stay shared. The
connecting path is an effective-sine path, not a physical time trajectory;
no half-margin statement at unobserved times is needed.

One can instead use the frozen v21 local-tube pair bound. With endpoint
ratio \(|F|\le\rho d\), its constants are \(B+\rho A\), provided
each relevant effective-sine segment is admitted. A sufficient condition
uniform in every unknown phase is

\[
 2\sum_j W_j\bar a_j q_{ej}\le5/32,
 \quad W=(15/4,25/12,19/10),                                \tag{2}
\]

where \(q_{ej}\ge|\sin(\pi N_j(t_l-t_k))|\) and
\(|A_j|\le\bar a_j\). This local option remains separate. The global
half-margin version of (1) does not need (2).

The exact identity

\[
 (\Delta\cos\gamma_j)^2+(\Delta\sin\gamma_j)^2
 =4\sin^2(\pi N_j(t_l-t_k))                               \tag{3}
\]

removes \(\varphi_j\) entirely. No equal X/Y optical derivatives are
assumed: (1) bounds their two magnitudes separately before applying (3).
In particular this does not replace two separate axes by a radial optical
model. Zero wedges, zero speeds, collisions, integer returns and aliases
remain included.

The two physical proof sources are
`GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md` and
`HALF_MARGIN_RESPONSE_V22_2026_09_27.md`; the latter provides the original
unflattened derivatives `(18,11,6)` before the path converts them to (1).

## 2. One graph, common products, one error record

Let a finite undirected weighted graph select original sample pairs, with
positive rational edge weights \(w_e\). Orient its incidence matrix \(D\)
arbitrarily, put \(L=D^TWD\), and choose a proved
\(\Lambda\ge\lambda_{\max}(L)\). Unselected original rows are zero
columns of \(D\). Write \(r_j=d|A_j|\). From Minkowski and (1)--(3),

\[
 \|W^{1/2}DF\|_F
 \le2\sum_j C_jr_j
       \sqrt{\sum_e w_e\sin^2(\pi N_j\tau_e)}.             \tag{4}
\]

This uses one common product vector, not separately optimized products at
each edge. With original \(N\) samples and deterministic per-axis RMS
allowances \(\eta_x,\eta_y\),

\[
 \|W^{1/2}DE\|_F^2
 \le N\Lambda(\eta_x^2+\eta_y^2)=Q.                       \tag{5}
\]

Consequently every compatible system satisfies

\[
 \boxed{\quad
 \sqrt{\sum_e w_e\|Y_l-Y_k\|_2^2}
 \le2\sum_j C_jr_j\sqrt{\sum_e w_e q_{ej}^2}+\sqrt Q.
 \quad}                                                     \tag{6}
\]

The graph uses the original sample identities and original \(N\), even
when few rows are selected. The separate axis bounds are pooled in (5)
conservatively; no new independent noise is assigned to an edge. More exact
dual treatment of those two balls can improve this bound. The Euclidean
sum is deterministic, not a statistical independence assertion.

Over a declared common-distance/product domain

\[
 d_-\le d\le d_+,\qquad a_{j,-}d\le r_j\le a_{j,+}d,
 \qquad d_->0,                                               \tag{7}
\]

the right-side physical term is linear in \((d,r)\) once the return
caps are fixed. Its maximum is at the same sixteen distance/amplitude
vertices already proved in v19/v20. Positivity can make the upper vertex
decisive, but the implementation reuses the exact full vertex support.
The support witnesses are outer-relaxation vertices, not optical states.
The certificate also exposes the three moment coefficients, so (6) can be
kept as a necessary constraint on the shared products instead of immediately
maximizing them. No implemented product contractor is newly claimed here.

## 3. Matching specialization and explicit simultaneous-return bands

For \(m\) disjoint pairs of a common lag, with unit weights, \(\Lambda=2\).
The common return cap \(q_j\) gives the exact-radical inequality

\[
 \sqrt{\frac1m\sum_{e=1}^m\|Y_l-Y_k\|_2^2}
 \le2\sum_jC_jr_jq_j+
       \sqrt{\frac{2N}{m}(\eta_x^2+\eta_y^2)}.             \tag{8}
\]

For the original 200 grid samples, 100 disjoint pairs yield noise at most
\(2\sqrt{\eta_x^2+\eta_y^2}\). This is not 100 independent copies
of a pointwise error allowance. Equal lag 100 sample steps, for example,
has exactly such a matching; no numerical rotor evaluation is involved.

Suppose the selected endpoints have been qualified and their paired RMS
increment in (8) is at least one model position unit. Keep the full native
distance upper bound 200 and the conservative fifteen-degree sine cap
13/50. Under the global constants in (1), \(\sum_jC_j=105/2\).
Every simultaneous-return band

\[
 |N_j\tau-z_j|\le1/20000\quad(j=1,2,3),\qquad z_j\in\mathbb Z
                                                                  \tag{9}
\]

has \(q_j\le(22/7)/20000\). Thus its physical term in (8) is at most
\(429/500=0.858\). If each axis RMS allowance is at most \(10^{-5}\),
the noise term is less than \(3/100000\), and (9) is excluded uniformly
over every phase and all retained hardware. These are scalar conditional
thresholds on data, not observations generated or inspected in this work.

For lag five seconds the individual speed-band radius in (9) is \(10^{-5}\)
Hz. This is a thin return-neighborhood result. It neither localizes every
ordinary speed nor licenses removal of the complementary lattice regions.
Multiple lags give intersecting necessary conditions on the SAME speeds
and products. A zero wedge contributes zero, and no bound on its individual
speed follows. Constant or sufficiently small-motion records need not exclude
any such family. The exact ambiguity and cancellation families in the
earlier notes remain obstacles to a uniform positive inverse modulus.

## 4. What is stronger than scalar flows, and what is not

The paired-circle relaxation has information absent from independent scalar
component boxes. In an unrelated generic one-edge model with paired radius
one and zero noise, the increment \((3/4,3/4)\) lies in both component
intervals \([-1,1]\), but its squared length is \(9/8>1\). Thus every
linear separating functional of that component box must retain it, whereas
the paired energy test excludes it. No optical realizability of this
generic fixture is claimed.

This does not show that (6) dominates every possible row dual. Full convex
feasibility with the stronger per-edge circular constraints and the original
two error balls has all its separating linear functionals; it can outperform
the single graph-energy relaxation. Even without noise, edge radii one and
increments of lengths \(6/5,0\) fail the first disk while their aggregate
energy remains below two. The advantage here is retaining circular X/Y
correlation while eliminating phases cheaply, not a new completeness theorem
for optical data or for that convex feasibility problem.

## 5. Exact implementation and scope

`phase_free_graph_energy_v22_2026_09_27.py` accepts paired generic data rows,
their original sample IDs, a weighted graph, original sample count, separate
RMS allowances, declared response constants, return caps and common products.
`pair_bound_mode='local_tube'` verifies (2). The mode `'global_half'` removes
that test but explicitly requires independently proved half margins at both
axes of every endpoint and the global pair theorem. All physical, endpoint
qualification and return-cap provenance flags remain false in this kernel.

A supplied rational \(\Lambda\) is checked by an exact Schur/zero-pivot PSD
test on \(\Lambda I-L\); the default is twice maximum weighted degree.
Identical return-cap vectors use their common square root exactly. Other
graphs round three moment roots outward and use the exact common-product
support. If the data energy is \(E\), physical squared upper bound is
\(P\), and noise squared upper is \(Q\), the strict exclusion is checked
without floating arithmetic by

\[
 E-P-Q>0,\qquad(E-P-Q)^2>4PQ.                              \tag{10}
\]

Equality always survives. Invalid declarations are rejected; missing tube
guards, size/arithmetic caps and unproved spectral bounds remain unresolved.
Fresh replay binds the actual rows, axes, graph, count, constants, product
domain, resource settings and source tag, with typed canonical comparison.
Resource caps govern the accepted algebra, not all parsing allocations.

No physical source wrapper is implemented in this module. The separate
`global_half_row_transport_v22_2026_09_27.py` provides a source compiler and
future numerical adapter binding the original time grid, actual return
expressions, selected-row half-margin gates and the pair theorem. Its
numerical optical API remains unexecuted; symbolic compilation is not an
observed-data exclusion. Independent
return-cap inequalities cannot be called a recovered frequency catalog.
No numerical optical exclusion, reconstruction, all18 accuracy or useful
global covering runtime is asserted.
