> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXPLICIT_POLYNOMIAL_PREDICATE.md)

# The constructed polynomial predicate for three-prism optics

September 16, 2026. This note records a completed symbolic construction and an
independent read-only audit. No optical forward evaluation, inverse optimizer,
archived-case evaluation or new recovery test was used.

The artifact is a reusable, radical-free polynomial **sign circuit** for one
axis and one observation threshold. Four finite substitutions give a complete
two-axis observation band. This is an explicit description of the sampled
forward relation; it is not yet an inverse solver or a computed classification
of observation space.

The full18 substitution has also been materialized for one symbolic sample at
k=1, including all four observation constraints and the exact original prior.
That artifact demonstrates the complete binding without supplying any physical
parameter or observed coordinate value.

## 1. What the template represents

The instantaneous input variables are

\[
 (V_1,W_1,n_1,V_2,W_2,n_2,V_3,W_3,n_3,
                  d_W,\mathrm{gap},b,s,q).
\]

Here b is a beam tangent, s is the beam source position and q is an observation
threshold. All three prisms remain ordered and unknown. V and W are the two
instantaneous rotor components; the full physical parameterization is
substituted later.

[exact_optical_axis.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_optical_axis.py) implements the
nine-radical homogeneous recurrence proved in
[EXPLICIT_OPTICAL_RELATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXPLICIT_OPTICAL_RELATION.md). It gives expressions
T and L such that the axis output is T/L. Its domain predicate G consists of:

- positive n_i;
- strictly positive radicands for Q_i, B_i and E_i, in their triangular order;
- strictly positive outgoing vertical components Z_i;
- nonzero tilted-intersection denominators D_i;
- nonzero final output denominator L.

There are nineteen listed physical guards. Some are logically redundant on
the original prior, but retaining them records the branch convention. No
positive path-length condition has been introduced. Signed, nonzero D_i are
allowed in this general instantaneous template.

The extra comparison expression is

\[
                      C_q=(T-qL)L.                         \tag{1}
\]

**Threshold proposition.** On G,

\[
                \operatorname{sign}C_q
                  =\operatorname{sign}(T/L-q).             \tag{2}
\]

**Proof.** C_q=(T/L-q)L^2 and L^2>0. In particular, (2) is valid for either
denominator sign. The homogeneous transfer includes the necessary factor
r_i=1+V_i^2+W_i^2:

\[
 P_{\rm next}=
 \frac{r_iE_i(B_iP+3X_{i-1})+G_iX_iD_i}{Z_iD_i}.
\]

Thus the source and geometry dependence in T/L is the one derived from the
strict mathematical model in [fmodel.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/fmodel.py).

## 2. Why the exported circuit is quantifier-free

The construction in
[exact_optical_predicate.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_optical_predicate.py)
eliminates a positive root successively from an expression A+B sqrt(R).
For R>0, write a=sign(A), b=sign(B) and c=sign(A^2-B^2R). Then

\[
 \operatorname{sign}(A+B\sqrt R)=
 \begin{cases}
 b,&a=0,\\
 a,&b=0\text{ or }a=b,\\
 ac,&\text{otherwise}.
 \end{cases}                                               \tag{3}
\]

The last branch has nonzero, opposite a and b. It compares their magnitudes
without forgetting their signs; c=0 correctly represents exact cancellation.
Repeated use of (3), starting at the highest remaining root, ends at signs of
root-free polynomials. The radicand guards remain conjoined. Their triangular
order ensures that the first invalid radicand cannot be rescued by simplifying
expressions involving a later root.

All exported arithmetic nodes are rational constants, variables, sums or
products with nonnegative integer powers. Sign nodes implement a finite
three-valued truth table. Replacing each sign node by that truth table gives
a finite Boolean formula in polynomial comparisons. The shared circuit avoids
duplicating these expressions. Its references name expressions, not additional
quantified real unknowns.

This is not a dense expansion of every polynomial or a CAD decomposition.
Independent inspection of the saved artifact checked that every referenced
polynomial expression is root-free, its coefficients are exact rationals and
its references are topologically ordered. Source review and exact algebraic
identity controls support the model mapping. These checks are not a proof-
assistant verification of the entire compiler.

## 3. Four substitutions give the complete observation band

Let \(\sigma_x(q)\) and \(\sigma_y(q)\) denote the template comparison sign
with these substitutions:

- x axis: \(V_i=U_i\), \(W_i=W_i\), \(b=b_x\), \(s=s_x\);
- y axis: \(V_i=W_i\), \(W_i=U_i\), \(b=b_y\), \(s=s_y\).

The two uses share the same indices n_i, gap and d_W. Let G_x and G_y be the
corresponding physical predicates. For finite real observations y_x,y_y and
allowance eta, define

\[
\begin{split}
\Psi={}&(\eta\ge0)\land G_x\land G_y\\
&\land\bigl[\sigma_x(y_x-\eta)\in\{0,1\}\bigr]
 \land\bigl[\sigma_x(y_x+\eta)\in\{-1,0\}\bigr]\\
&\land\bigl[\sigma_y(y_y-\eta)\in\{0,1\}\bigr]
 \land\bigl[\sigma_y(y_y+\eta)\in\{-1,0\}\bigr].        \tag{4}
\end{split}
\]

**Composition theorem.** After conjoining the exact original prior and the
full18 rotor substitution, (4) is equivalent to strict samplewise physical
admissibility and

\[
          |F_x-y_x|\le\eta,\qquad |F_y-y_y|\le\eta.
\]

**Proof.** The recurrence and guards give exactly the unique selected physical
trace on each axis. Equation (2) converts each of the four comparisons into its
respective lower or upper observation inequality. Physical guards are independent
of q, so they need be conjoined only once per axis. Conversely, a strictly
admissible trace inside the observation band satisfies the same four signs and
all guards. This also covers eta=0 and exact equality at either band endpoint.

**Artifact interface requirement.** The saved template includes a
`threshold-comparison` entry accepting all three signs. That entry exposes the
comparison without choosing a threshold direction. A consumer must constrain
`comparison_sign_node` to the lower or upper allowed signs specified in (4)
and `full_record_template_contract()`. Conjoining the exported template guards
alone does not impose an observation band.

No physical unknown is supplied by these substitutions. In particular, beam
coordinates, glass, geometry, source positions and all rotor parameters remain
unknown. The observed threshold and allowance are inputs to the inverse problem.

## 4. Binding the eighteen physical coordinates

For the exact uniform grid t_k=k Delta, put

\[
 U_{ik}+iW_{ik}=
 \frac{a_i(1+ip_i)^2(1+ih_i)^{2k}}{D_{ik}},
 \qquad D_{ik}=(1+p_i^2)(1+h_i^2)^k>0.                    \tag{5}
\]

Here h_i=tan(pi N_i Delta), p_i=tan(phi_i/2), and a_i is the wedge tangent.
The remaining unknowns are n_1,n_2,n_3,d_W,gap,b_x,b_y,s_x,s_y: eighteen in all.
Use the exact transformed prior from
[exact_prior.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_prior.py), including its default
original-binary64 glass endpoints. No square-root unknowns or internal ray
positions remain. Zero wedges, zero speeds and collisions are retained because
(5) divides by none of them.

There is also an explicit conservative degree bound. Let d=17,408 be the
reported upper bound for an instantaneous polynomial atom. A rotor numerator
in (5) has degree at most 2k+3 and D_ik has degree 2k+2. Multiply the substituted
atom by the positive polynomial \(\prod_{i=1}^3D_{ik}^d\). For a monomial
containing e_i rotor factors from prism i and s other variable factors, its
resulting degree is at most

\[
 \sum_i[e_i(2k+3)+(d-e_i)(2k+2)]+s
       =3d(2k+2)+\sum_i e_i+s\le d(6k+7).                \tag{6}
\]

The final inequality uses the original total-degree bound. All inequality signs
are preserved because the multiplier is positive. For m consecutive samples
starting at k=0, (6) gives the upper bound d(6m+1). It is deliberately loose;
it is neither a measured expanded degree nor a practical complexity estimate.
The binding API accepts any finite list of distinct nonnegative sample indices.
For a general list the degree bound depends on its largest index k_max, not
only its length. Linear degree growth in the number of samples requires
consecutive indices or another bound k_max=O(m).
The fixed-dimensional decision theorem and its input qualifications are in
[UNIVERSAL_FULL18_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/UNIVERSAL_FULL18_THEORY.md).

## 5. Saved construction and independent audit

The successful construction is recorded in
[axis_construction.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/axis_construction.json),
with the actual predicate in
optical_axis.polynomial.json.gz (outside the public snapshot).
The reusable template has:

- 119,105 reachable arithmetic nodes;
- 16,850 reachable sign nodes;
- 11,197 polynomial atoms;
- polynomial degree upper bound 17,408;
- 20 exported entries: nineteen physical guards and the comparison output;
- 1,186,530 compressed bytes.

The complete saved construction took 13.328 seconds. It created 321,614
arithmetic nodes and 16,852 sign nodes internally; the exported artifact keeps
only the reachable nodes. The artifact SHA-256 is
`834447c6d223aeff706dddb74db42c2a49be3b2a6f77436fff3c87e6bd54597c`.

[exact_optical_axis_audit.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/exact_optical_axis_audit.json)
independently verifies that hash, source hashes, node counts, dependency order,
root-free arithmetic, the syntactic degree bound, exact coefficients, guard
list, and threshold independence of the physical guards. It reads the saved
DAG without recompiling or evaluating an optical point. The earlier
[identity report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/exact_optical_identity_check.json)
records twelve exact free-polynomial checks of the recurrence and transfer.

The first construction attempt is preserved separately in
[construction.json](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/construction.json).
It tried the full two-axis squared observation bands directly and reached its
500,000 arithmetic-node cap at the x observation band. Its partial output is not
a complete predicate. Reusing a single threshold template produced the complete
relation above without increasing that cap.

## 6. Materialized full18 binding for a symbolic sample

[exact_rotor_binding.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/exact_rotor_binding.py) substitutes
(5) directly into each polynomial leaf. It represents every intermediate
substitution as a polynomial numerator and three denominator exponents:

\[
              f\longmapsto\bigl(N_f,(e_1,e_2,e_3)\bigr),
              \qquad f=\frac{N_f}{\prod_iD_{ik}^{e_i}}.
\]

Products add exponents; sums take their componentwise maximum and multiply
each numerator by the missing positive factors. Induction over the arithmetic
DAG proves this invariant. Since all D_ik>0, replacing each leaf sign by the
sign of N_f preserves the entire Boolean predicate. The binding leaves no
field division or internal ray unknown.

The completed [full18 binding report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/full18_binding.json)
and saved artifact (outside the public snapshot)
use k=1 and exact Delta=1/20. Their free symbols are the eighteen transformed
physical coordinates, y_x_1, y_y_1 and eta. The coordinate prior is included as
explicit additional comparisons with exact real-algebraic endpoints. Consumers
must conjoin those comparisons, as specified by `coordinate_prior_semantics`.
The four observation sign constraints are already present in the artifact's
conjunction; the template placeholder described above has been replaced.

This full18 artifact has:

- 426,042 reachable arithmetic nodes;
- 64,156 reachable sign nodes;
- 42,541 polynomial atoms;
- 43 conjunction entries: eta>=0, 38 physical guard entries and four band bounds;
- polynomial degree upper bound 60,416;
- zero radical nodes, field divisions or internal ray variables;
- 4,191,046 compressed bytes.

Construction took 12.125 seconds. The SHA-256 is
`d477e6009c11e30d536c418708fb006356d06d3a472e40141f901c3ff3697210`.

[exact_rotor_binding_audit.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/exact_rotor_binding_audit.py)
reads the saved output without rerunning the binder. Its
[audit record](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/exact_rotor_binding_audit.json)
checks the artifact, input and source hashes, exact embedded original prior,
all eighteen parameter names, polynomial-only arithmetic, exact coefficients,
topological dependencies, node counts, syntactic degree bound, eta constraint
and all four signed observation constraints. It independently expands only
the three small saved denominator expressions, verifying exactly
D_i=(1+p_i^2)(1+h_i^2)>0. Source review checks the numerator substitution and
denominator-exponent invariant; the audit does not independently replay every
large substituted expression.

Independent [rotor and substitution controls](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/universal_symbolic_2026_09_16/exact_rotor_binding_check.json)
also passed. Sparse free-polynomial expansion verifies the rotor numerator,
denominator and norm identities at k=0,1,2,7. Seventy-two exact rational
comparisons check synthetic denominator substitution, including constant terms,
mixed denominator exponents, negative coefficients and exact zeros. Seventeen
invalid index/exponent inputs are rejected. These controls do not load or
evaluate the optical template and do not constitute an inverse experiment.

A single symbolic sample demonstrates integration of the complete relation.
It is not evidence that one observed point determines eighteen parameters.
No observation data or physical parameter values were supplied, and no inverse
decision was attempted.

## 7. What has and has not been established

The fixed-chain elimination target now has an explicit saved polynomial-sign
template, a complete finite composition rule, and a saved materialization for
one symbolic sample using all eighteen physical unknowns. Exact coordinate
priors and uniform-grid rotor identities complete the sampled relation.

No CAD decision, observation-space partition, compatible inverse estimate or
global uniqueness result has been computed by this construction. No archived
failure is resolved by constructing the relation alone. Large polynomial degree
and Boolean complexity remain relevant to the next elimination step. Exact
uniform timestamps and the strict mathematical forward model remain the input
contract; canonical-core floating clamps, observation discrepancies and
between-sample physical behavior require their separately stated treatment.
