> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_SHARED_ENERGY_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the shared-energy graph

Date: 2026-09-27. Audited module:
`risley_lattice/optical_shared_energy_graph_2026_09_27.py`, including its
source-checking dependency `optical_shared_cut_2026_09_27.py`.

Verdict: the added direction-energy definitions, pointwise envelopes, and
ordered cross-sample inequalities are necessary on the checked transmitted
source graph. Their signs are correct. Exact source reconstruction and full
cell containment protect the local auxiliary bounds. All eighteen original
unknown coordinates, prior descriptors, equations, and guards remain.

## Independent pointwise derivation

Write `R²=Q²+V²=1+a²`, `D=QB−Vx`, and `E=Qt−Vu` for one axis.
The source checker verifies the positive roots, `D>0`, `E>=0`,
`B²+x²=n²`, `u²+t²=1`, and `Q(u−x)=V(B−t)`.
The Lagrange identities give

```
D²+(Qx+VB)² = R² n²,
E²+(Qu+Vt)² = R²,
Qu+Vt = Qx+VB.
```

Consequently `D<=nR`, `E<=R`, and
`D²−E²=R²(n²−1)>0`. Thus `D>E` and

```
D−E = R²(n²−1)/(D+E) >= R(n−1),
(D−E)² <= D²−E² = R²(n²−1).
```

The checked gain identity and direction equation yield
`u−x=V(D−E)/R²`. The two axes share `R²=1+a²` and their primary
rotor coordinates obey `V_x²+V_y²=a²`. Squaring and adding therefore proves

```
(n−1)² a²/(1+a²) <= e <= (n²−1) a²/(1+a²),
e=(u_x−x_x)²+(u_y−x_y)².
```

No division by wedge amplitude, an energy, a rotor coordinate, or a speed
appears. At `a=0`, both direction differences and the energy vanish. At the
critical exit closure `E=0`, the upper gain inequality becomes an equality;
the argument remains valid. This says nothing about existence of a complete
optical state on any supplied zero or critical cell.

## Cross-sample sign

For two samples of the same physical prism, let

```
L_l=e_l(1+a²)−a²(kappa−2n+2),
U_k=a² kappa−e_k(1+a²),
M_kl=(n+1)e_l−(n−1)e_k.
```

The independently expanded identity is

```
(1+a²)M_kl=(n+1)L_l+(n−1)U_k+2a²(kappa−n²+1).
```

The last term vanishes on the retained material equation. Both remaining
multipliers are positive because `n>1`, and `1+a²>0`. Hence `M_kl>=0`.
Reversing the ordered pair gives the other necessary inequality. Energies
are not asserted equal. The output inequality is quadratic despite the
higher-degree expression used to certify it.

## Scope and integrity

The builder checks the actual source polynomials and lower root bounds for
every selected physical prism and sample, then preserves the complete source
graph. The certificate fingerprints original names, physical order, sample
metadata, output mapping, rational bounds, prior descriptors, and all source
equations and inequalities. Verification rebuilds the actual extension; a
self-consistent forged hash of altered constraints is insufficient.

The energy intervals are derived from full source-cell direction intervals.
They remain valid on contained children. Although the algebraic inequalities
are pointwise global, these interval bounds may not be reused on a larger
CID hull. The attachment routine checks containment of every original
coordinate, including unrelated hardware, rather than silently widening the
source. A singleton child is allowed and still carries every coordinate.

The original graph's native stored-binary glass endpoints and exact angular
prior descriptors are preserved. The theorem itself requires only `n>1`
and the checked identities; it does not substitute an exact-decimal glass
box, freeze glass, narrow wedge signs, or require separated speeds. The
builder preserves the supplied graph's semantics rather than independently
certifying that an arbitrary caller-supplied source is the stock builder.
Externally held constraints must still accompany the graph.

Fingerprints bind the logical polynomial graph, not numerical diagnostic
operation objects. This is sufficient for the polynomial contractor and LP
interfaces reviewed here; it is not a certificate of a mutated numerical
witness evaluator. Default replay resource caps may conservatively reject a
certificate created under unusually large custom caps.

## Executed control and limits

`experiments/optical_shared_energy_independent_audit_2026_09_27.py` checks
free polynomial identities, all required source polynomials for one paired
axis port, each root/branch sign, all three physical prism positions, original
priors and constraints, zero and critical source cells, source containment
for all eighteen hardware coordinates plus direction coordinates, singleton
children, malformed certificates, resource limits, and self-consistent
corruption of definitions, pair signs, bounds, guards, priors, and outputs.
The exact check count and source hashes are recorded in
`experiments/results/constructive_turbo_2026_09_27/optical_shared_energy_independent_audit.json`.

All controls use free algebra or symbolic graph construction. There are no
optical observations, instantiated optical trajectories, optical forward
calls, optical graph contractions, or inverse trials. Necessary cuts and
their source validation do not prove full-system feasibility, uniqueness,
global inverse contraction, or a bounded inverse-search completion theorem.
