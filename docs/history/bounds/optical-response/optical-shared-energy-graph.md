> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_SHARED_ENERGY_GRAPH_2026_09_27.md)

# A quadratic shared-energy extension of the optical graph

Date: 2026-09-27. Module:
`risley_lattice/optical_shared_energy_graph_2026_09_27.py`.
The original interval-cut kernel is unchanged.

This extension retains paired-axis deflection energies as variables in the
actual symbolic optical graph. It couples every selected sample's direction
changes to the same unknown glass and wedge, then couples different sample
energies directly without replacing them by interval endpoints. Every source
constraint and all eighteen physical unknowns remain. It is a necessary
quadratic extension, not a physical-existence or inverse-convergence result.

## Exact inequalities with variable energies

The all-domain proof in `OPTICAL_SHARED_CUT_2026_09_27.md` establishes, for
each physical prism and each sample,

```
(n-1)^2*a2/(1+a2) <= e_k <= (n^2-1)*a2/(1+a2),
e_k = (u_x,k-x_x,k)^2+(u_y,k-x_y,k)^2.
```

Here `n>1`, `a2=a^2>=0`, `kappa=n^2-1`, and incoming and outgoing directions
are those of the two canonical axiswise blocks. The theorem uses the exact
graph identities and transmitted root branches `D>0,E>=0`; no angular
linearization, optical evaluations or observed values occur.

Introduce **one** energy auxiliary per selected prism/sample by its quadratic
definition. The two envelope inequalities are also quadratic:

```
Lower_k = e_k*(1+a2)-a2*(kappa-2*n+2) >= 0,
Upper_k = a2*kappa-e_k*(1+a2) >= 0.
```

For any two selected samples k,l of this same physical prism add

```
M_kl = (n+1)*e_l-(n-1)*e_k >= 0.
```

The exact polynomial identity is

```
(1+a2)*M_kl
 = (n+1)*Lower_l + (n-1)*Upper_k
   + 2*a2*(kappa-n^2+1).
```

On the checked material equation, the last term vanishes. The two remaining
multipliers are positive and `1+a2>0`, proving the inequality. The returned
constraint has degree two even though its identity certificate includes
higher-degree products. Both ordered pairs may be selected; their energies
are not asserted equal. The construction never divides by an energy, wedge,
normal coordinate or speed.

At zero wedge all energies vanish and all these inequalities hold for every
retained glass/speed/phase value. Coincident speeds and closed critical exit
branches are retained. The graph's native bounds, exact transformed prior
descriptors, stored-binary glass endpoints and ideal rational sample grid
keep their existing semantics; this construction does not silently replace
them by decimal or floating approximations.

## Why retaining energies matters

Consider free algebraic energy symbols with intervals
`e_l in [1/100,1/10]`, `e_k in [7/100,7/10]`. The previous endpoint cut uses
`L=7/100,U=1/10`, so it is `(3n+17)/100>=0`, which adds no restriction for
`n>1`. If other constraints establish the relation `e_k=7e_l`, the new
variable-energy inequality instead becomes `(8-6n)e_l>=0`, yielding
`n<=4/3` because `e_l>0`.

This implication is verified as a polynomial identity without freezing either
energy or instantiating an optical trace. It explains a concrete correlation
lost by endpoint cuts and retained by the new graph extension. No claim is
made that this particular ratio or these intervals are physically attained,
or that a chosen finite LP relaxation automatically derives the full bound.

## Source binding and interface

```
build_shared_energy_graph(
    graph, bounds=None,
    ports=((prism_index,sample_index), ...),
    pairs=((prism_index,k,l), ...),
    max_ports=96, max_pairs=512, max_rational_bits=16384)
```

Indices refer to physical prism order. Both energy ports must appear before
selecting their ordered pair. The construction calls the independently
audited `shared_optical_energy_cuts` source checker, requiring the actual
paired-axis rotation, refraction, energy and gain identities and their root
bounds. It uses only that checker's exact interval energy enclosure as each
new auxiliary's whole-cell outer bound. It does not add the earlier endpoint
cuts automatically.

`verify_shared_energy_graph(graph,bounds,certificate)` reconstructs the
actual rows and bounds from the source graph and cell and compares complete
fingerprints. It does not trust explanatory proof metadata.
`energy_graph_for_cell(graph,bounds,certificate)` attaches a verified extension
only to the same source cell or a coordinatewise contained child. A broader
cell must rebuild its auxiliary bounds; global validity of the algebraic
inequalities does not make narrowed auxiliary bounds globally valid.

Caps preserve an unresolved result rather than reporting emptiness. The
default replay bit cap can conservatively reject unusually large custom-cap
certificates; it cannot strengthen an unproved bound. Every original equation,
guard, prior and variable remains present. Constraints held outside the source
graph must still accompany the extended contractor. In particular, observed
data constrain exact model-output variables through their deterministic
allowances; no measured value is substituted into these exact identities.

## Executed controls and limits

`experiments/optical_shared_energy_graph_2026_09_27_control.py` passes 59
checks. Its report is
`experiments/results/constructive_turbo_2026_09_27/optical_shared_energy_graph_2026_09_27.json`.
Three physical prisms, three symbolic samples and eighteen ordered sample
pairs add nine variables, nine equalities, and thirty-six inequalities.
Controls check every paired-axis definition, every cross-sample identity,
source and native-coordinate retention, local source/child bounds, zero-wedge
algebra, malformed ports, finite-budget fallback, and corrupt source,
definition, envelope, pair, interval, prior and native-bound rejection.

No observations, physical states, optical graph contraction or forward calls
were used. This extension is compatible with the new output geometry bridge
and exact verified LP layer, but no contraction effectiveness on the full
optical system is claimed. The missing theorem is still that these retained
shared relations, with observed-output constraints and bounded refinement,
confine every compatible full-system cell sufficiently to complete a native
inverse certificate. Necessary cuts alone do not establish that conclusion.
