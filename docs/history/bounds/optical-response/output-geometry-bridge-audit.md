> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_GEOMETRY_BRIDGE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the output geometry bridge

Date: 2026-09-27. Reviewed source:
`risley_lattice/output_geometry_bridge_2026_09_27.py`, SHA256
`9456060211c8361b484db4b62fc7c8738aee944576641e95e81c8ecb03330567`.

Verdict: the extension is a sound necessary consequence of the supplied exact
output equations on its declared source cell. No mathematical or certificate
binding defect was found. This verdict does not establish physical feasibility,
useful native-prior contraction, or reconstruction of the full unknown system.

The within-axis minors cancel exactly the common `source+6*beam` coefficient.
They do not cancel two unrelated axis sources. The output-port checker binds
the actual polynomial, variable names, output indices, source coordinates,
beam coordinates, distance and gap before introducing the pair relations.
The cross-pair minors and consistency equations are exact ideal-membership
identities, retaining unknown coefficients and shared geometry. Upstream
physics remains the source graph's obligation; the extension does not certify
the semantics of uninspected equations.

The geometry cone is sign independent: on `N=d*Delta`, it equals
`Delta^2*(d-lo)*(hi-d)`. The exact residual identity in the author note is
correct. At zero determinant, the exact equality still requires `N=0`;
no division, rank assumption or branch deletion occurs. At a singleton
geometry interval, the cone is minus the square of its exact relation.
The original output and pair equations remain available even where the
additional consistency equation loses information.

Auxiliary bounds use exact interval arithmetic on the whole supplied cell,
including a correct zero-crossing square enclosure. Each new auxiliary is
then available when bounding later minors. Source and child attachment checks
cover every original auxiliary coordinate, not just the eighteen physical
ones. Thus local coefficient bounds and geometry cones cannot be reused on a
broader hull. All source equations, guards, priors and physical coordinates
are copied. External observation constraints supplied separately remain a
separate caller obligation; noisy measurements must bound the model-output
variables rather than replace them in exact equations.

Verification reconstructs the expected extended graph from the actual source
and cell and compares complete equation/bound/prior fingerprints. Displayed
proof metadata is explanatory and is not trusted. Resource failures return
unresolved. A caller requiring larger-than-default rational bit budgets may
obtain conservative replay rejection; it cannot obtain a false exclusion.

Executed independent evidence:
`experiments/output_geometry_bridge_independent_audit_2026_09_27.py` passes
29 checks. The report is
`experiments/results/constructive_turbo_2026_09_27/output_geometry_bridge_independent_audit.json`.
It reconstructs auxiliary intervals independently, replays all selected ideal
identities using Sympy as a second polynomial engine, checks zero/singleton
cone algebra, tests coefficient-cell scoping, and rejects omitted source
equations, missing priors/cones, altered geometry bounds, and changed output
source/beam/distance/axis terms. The author's separate 41-check control and
its exact output-block LP strictness certificate were also reviewed.

No optical observations, physical states, graph witness functions, forward
calls, or contraction of the actual optical graph were used. The abstract
LP strictness example shows that redundant lifting can strengthen this
relaxation; it is explicitly not a realizable optical trace.
