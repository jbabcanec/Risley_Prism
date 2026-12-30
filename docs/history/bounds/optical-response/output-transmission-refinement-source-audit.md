> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_TRANSMISSION_REFINEMENT_SOURCE_AUDIT_2026_09_27.md)

# Independent source audit of the refined output-to-transmission cut

Date: 2026-09-27. Audited module:
`risley_lattice/output_transmission_refinement_2026_09_27.py`; proof:
`OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md`.

Verdict: the refined implementation correctly attaches the proved global
inequality `W+C*E2>=A`, with `W=|Y|`, `A=165063/3125`, and
`C=1024942546639/995400000`. It preserves the earlier absolute-value lift
and both earlier output/root cuts. All original equations, guards, native
prior descriptors, and eighteen physical coordinate slots remain.

The mathematical derivation was independently checked in
`OUTPUT_MARGIN_REFINEMENT_INDEPENDENT_AUDIT_2026_09_27.md` and its 17-check
control. This review separately confirms its source implementation.
After reflection by `sigma=sign(u2)`, the negative face-slope case satisfies
`T3s-g3s=C3*(U+m*B3)/(B3*t3)>0`, hence `A3>1`; retaining the positive
middle propagation term gives the refined constants. The nonnegative
reflected-slope case has `sigma*u3>=U`, hence `T3s>=T2s`, and its stronger
affine bound dominates at both endpoints of `[0,1/19]`. For larger E2 the
new right-hand side is negative. Neither sign branch is removed.

The builder first calls the previously audited complete source checker and
lift. That checker reconstructs every original optical source obligation,
native prior descriptor, and output index; it accepts tighter original
bounds and constraint-preserving extensions. The refined builder modifies
only the newly constructed deep copy. It appends one linear inequality per
selected output and updates the extension fingerprint and counts.
Collisions in the refined namespace are rejected. Calling it on a source
already containing the same absolute-output ports is also rejected, rather
than creating duplicate variables or silently reusing an unbound lift.

The absolute-value primitive is the logical graph `W²=Y²,W>=0`, with the
exact interval image of the source output bounds. Its root guard is closed:
W=0 remains allowed. No division by W or either exit root occurs. The old
terminal cut and new second cut restrict critical roots only when the
output makes that restriction a consequence of the optical equations.
They do not impose a universal positive-root assumption. The inherited
floating diagnostic evaluator is outside this graph proof and is not
claimed to evaluate the zero absolute-value root.

Replay reconstructs the actual extension from the supplied source and
complete cell. It checks the selected ports, root descriptors, exact
refinement constants, all counters and scope flags, and the full graph
fingerprint. A forged graph with its own consistent content hash cannot
pass against the independently reconstructed equations. Child attachment
requires coordinatewise containment in the entire source cell, including
every hardware coordinate, output coordinate, and root coordinate. It keeps
the source auxiliary bounds rather than inventing tighter child bounds.
Broader hulls must rebuild the proof. Caps or malformed inputs return
unresolved with no graph.

The scalar function returns exactly
`E2>=max(0,(A-R)/C)` and its normalized and squared versions, while retaining
the earlier terminal result. Because `A<150`, its assertion that both later
roots are bounded positive is equivalent to `R<A`. At R=A it correctly
returns zero for the second margin. These formulas are conditional on a
justified absolute **model-output** bound in the original frame. Abstract
radii in the control do not instantiate observations or assert existence.
Exact fractions are required; floats and booleans are rejected.

Control:
`experiments/output_transmission_refinement_source_audit_2026_09_27.py`.
Source-hashed report:
`experiments/results/universal_attack_2026_09_27/output_transmission_refinement_source_audit.json`.
The control checks both axes and multiple symbolic sample indices, exact
old-cut retention, composed-source acceptance, closed absolute roots,
conditional thresholds, source mutations, all eighteen scope coordinates,
root/output scope, singleton children, namespace collisions, descriptive
metadata corruption, forged self-consistent graph hashes, malformed proofs,
and construction caps. Optical evaluators and graph contractors are patched
to raise throughout the source checks.

No old module, note, or report is edited. No optical observations, states,
forward evaluations, optical graph contractions, or inverse trials are used.
Prior September17 bounded-scan regularity is credited in the refined proof;
this audit does not claim that qualitative result as new or infer an inverse
degree range, recovery guarantee, physical existence, or practical runtime.
