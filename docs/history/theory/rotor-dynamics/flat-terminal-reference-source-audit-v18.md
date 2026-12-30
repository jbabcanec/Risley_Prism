> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FLAT_TERMINAL_REFERENCE_SOURCE_INDEPENDENT_AUDIT_V18_2026_09_27.md)

# Independent audit of the flat-terminal source compiler

September 27, 2026. This audits the v18 flat-terminal source module, proof
and author controls. All actual-source tests are symbolic compilation and
replay with numerical optical, rotor, polynomial and observation APIs
patched to fail. Separate generic DAGs exercise arithmetic semantics. No
optical parameter point, observation or evaluated expression is introduced.
Frozen v1-v17 files are unchanged.

No defect was found. The compiler correctly distinguishes an internal
reference function from a feasible candidate and from a physical witness.

## Reference agreement and dependencies

Independently expanding the original three-prism affine transfer gives

    F0=K2*(p+6*b)+3*H2+g*J2+3*x2/sqrt(n3^2-x2^2)
                                      +d*x2/sqrt(1-x2^2).

At the terminal flat face, Q=1, V=0, its normalized root and outgoing
vertical component coincide, and its transfer is one. At qualifying
half-margin points the raw denominators are positive and lie inside the
frozen universal extension's clamps; the glass-shift and slope bounds also
contain the flat values. The resulting coefficient assembly agrees with
the original flat-terminal output in the original position frame. This is
free algebra and a theorem about the qualified subset, not a numerical
agreement test. Elsewhere the returned function retains the universal
extension's explicitly stated meaning.

The reference depends on terminal glass and upstream physics but not on
terminal speed, phase or wedge. Every one of the eighteen candidate inputs
remains in the program. Structural independence of selected outputs does
not drop those candidate coordinates or their priors. Both axis/source
columns and the caller-owned sparse row order are retained. The audit uses
a different sparse seven-sample source and reads only its expression graph.

## External reference versus candidate restriction

The frozen carrier is authenticated against the actual reduced graph,
including its canonical equations, guards, exact clock, original output
map, native binary glass priors, tightened bounds and extra constraints.
The translation substitutes zero only in a reference copy. A candidate
cell with strictly negative terminal wedge and an added relation coupling
that wedge to another one is retained unchanged, even though flattening
would violate that relation. The reference is justified by its global
native comparison domain; it need not be a feasible point of the candidate
cell. Candidate extra constraints remain unproved obligations.

The eighteen-coordinate containment helper performs only its documented
interval check. Callers must first authenticate the compilation with fresh
replay. Native angular membership and the selected output/half-margin
hypotheses remain separate and explicitly false in the declaration.

## Translation and verification

The original complete DAG is preserved as a prefix. Every original node is
then translated, including nodes outside the selected output's ancestors.
Consequently zero multiplication may remove a value dependency while both
the original and translated operation domains remain obligations. The
independent generic tests check both directions: an invalid original domain
cannot be repaired by a valid reference, and a valid original domain cannot
hide an invalid translated root or reciprocal. Nonconstant square-root
signs, reciprocals and min/max branches are not guessed.

The source compiler checks dependency removal structurally after the exact
substitution and shared affine assembly. Fresh replay compares the complete
result and a typed canonical digest. The independent controls reject changed
source equations, all three glass priors, clock, source metadata, row order,
expressions, substitution declaration and bool/integer aliases. An in-flight
source mutation is caught by the final fingerprint and returns no usable
DAG. Resource failure likewise cannot expose a partial successful program.

This establishes the source association and sufficient reference-agreement
scope used by a later harmonic gate. It does not establish the gate's data
premises, actual interval sharpness, an optical exclusion, physical existence
or full18 recovery. The actual numerical path remains unexecuted.
