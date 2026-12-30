> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_EXTENSION_COMPILER_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent structural audit of the center extension compiler

September 27, 2026. The source formulas in
`risley_lattice/center_extension_compiler_2026_09_27.py` agree with
`CENTER_EXTENSION_SOURCE_SPEC_2026_09_27.md`. The mathematical specification
has a separate 62-check symbolic control. This audit inspects the actual DAG
and its source/replay protocol. It never evaluates an optical expression.

The audit blocks the compiler's numerical enclosure entry point, both
imported arithmetic evaluator/replayer functions, both generic arithmetic
functions, both optical graph evaluators and Polynomial.evaluate. It then
compiles an uninstantiated two-sample source graph, including both axes,
and inspects exact node dependencies. This is not a forward-model parity
test, an interval evaluation of a physical cell or an optical contraction.

The critical dependencies are correct: positive initial phase and Cayley
rotation, axis-dependent primary/secondary rotor entries, raw unit horizontal
propagation, raw `E=Q*t-V*u`, positive denominator copies only in transfers,
Bg from the already clipped A and incoming x, and the original affine output
composition. The emitted row columns are `(T3,J,K,0)` and `(T3,J,0,K)` with
constant `6*b_axis*K+3*H`. K is never a divisor. Diagnostics remain separate
from any physical-admissibility claim.

The returned chi diagnostic is the extension's clipped root. Its satisfying
a data-mode floor is automatic, so cannot alone certify the corresponding
physical root floor. Proving every raw tangent is already inside its mode
cutoff, along with forward raw vertical directions, establishes inactive
direction clips; native membership and further source obligations still
require their own proof. No candidate-validation routine is claimed here.

Additional clips on rotor coordinates, R,Q,c,s,B and raw unit components
are mathematically redundant on the entire exact outer nonlinear domain.
Rotor norm gives `|U|,|W|<=1/3`; `1<=Q<=R<=sqrt(10/9)<211/200`; the face
rotation is orthonormal; the clipped tangent/root is unit; and
`B^2=n^2-x^2>=69/100>16/25`. The beam normalizer is at most sqrt(5/4)<9/8.
Consequently these clips cannot change the exact extension or invalidate
its inherited modulus. They help keep dependency-expanded interval
intermediates within a useful domain. The explicit zero floor under square
roots retains a critical zero root. No separate positive later-root premise
is added in universal mode.

The optional data-radius mode uses the exact refined rational root floors
and algebraic clipping endpoints. Its scope remains agreement only on the
required-root-margin subset; the caller must supply the same mode and cap
to replay. The cap remains an unverified external premise, not an inferred
measurement condition. Default and explicit sparse row mappings are rebound
to the caller; a certificate cannot choose its own data-row association.

The actual source recognizer checks the complete canonical source equations,
guards, priors, rational clock and output mapping. Missing equations/guards,
changed priors, output swaps, time changes and widened native bounds are
rejected. DAG literal changes, output-index changes, forged row/margin metadata
and physical-existence claims are rejected by fresh compilation and exact
structural fingerprint comparison. A node cap gives an unresolved result
without a usable partial DAG. Source mutation is checked before return.

The review identified one scope issue in the preliminary implementation:
the source recognizer permits tighter original coordinate bounds, so merely
inheriting its affine bounds need not retain the full native fiber. The final
compiler always profiles the complete native Z and separately records any
restricted source affine bounds. It inherits only the source nonlinear box.
Thus it supplies an outer fiber for a source with extra affine restrictions;
its lower exclusions remain valid but an upper witness need not satisfy those
additional restrictions. Explicit metadata records this distinction. The
control checks it with a symbolic narrowed-bound source and an extra source
constraint, without evaluating either graph.

The compiler also compares original prior descriptors with an explicit fixed
theorem box, in addition to rebuilding the current model reference. The audit
temporarily changes a model prior endpoint while symbolically rebuilding its
source, and confirms that this cannot silently inherit the old constants.
No original model array or graph is mutated by that scoped regression.
Source nonlinear restrictions still need their usual external provenance;
the compiler does not prove that arbitrary inherited restrictions retain
every original candidate. Modulus upper constants remain valid on subsets.

The generic dyadic arithmetic kernel has its own independent audit; this
structural review does not replace it. In particular no numerical optical
coefficient enclosure or recovered system has been produced or validated.
The result is an audited symbolic bridge to a callable coefficient oracle,
subject to the separate arithmetic proof and later authorized evaluation.

Run `python experiments/center_extension_compiler_independent_audit_2026_09_27.py`.
Report:
`experiments/results/universal_attack_2026_09_27/center_extension_compiler_independent_audit.json`.
