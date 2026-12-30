> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_COVARIANCE_SOURCE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the original covariance-source compiler

September 27, 2026. Reviewed
`risley_lattice/seven_degree_covariance_source_2026_09_27.py`, its proof note
`SEVEN_DEGREE_COVARIANCE_SOURCE_2026_09_27.md`, and its author control.
No correctness defect was found. This audit leaves the reviewed source and
all frozen v1–v9 files unchanged.

The independent audit evaluates one unrelated elementary derivative DAG.
All actual optical work is symbolic source construction/reconstruction.
Optical graph evaluation, observation constraints, ray witnesses, polynomial
evaluation, interval value/derivative/Taylor evaluators and the covariance
numerical gate are patched to raise during that source-only phase.

## Mathematical review

The frozen coefficient compiler supplies actual original affine output
coefficients, with the fourteen nonlinear inputs still symbolic. The new
compiler appends the four native affine inputs and reconstructs

    F=beta+d*A0+gap*A1+pX*A2+pY*A3.

The gain is the coefficient of the selected physical source: A2 for X and
A3 for Y. The derivative helper applies exact chain rules to the selected
coefficient ancestors. Multiplication, square, reciprocal and root rules
have their correct signs and factors. Roots receive `f'/(2*sqrt(f))` when
the symbolic numerator is nonzero. Original roots and denominators remain
in the unchanged source prefix, even if a derivative contribution is zero.
The seven-degree theorem supplies their strict mathematical domains; it
does not override any future interval-domain check.

At fixed outer hardware, rotor coordinates and physical source positions,
the wedge tangent is `a=tan(ax)`, whereas the scaled moment coordinate is

    v=c*a/sqrt(1+a^2),  da/dv=(1+a^2)^(3/2)/c.

The factor in the compiler is consequently correct. Because d is held
fixed in wedge partials, keeping p fixed is equivalent to keeping z=p/d
fixed. The flat offset depends on glasses, beam and gap, with no wedge or
source dependence and no final-distance beam term. Thus, for
`W=atan((F-Bflat)/d)`, exact differentiation gives

    W_z=G/(1+((F-Bflat)/d)^2)=S,
    W_vj=S*[F_a_j*(1+a_j^2)^(3/2)/(d*c_j*G)].

An independent SymPy derivation checks both normalized-source factors and
the tangent-to-sine chain rule using free functions B(a), G(a). Confusing
the physical derivative W_p with W_z would omit a factor d; the reviewed
compiler uses W_z consistently.

The three design rotors are rebuilt as unit rotations from h and phase p.
The initial X/Y components are `(1-p^2)/(1+p^2)` and `2p/(1+p^2)`, and
each step rotates by the rational cosine/sine of `2 atan(h)`. Independent
symbolic comparison uses the real/imaginary parts of the complex-power
formula, rather than reusing the implemented recurrence. Ancestor inspection
shows that these outputs depend only on the corresponding h,p inputs: they
never divide by a wedge or by a sampled rotor component.

For the reduced face normal, the exact identity

    (1+a^2*(1-u^2))/(1+a^2)=1-(a*u/sqrt(1+a^2))^2

recovers the canonical effective sine `sin(ax)*u`. Therefore the full
response column equals kappa_j*u_j also at a zero sampled rotor; computing
the full derivative directly avoids needing to divide by that zero. The
source gain division is different: G is strictly positive on the proved
restricted seven-degree domain and must still pass future numerical checks.

## Source and replay review

The compiler delegates actual canonical recognition, native prior binding,
exact time-grid recognition and original affine extraction to the frozen
v9 coefficient compiler. It reconstructs from that recognized source rather
than trusting mutable diagnostic operation lists. It retains the entire
original DAG prefix, including unused sample/axis domains. All eighteen
physical input names remain symbolic; the four affine inputs are appended
in the order corresponding to physical indices12,13,16,17.

The nonlinear domain is the original source box intersected with the proved
rational seven-degree box. The full native four-coordinate affine box is
an outer fiber: tightened original affine bounds and added source constraints
remain separate obligations. No outside-domain rejection, physical existence,
native angular membership or original-source feasibility follows from this
compilation. The exact zero-wedge and coincident-speed fibers are retained.

Replay reconstructs the actual program with caller-owned axis, ordered
sample selection and fixed positive scales. It checks source fingerprints
before/after construction and compares canonical digests in addition to
ordinary Python equality. The audit rejects changed sample/source associations,
swapped axis outputs, physical renaming, altered exact grid, missing original
equations, changed native bounds, added restrictions, self-hashed semantic
mutations, Boolean/integer aliases and a modified actual response expression.
Node-cap failure supplies no usable DAG.

## Independent evidence and limits

The independent script is
`experiments/seven_degree_covariance_source_independent_audit_2026_09_27.py`;
its source-bound report is
`experiments/results/universal_attack_2026_09_27/seven_degree_covariance_source_independent_audit.json`.

The generic derivative fixture uses
`sqrt(16+x^2)*(y-z)+x*y/(2+z)+z^2`. Its three partials are independently
checked at the exact abstract point(3,2,1), yielding19/15,6,−11/3. This has
no optical interpretation. The actual source tests construct sparse X/Y
programs only; no actual optical expression receives numerical inputs.

The author's full200 construction reports189834 covariance-source nodes
and18 symbolic physical inputs. This audit reviews that declaration and
construction path without rerunning a full200 numerical operation. It does
not attach a covariance matrix certificate to the original model. The
whole-domain matrix margin, usable upper norm bound, validated optical
enclosures and complete convex-domain coverage remain unproved. The fixed
five-degree inverse is unchanged; general seven-degree/full18 recovery
remains open.
