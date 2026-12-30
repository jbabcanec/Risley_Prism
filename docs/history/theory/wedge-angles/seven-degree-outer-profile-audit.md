> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_OUTER_PROFILE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the conditional outer-cell localization kernel

The kernel is mathematically sound under its explicitly unverified source
hypotheses. It retains all thirteen outer coordinates and intersects the
five-coordinate inner domain with the transported seven-degree inverse
bound. It does not establish its own anchor residual, sign coverage, outer
variation or signed residual minorant. No optical data, point, state,
derivative or contractor was evaluated in this audit.

For an anchor residual rho, candidate allowance eta and uniform outer
variation E, the triangle inequality gives a same-anchor record discrepancy
at most rho+eta+E. Applying the actual sup-norm inner inverse gives

    w ||Delta A||_1 + ||Delta p||_infinity <= R,
    w=d_anchor*tau/50, R=(8/3)(rho+eta+E).

The anchor alone needs sign coverage. Candidate outer coordinates can be
anywhere in the declared native prior if the transport bound covers them.
The actual optical inner domain and path hypotheses must still be checked
by the caller; the generic API intentionally does not infer them from
numbers or a source tag. An outer anchor need not be in the candidate cell.

There are exactly 32 signed halfspaces: eight wedge signs, two source
coordinates and two source signs. Their intersection is the stated ball.
Its ten vertices are the six signed wedge-axis points of magnitude R/w
and the four source-square corners (pX,pY)=(plus-or-minus R,plus-or-minus R).
Thus the support of a linear functional a is

    R max(max_j |a_Aj|/w, |a_px|+|a_py|).

The independent control enumerates these vertices for 729 coefficient
directions across three rational weights, without using the kernel's dual
formula to construct its reference answer. It also checks direct norm
membership against all32 inequalities on 729 generic points. The maximum
of the separate ball and coordinate-box lower bounds is valid on their
intersection, although it need not be the exact intersection optimum.

A generic affine example demonstrates why keeping the coupled ball matters:
with w=R=1, the functional 2+A1+A2+A3 has minimum1 over the ball, whereas
the coordinate hull alone gives -1. The signed residual gate can therefore
exclude a generic region missed by the coordinate hull. At model-error1
its strict margin is exactly zero, which is correctly retained. These are
generic affine controls, not observations from an optical system.

Replay checks bind all13 outer intervals, all scalar premises, the complete
localization and the added residual premises. Type-tagged hashes reject
boolean/integer and rational/integer certificate substitutions despite
Python equality aliases. Invalid floats, negative error bounds and
nonpositive weights are rejected. The returned status remains conditional;
source_binding_verified and physical_existence_proved remain false.

The signed residual lower bound needs a source-bound inequality valid over
the WHOLE outer cell and localized inner region. The kernel does not create
such an inequality, and a large residual at one point is not one. No useful
global cover size, full18 recovery, or observed-data exclusion follows from
the generic controls. Existing profile/affine elimination work is retained.

The separate global-minorant feedback helper is also valid, with its stronger
domain premise. If the affine minorant holds on the entire original inner
domain times the entire outer cell, each candidate's own residual t yields
N0(x-x0)<=(8/3)(rho+E+t). Put D equal to the dual support coefficient and
k=(8/3)D. Then t>=b-k(rho+E+t), where b is the anchor minorant including
its model error. Multiplication by the positive1/(1+k) proves
t>=[b-k(rho+E)]/(1+k), without requiring k<1. Combining this with zero
and the ORIGINAL box minorant is safe. The audit checks18 rational multiplier
cases, constant and negative minorants, strict equality and premise replay.
A lower bound valid only on the eta-localized set cannot be substituted for
the required global minorant or reported as a full profile lower bound.
The audit report binds the final author proof, control and PASS68 report.
