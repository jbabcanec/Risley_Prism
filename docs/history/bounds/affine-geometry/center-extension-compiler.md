> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_EXTENSION_COMPILER_2026_09_27.md)

# A source-bound coefficient program for the global clipped extension

September 27, 2026. This closes the missing expression-program interface
between the earlier clipped-extension theorem and interval affine profiling.
Compilation and source checks are executed symbolically. The callable optical
enclosure entry points are implemented but are not executed in this work.
No optical observation, numerical optical state, recovery or contractor trial
is used. The original main paper and previously frozen modules remain unchanged.

## Existing results and the new implementation

The continuous clipped extension and its global quarter-power modulus were
already derived in COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md and
independently reviewed. PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md retains
the full four-variable affine fiber and an explicit fourteen-coordinate
modulus. The data-required positive-root variant is defined in
PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md. Those notes in turn credit the
September 17 profile/regularity results. They did not implement a verified
extension-center coefficient evaluator.

`center_extension_compiler_2026_09_27.py` now compiles those formulas into an
immutable expression DAG. The generic exact-integer arithmetic module
`center_expression_arithmetic_2026_09_27.py` supplies enclosure and replay
for rational operations, square roots including zero, and min/max. The
compiler binds the actual optical source, parameter domains, sample/axis
rows, affine columns and extension mode. The output is a program, not an
instantiated optical state or a certificate that a physical solution exists.

## Exact coordinates and source reconstruction

The fourteen inputs, in order, are

    (h1,h2,h3,a1,a2,a3,p1,p2,p3,n1,n2,n3,b_x,b_y).

Here h=tan(pi*N/20), a=tan(pi*ax/180), p=tan(pi*ay/360), and
b=tan(pi*beam_angle/180). The norm used by the modulus is in these
transformed coordinates, not degrees. The exact grid is t_k=k/20 with
1<=sample_count<=200. No numerical trigonometric approximation is needed:

    cstep=(1-h^2)/(1+h^2),  sstep=2h/(1+h^2),
    (U0,W0)=(a*(1-p^2),2*a*p)/(1+p^2),
    (U_next,W_next)=(cstep*U-sstep*W,sstep*U+cstep*W).

All rotor signs, zero amplitudes, collisions and physical prism order remain.
The source checker rebuilds the original reduced graph and checks every
equation/guard, names, native priors, exact sampling and output index map.
It accepts constraint-preserving extensions and tightened source bounds.
The original prior descriptors must also equal the fixed theorem box:
|h|<=2/3, |a|<=1/3, |p|<=1/6, |b|<=1/2 and the exact stored-binary
glass interval [Fraction(1.3),Fraction(1.8)]. This additional check prevents
a future widened model configuration from silently inheriting today's caps.

The nonlinear input box inherits tightened source bounds. The affine
optimization box always remains the complete native box

    Z=[50,200] x [2,15] x [-5,5] x [-5,5],
    z=(d,gap,source_x,source_y).

If an attached source restricts affine variables or has extra coupled
constraints, its bounds are recorded separately. The full-Z profile is then
an outer fiber of that restricted source. Lower exclusions remain sound;
a profile upper witness need not satisfy those additional constraints.
No physical-existence or restricted-source-membership claim is made.

## The exact extension program

For each axis, begin with x=b/sqrt(1+b^2). At each prism, X uses
V=U, secondary=W; Y uses V=W, secondary=U. Set

    R=sqrt(1+a^2), Q=sqrt(1+secondary^2), c=Q/R, s=V/R,
    B=sqrt(n^2-x^2), w_raw=c*x+s*B.

Universal mode sets w=clip(w_raw,-1,1). In data mode the later stages
instead use w=clip(w_raw,-sqrt(1-m_i^2),sqrt(1-m_i^2)), with the exact
rational margins m2,m3 from the refined absolute-output cap. The first
stage uses the universal cutoff. Algebraic cutoff endpoints stay expression
nodes; they are not rounded inward or substituted by guessed decimals.
For either mode,

    r=sqrt(1-w^2), u=c*w-s*r, t=s*w+c*r,
    D=Q*B-V*x, E=Q*t-V*u.

The raw pair is a unit pair and E=R*r>=0. Propagate raw u; compute E from
raw t, never its denominator-clamped copy. Only transfer denominator
copies are clipped to t_d in[tau_i,1], D_d in[83/100,19/10], with
tau=(51/100,9/100,27/10000). Set

    A=clip(B*E/(t_d*D_d),0,11/8),
    Bg=clip(A*x/B,-G_i,G_i),
    T=clip(u/t_d,-S_i,S_i),
    G=(33/64,99/80,33/20), S=(17/10,166/15,10000/27).

Compose K=A3*A2*A1, H=A3*(A2*Bg1+Bg2)+Bg3 and
J=A3*(A2*T1+T2), with their proved interval caps. The intermediate K2,H2,J2
caps follow from the same product/sum bounds. Each row then has

    beta=6*b*K+3*H,
    Arow=(T3,J,K,0) for X, or (T3,J,0,K) for Y.

The program also returns named raw tangent, raw vertical direction, D, E
and normalized-root expressions for later diagnostics. Returning these
expressions does not execute or certify the original physical branch.
In particular the emitted chi is the extension's clipped root: in data mode
chi>=m is automatic and cannot certify the original physical margin. A
sufficient direction-agreement check instead proves that every raw tangent
already lies within its mode's cutoff and every corresponding raw vertical
direction is forward, alongside the required native/source obligations.

## Redundant clips and arithmetic domains

The program includes additional exact projections that do not change the
extension on its whole declared input domain: U,W in[-1/3,1/3],
R,Q in[1,211/200], c in[0,1], s in[-1/3,1/3], raw u,t in[-1,1],
B in[4/5,1801/1000]. The rotor norm gives U^2+W^2=a^2, hence
c^2+s^2=1. The clipped tangent and nonnegative root give a unit output pair.
Then n^2-x^2>=69/100>16/25 proves the positive glass-root floor.
These projections are identities on every exact extension value, even at
unphysical centers. They help interval evaluation retain these domains
despite losing dependencies. The guards max(0,radicand) before the
glass/exit square roots likewise leave every exact nonnegative radicand
unchanged. They do not remove the critical zero-root boundary.

Thus both prior modulus theorems remain applicable to the exact function.
Numerical enclosure follows independently by composition of interval
inclusions. Division denominators have strictly positive exact floors;
square roots need no positive root margin. At fixed rational input, interval
widths tend to zero as dyadic precision increases, by induction over this
finite continuous DAG. This statement uses the explicit nonnegative
radicand guards and the strict denominator floors: an arbitrary unguarded
sqrt of an algebraically zero cancellation need not become evaluable at any
finite interval precision. Resource or unresolved-domain results carry no
partial coefficient certificate. The generic arithmetic theorem does not
claim that fixed-width input cells shrink merely by increasing precision.

## Binding the callable enclosure

Rows are caller-owned (sample,axis) pairs, in sample-major order by default.
`verify_center_extension` independently reconstructs the DAG and declaration
from the actual source and caller's row selection and data mode. A certificate
cannot quietly change from universal to data-dependent agreement, or attach
different targets to its preferred output rows. Source and expression
fingerprints supplement reconstruction rather than replace it.

`enclose_extension_coefficients` accepts fourteen exact rational points or
input intervals within the declared source box. It first replays the symbolic
compiler, then invokes the generic arithmetic evaluator and extracts the
five coefficient intervals for each selected row. Its independent verifier
rebinds source, inputs, rows, precision, entire arithmetic trace and output
mapping. These numerical entry points are **not called in the present
symbolic controls**. The separate generic arithmetic tests use abstract
expressions only.

`center_affine_binding_2026_09_27.py` adds the explicit connection to the
existing interval-fiber optimizer. It replays the actual-source enclosure,
extracts its caller-bound coefficient rows and complete native Z, and binds
the actual targets and deterministic coordinate allowances. In data mode
it checks max_i(|y_i|+eta_i+threshold)<=R<Astar. A profile excess at most
threshold then has precisely the compatible-model amplitude premise required
by the extension theorem. Increasing the threshold requires a new premise;
one cannot silently use the same smaller cap. The scalar triangle-inequality
calculation is tested on abstract affine rows; the complete optical adapter
is source-reviewed and remains unexecuted. Storage-error guarantees, noise
measurement and RMS conversion remain caller obligations.

With sound intervals on a whole q-cell, an interval affine LP can supply
local-cell bounds directly without the giant global modulus. With intervals
at a center, the common-z spatial allowance still has to be added. The
interval LP already includes coefficient uncertainty, so it must not be
charged again as a separate alpha. Rowwise spatial allowances can instead
be inserted into constant-coefficient intervals before optimization; their
source bounds are an additional proof obligation.

Data mode requires a justified absolute compatible model-output cap in the
original coordinate frame. Compilation records that premise but does not
verify it from a record. The universal variant agrees on transmitted outer
points; data mode agrees on its required-root-margin subset. A small
extension residual is never sufficient by itself to certify an optical
solution, native angular membership or original-record compatibility.

This implementation closes a callable program/enclosure interface. Source
controls and generic arithmetic controls do not establish numerical optical
accuracy on a run, practical interval widths, full18 recovery, useful global
runtime or a new wedge-angle guarantee.
