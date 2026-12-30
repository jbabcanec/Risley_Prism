> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/WIDE_ANGLE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the wide-angle geometry and saddle results

September 27, 2026. Reviewed `WIDE_ANGLE_OPERATOR_ATTACK_2026_09_27.md`,
`WIDE_ANGLE_RESEARCH_2026_09_27.md`, both corresponding control scripts,
their source-hashed reports, the September 23 common-margin chart, and
the exact model's physical-guard contract. This is a mathematical audit,
not an optical observation or inverse run.

**Verdict:** the two claimed results are supported within their stated
scope. I found no mathematical error in the weighted retraction, its
Euclidean counterexample, the exact full18 nonfit stationary family, or
the phase-pair negative-curvature bound. None supplies convergence of an
observation-driven full18 inverse.

## 1. Why the local convexity really gives the required global bound

At fixed n the upper and lower face endpoints have curvatures
-Q/(n^2-a^2)^(3/2) and +Q/(n^2-a^2)^(3/2). The physical two-variable
(a,s) domain is therefore convex after intersection with its rectangle.
The folded endpoint-angle issue is correctly removed by the native face
cap: any such fold has sine magnitude at least 20*sqrt(69)/169>9/10,
outside the allowed cap <=1/3.

The derivatives

    b_a=V*T/(B*R),  b_s=V*(T-R)/(c*R)

are positive and have the quoted whole-domain upper bounds. For delta=.01
and the fifteen-degree cap, 16 and 18 are valid, conservative bounds.
Since the straight segment between two admissible local pairs stays
inside THIS two-variable domain, integration proves the stated global
two-point inequality. It is legitimate to apply it successively to two
different feasible prefixes: each use holds the same n fixed, and both
local endpoint pairs are admissible. No convexity of the three-amplitude
domain, or of a path in the original parameter coordinates, is assumed.

This is exactly the distinction that was missing from an argument based
only on local derivative bounds. The present proof supplies it.

## 2. Small rotor factors and the endpoint constants

The cutoff |u|*h<=w_j is sufficient to make that row inactive for ALL
feasible prefixes, because w_j is a universal safe effective-face
halfwidth derived from incoming sine slack. It makes the row's clipped
amplitude interval constant. For the remaining rows,

    1/|u| < h/w_j,

so dividing the local endpoint derivative by u does not introduce an
unbounded denominator. Negative u only swaps the two bounds; u=0 is
handled by inactivity. Equality in the cutoff remains safe.

The incoming-sine slack range is itself an interval. The raw endpoint
derivative has absolute value at most 1/B<5/4 on it; clipping and finite
max/min operations preserve the common Lipschitz bound. This justifies
global endpoint inequalities even when the active row changes.

The constants recompute exactly to

    L21=650,  L31=208000,  L32=13000.

The median inequality for scalar clipping and the recursion then give
weights (1,650,8658000). In particular

    208000 + 13000*650 = 8658000.

Thus the global 1-Lipschitz bound for the recursively clipped map is
proved on the whole ambient amplitude space. This map fixes the entire
common-margin amplitude domain. The injective/hyperconvex interpretation
also follows: a nonexpansive retract of the ambient weighted l-infinity
space is injective, by composing extension maps with the retraction.

The statement is for fixed candidate glass, beam and rotor settings.
Uniform constants across those choices do not turn it into a Lipschitz
map of all eighteen jointly varying coordinates. Geometry/source do not
enter these direction guards. Any additional aperture or geometric-path
convention outside the current model would require its own checks.

## 3. Small margins and the full native cap

For delta=d^2, 0<d<=.1, and h<=1/3, the displayed derivative bounds,
safe widths and endpoint factors give

    L21 = 2500/(243*d^2),
    L32 = 5000/(243*d^3),
    L31 = 12500/(243*d^4).

The second weight therefore diverges like delta^(-1), and the third
like delta^(-5/2), since its dominant term is L32*L21. Every fixed d>0
gives an ordinary finite norm equivalent to the Euclidean norm. The
union over strictly transmitted finite records has no common finite
conditioning constant or fixed uniform norm from this construction.

Coverage of that union is valid: native incoming beam sines are uniformly
below the chosen Q near one; taking delta below the finitely many strict
face margins puts the record in the corresponding common-margin class.
The propagated convex-combination identity then bounds the outgoing rays
by the same Q. This does not insert a .01 margin into an arbitrary record.

The Euclidean expansion argument also checks out. All-state monotonicity
and odd reflection make the third upper endpoint exactly the positive
time-zero boundary on the stated whole subbox. Its derivative magnitude
is >.89 by the saved outward bounds. Perturbing A1 with A2 fixed and
clipping proposed A3=.12 therefore expands Euclidean distance by
>sqrt(1+.89^2)>4/3. This is a counterexample to Euclidean
nonexpansiveness of THIS retraction, not to other projections or to a
composed map with compensating derivatives.

## 4. The nonfit stationary family is a full18 calculation

The target with only the third wedge active, normal incoming beam and
zero source has the exact last-prism response H(A*cos), H(A*sin).
Flat upstream plates leave the ray at zero, so neither their thicknesses
nor unknown indices add omitted terms. The response is odd, its mean
over the twenty-sample period is zero, and ten such periods fill the
actual two-hundred-sample grid.

At the all-flat candidate, speed, phase, index and geometry derivatives
of the zero record vanish. Beam/source columns are constant. A native
degree wedge column is

    (pi/180)*K_j*exp(i*(2*pi*N_j*t+phi_j)),
    K_j=(n_j-1)*[d+(3-j)*g+3*sum_(m>j)(1/n_m)].

This gain follows directly by propagating the first-order exit angle:
air segments have lever lengths d and g, and each downstream flat glass
plate contributes thickness 3 divided by its index. There is no upstream
source-distance term for a wedge first perturbing a zero ray at its exit.

At N_j in {.5,1.5,2.5}, these columns acquire (-1)^b on the twenty-sample
block b. The target repeats, and the ten-block sum cancels exactly.
Together with the zero target mean, this proves ALL eighteen gradient
entries vanish. The positive target and zero candidate give J>0, whereas
the target parameters attain J=0. All coordinates relevant to the proposed
escape are interior and have strict physical margins.

## 5. Mixed Hessian and the numerical curvature lower bound

Let W_N be the symbolic one-period complex correlation in the source
note. Its r and 20-r pair is U-conjugate(U); the r=10 contribution is
imaginary for half-integer N. Hence Re(W_N)=H(A)>0, exactly.

Re-deriving the signs from J=(1/2)*sum|F-Y|^2 gives

    J_(alpha,N) = -2*pi*(pi/180)*K_j
                 * Im(exp(-i*phi)*sum_k t_k*Z_k*exp(-2*pi*i*N*t_k)).

The ordinary block sum is zero and the weighted block sum is -5,
so this equals the stated +10*pi*(pi/180)*K_j*Im(exp(-i*phi)*W_N).
The degree/radian and hertz factors are therefore consistent.

Writing W=H+iD gives Im(exp(-i*phi)*W)=D*cos(phi)-H*sin(phi).
There is at most one zero in the native phase interval. At least one of
phi=+9 degrees and -9 degrees has magnitude >=H*sin(9 degrees).
Changing phase at zero wedge leaves both the record and objective fixed.

The speed-speed entry is zero; the wedge-wedge entry is exactly
a=200*(pi/180)^2*K_j^2 because the forward response is odd in the single
active signed wedge at the flat candidate. The relevant minor is
[[a,b],[b,0]]. Its negative eigenvalue magnitude satisfies

    (sqrt(a^2+4*b^2)-a)/2 >= b^2/(a+|b|).

After substituting the phase-pair bound, this expression increases with
both K_j and H. Substitution of K_j>=15 and H(sin(15 degrees))>15/4
gives the displayed expression

    (225*pi^2*sin(9 degrees)^2/32)/(1+9*sin(9 degrees)/4)
      > 18225/17408 > 1.

The result is valid for the SUMMED least-squares objective in native
degree/hertz coordinates. It is not invariant under objective or parameter
rescaling. No local-minimum or inescapability claim follows: these are
strict saddles after the phase selection, precisely as the note states.

## 6. Evidence limits and the strongest next result

The subsequent all-three-active target extension was also checked. At
speeds (.6,1.8,3), shifting time by five seconds preserves every rotor,
and shifting by 2.5 seconds negates every effective wedge. With zero
beam/source, the exact optical composition is odd under that simultaneous
negation. Thus the target period is one hundred samples, its mean is
zero, and the half-integer candidate Jacobian columns negate on the
second one-hundred-sample block. The exact full18 stationarity follows
by the same block pairing. Reflection within the five-second period
gives Re(W_N)=X(0); the weighted two-block time sum is still -5, so the
mixed Hessian coefficient and curvature lower bound are unchanged.

I checked the entire all-state transmission envelope, not only its saved
assertions. First maximize s at 13/50 and n at 1.801 using their positive
derivatives; ONLY THEN substitute the fixed cap into the subtracted
R*s term. This order is necessary for the displayed upper bounds on b.
The resulting rational inequalities give b1<.225, b2<.474, q3<.927 and
all exit-normal squares >.14. Monotonicity and odd reflection justify
their extension to arbitrary signed rotor states. They do not rely on
a sampled trajectory or equal glass indices.

At time zero, the two position-propagation formulas have positive
denominators/coefficient factors T/(c*B) and R/(c*V). Starting from zero
therefore preserves nonnegative transverse positions and positive
directions. In particular X(0)>=d*b3/V3; monotonicity in incoming sine
and the normal-input lower bound imply X(0)>15/4 when the last wedge is
fifteen degrees. All three target wedges may be positive; both target
and candidate speeds remain separated. The earlier flat-target proof
was therefore not essential to the obstruction or the escape bound.
This extension remains a declared zero-beam/source target family,
with full continuous glass and geometry, rather than a theorem about
every nonfit stationary point of the full inverse.

Both reports' source hashes matched current files before this audit.
Both control scripts were rerun successfully. Their exact symbolic
identities, rational constant comparisons and outward whole-subbox
bounds are appropriate supporting evidence. Several full18 scope claims
in the reports are descriptive booleans/strings, rather than automated
derivations of the whole observation Jacobian or Hessian. The explicit
derivations in Sections 4-5 above independently check those missing
compositions. The updated research control including the all-active
extension was rerun successfully as well. No optical record or inverse
was evaluated in this audit.

A concrete next theorem is a **finite, feasible curvature-escape step**
on the symbolic stationary family. Prove a neighborhood radius r and
third-derivative bound M for the full-record objective, uniformly in the
retained continuous hardware. If v is the certified unit direction with
v^T*Hessian(J)*v<=-1, then any feasible

    0<t<=min(r,1/M)

obeys J(theta+t*v)<=J(theta)-t^2/3 by Taylor's theorem. The phase-pair
selection can use the observed mixed correlations; it does not require
knowing the target's glass, geometry or generating parameters. Establishing
r and M would turn the present negative-curvature result into a certified
data-dependent update on this family. The derivative envelopes can use
the entire time interval instead of generating an optical record.

For the full requested task, the stronger missing result is a regional
progress certificate covering the JOINT hardware/rotor domain: a region
must yield either a physical full-record improvement/candidate, or a
valid exclusion, with no discarded unresolved critical or collision
branches. Extending only the feasible retraction does not supply this.
In particular a universal parameter contraction that fixes every
compatible system is impossible on an allowed nontrivial ambiguity fiber:
two different fixed points contradict strict contraction.

The appropriate convergence quantity is consequently the full-record
compatibility violation, for example

    V(theta)=max_r(max(|F_r(theta)-Y_r|-eta_r,0)),

or a rigorously linked merit function with a specified final residual
test. For nonzero deterministic noise, minimizing least squares alone
does not imply V=0, even when a compatible point exists. The saddle
calculation is a valuable obstruction/escape primitive, but neither a
global strict-saddle theorem nor this joint progress certificate has
been established. Full18 and fifteen-degree observed-data convergence
remain open.
