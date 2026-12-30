> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_FLAT_GAIN_2026_09_22.md)

# Initial-beam gain normalization for broad wedge boxes

This separate exact interval kernel reduces hardware-dependent width in the
five-degree derivative proof. It certifies the whole lower half of the
positive native beam-sine range, with all native glass, distance, gap and
source ranges, in one hardware box with 64 effective-state cells. The
result is a fixed-hardware, fixed-rotor contraction bound, not a blind
inverse execution or a full-record compatibility result. The high beam
range still needs a separate cover.

The implementation is `risley_lattice/broad_wedge_flat_gain.py`, its control
is `experiments/broad_wedge_flat_gain_control.py`, and exact rational output
is in `experiments/results/constructive_turbo_2026_09_22/broad_wedge_flat_gain.json`.
The earlier derivative kernels and their bound reports remain unchanged.
No optical observation, trajectory, fitting run or inverse trial is used.

## Exact scale

Write the initial air sine as a0, V0=sqrt(1-a0²), and
Bi0=sqrt(ni²-a0²). For prism i, define the positive known scale

    Ki = (ni²-1)/[(Bi0+V0)V0] = Bi0/V0-1.

It is the derivative of the outgoing ray angle with respect to the
effective wedge sine at the fully flat state. It depends on the candidate
glass and initial beam, which are fixed on each inner inverse problem.
The new kernel divides each born derivative column by Ki. Subsequent
propagation is linear in that column, including the own contact-height
term, so the final column has exactly this normalization.

The existing affine geometry calculation also divides by
Li=1+(3-i)g/d, for i=1,2,3. Thus a reported normalized window [li,hi]
corresponds to the actual transformed-response derivative divided by
Ki Li. Its physical wedge coordinate is

    vi = Ki Li (li+hi)/2 * Ai.

Here Ai is the physical wedge sine. The response is
W=atan(F/d-Bflat/d), and the source coordinate is p/d. The source window
is unchanged by the new column scaling.

Ki must be retained in the physical readout. In particular, the two scan
axes can have different initial beam angles. Their Ki factors do not
cancel. The independent common-index bound in
`EXACT_MONOTONE_FLAT_SCALE_2026_09_22.md` supplies a ratio below
1.189 over the native beam prior; using such a ratio also requires the
corresponding normalized center ratio. No cross-axis readout or noise
constant is newly certified by this control.

## Defect identities that preserve the flat limit

For the current prism use the positive branch quantities

    B=sqrt(n²-a²), c=sqrt(1-s²), q=a c+B s,
    T=B c-a s=sqrt(n²-q²), R=sqrt(1-q²).

The normalized born angular derivative is

    G = V0(B0+V0)/[(T+R)cR].

Direct interval evaluation loses the shared initial beam and glass
dependence. Instead maintain the stable incoming difference da=a-a0 and
form

    e=q-a0=da-a s²/(1+c)+B s,
    x=e(q+a0),
    db=B0-T=x/(B0+T),
    dr=V0-R=x/(V0+R).

An independent exact formula for db is

    db=da(a+a0)/(B0+B)+B s²/(1+c)+a s.

The kernel intersects both db formulas and four enclosures of G:

    G = [1+(db+dr)/(T+R)] [1+dr/R] [1+s²/(c(1+c))],

    G = 1 + {db V0+x[1+T/(V0+R)]+R(T+R)s²/(1+c)} / [(T+R)cR],

the direct expression, and, when its denominator is interval-positive,

    G = [1+dr/R]/[c(1-k)],
    k = x[1/(B0+T)+1/(V0+R)]/(B0+V0).

The last denominator is exactly (T+R)/(B0+V0); the interval guard avoids
dividing by an enclosure that crosses zero. Every defect vanishes when
all current and upstream effective wedges vanish. The resulting born
ratio is exactly [1,1], even for a broad hardware and beam box. Setting
only this prism's wedge to zero does not imply the flat limit when
upstream wedges remain nonzero.

The outgoing ray, source multiplier, centered position, physical margins,
and affine geometry vertex calculation are otherwise identical to
`broad_wedge_geometry_monotone.py`. Ki increases with n and |a0|, so its
physical interval is bounded by endpoint evaluation, retaining the native
literal binary64 glass endpoint through its exact rational enclosure.

## Complete state-box controls

The effective wedge cube is |si|<=7/80, which contains every physical
wedge angle of magnitude at most five degrees and every rotor state.
Each of four declared hardware boxes uses the complete Cartesian product
of four equal intervals per effective wedge, hence 64 cells. These are
derivative enclosures over continua, not sampled optical cases.

For n1,n2,n3 in [1.3,1.8], d in [50,200], gap in [2,15], source in [-5,5]
and initial beam sine in [0,sin(25 degrees)/2], the certified gain windows
are approximately

    [0.695029819,1.676958409],
    [0.657902545,1.596765326],
    [0.551310293,1.473894762].

The source window is contained in [0.622836775,1.131203596]. Applying the
separately proved arbitrary-phase native four-column Gram bound .72 and
rotor-column mean square bound 211/400 gives

    q <= 0.957154633416893 < 0.96.

The same box with the earlier combined normalization has q>1.22. This
is a complete fixed-fiber contraction certificate for the declared beam
subrange under the sampling hypotheses of `direct_slope_contraction.py`.
The source equation is solved as a clipped monotone scalar inverse;
source affinity is not assumed after the atan response transformation.

At the declared fixed hardware n1=n2=n3=1.8, d=100, gap=6, beam=25 degrees,
the bound is q<0.744. Both normalizations give the same result there,
as expected when the normalization factors are fixed.

The entire upper beam half remains inconclusive in one box. A requested
remaining cover cell, n1 in [1.3,1.8], n2,n3 in [1.55,1.8], and beam sine
in [3 sin(25 degrees)/4,sin(25 degrees)], improves from q>1.96 to
q>1.70 but remains inconclusive. These negative controls are retained.
They are not evidence of inverse failure.

The control also verifies seven exact symbolic identities, the exact
wide-box flat born ratio, a normal flat physical-gain formula, unchanged
source/physical-margin/denominator enclosures for every state cell, and
the hashes of earlier certified kernels. Both `harmonic_physical_init`
and `practical_bound_route` independently audited the new algebra and
column scaling. The former additionally audited the complete new kernel.

The control supplies no full-beam hardware cover, no finite inverse
arithmetic budget, no widened-wedge full-record residual certificate,
and no solution of the outer hardware or rotor selection problem.
