> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROBUST_GEOMETRY_RETURNS_V25_2026_09_27.md)

# Robust geometry edges from approximate upstream returns

September 27, 2026. New v25 work; frozen v1-v24 remain unchanged. All
computations here are free identities, rational whole-domain envelopes or
unrelated generic controls. No optical or rotor state, observation,
derivative, expression or forward/inverse call is numerically evaluated.

The exact-return rank theorem has a quantitative open-neighborhood version.
Two declared row pairs need only return their upstream effective face sines
approximately. Explicit leakage bounds then preserve a nonzero determinant
of the original hardware-dependent geometry edges. The hypotheses concern
actual rows of the same unknown candidate; they do not assert that every
200-sample scan supplies those pairs.

## 1. Scope, coordinates and predecessors

Use the original prism order and full native indices, beam, geometry and
source ranges, with all three wedge magnitudes at most seven degrees.
Within each transverse axis write s=(s1,s2,s3) for the effective face
sines. The established seven-degree branch proof holds on the entire
independent outer cube |s_j|<=1/8, with beam tangent at most15/32.
Consequently all hybrids and coordinate segments used below are on that
same smooth transmitted branch. This global cube fact is essential; no
corresponding arbitrary mixed-coordinate fifteen-degree assertion is made.

With original distance/gap/source coefficient columns D,J,K, set

    U=D/K=tau3/(M1*M2*M3),
    V=J/K=tau1/M1+tau2/(M1*M2), tau_i=b_i/v_i.       (1)

These are functions of unknown candidate hardware, not measured ray
directions. The source and both affine geometry coordinates are eliminated
from these ratios by the original exact affinity; glass and beam remain.
The fourteen nonlinear coordinates and four affine coordinates are not
fixed to known numerical values. Hardware is common when comparing rows
of one candidate; another candidate may have different hardware.

`HARDWARE_WEIGHTED_AFFINE_RANK_V24` already proves the moving-source Schur
and edge identities. `NORMALIZED_GEOMETRY_EDGE_V25` proves the exact-return
responses

    terminal: |Delta U|>(64/605)|Delta s3|, Delta V=0,
    middle:   |Delta V|>(8/55)|Delta s2|,              (2)

under the stated upstream equalities. Older finite-return and paired-axis
clock arguments are credited there and in `PHASE_FREE_RETURN_COVERAGE_V25`.
The new contribution here is an explicit perturbation budget for (2),
using whole-native-seven-degree derivative bounds and a correlated
two-edge determinant estimate. It is not new affine elimination or an
assumption that frequencies have already been recovered.

## 2. Cancel outgoing vertical denominators before bounding

Use the local notation B,c,q,T,R,b,v,Delta,M of the companion theorem.
Put P=1/M and W=tau/M=b*T/(B*R). Source/angular reciprocity and the
frozen contact identities give, for the direction map b=f(a,s),

    f_a=P, f_s=v*Delta/(c*R),
    P_a=Dcontact*T^3/(B^3*R^3),
    P_s=Ccontact*Delta*T^2/(c*B^2*R^3),
    W_a=T^2*c/(B^2*R^3)-b*s*n^2/(B^3*R),
    W_s=Delta*T/(B*R^3)+Delta*b*q/(c*B*R^2).         (3)

The last two identities use R*v+b*q=c, q*B-a*T=n^2*s and Delta=T-R.
They retain cancellations that would be lost by independently bounding
tau/M and their derivatives through factors of v. Signed contacts need
not be positive. The frozen seven-degree bounds are
|Ccontact|<3/5 and |Dcontact|<37/256. The latter sharper constant is the
short independent identity proof in
`SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md`;
the original response-ratio author note itself states the weaker1/5.

For stages i=1,2,3 use these rational envelopes:

    incoming |a| <= A_i = (7/16,7/12,3/4),
    glass B > B_i = (6/5,8/7,21/20),
    exit R > R_i = (11/15,9/16,1/5),
    exit |q| < Q_i = (2/3,13/16,125/128),
    outgoing |b| < b_i = (7/12,3/4,29/32),
    |tau| < t_i = (7/9,8/7,145/64), c>99/100.

Here the b_i and t_i are envelope constants, not evaluated physical
states. In addition

    Delta < delta_i = (19/20,17/16,4/3).             (4)

Indeed (R+delta_i)^2-T^2=2R*delta_i+delta_i^2-(n^2-1).
Using n<29/16, the three lower differences are41/3840,5/128,299/11520,
all strictly positive. Both quantities compared are positive.

Define k_i=1+A_i/(8B_i), c0=99/100 and the following rational caps:

    p_i = k_i*(1+Q_i/(8R_i)),
    z_i = delta_i/c0*(1+Q_i/(8R_i)),
    pa_i = (37/256)*k_i^3/R_i^3,
    ps_i = (3/5)*delta_i*k_i^2/(c0*R_i^3),
    wa_i = k_i^2/R_i^3
           + b_i/(8B_i R_i)*(1+(A_i/B_i)^2),
    ws_i = delta_i*k_i/R_i^3
           + delta_i*b_i*Q_i/(c0*B_i*R_i^2),
    w_i = t_i*p_i.                                  (5)

They bound P,f_s,|P_a|,|P_s|,|W_a|,|W_s|,|W| respectively.
For wa_i, use n^2/B^2=1+a^2/B^2. The bound for f_s uses v/R=c+qs/R.
All denominators are strictly positive by the original branch theorem.
No intermediate value or derivative interval has been computed.

## 3. Propagate the same shared chain

Let a_i be the outgoing sine after stage i and H_i=product_(r<=i)P_r,
with H_0=1. Then tau_i/(M1...Mi)=H_(i-1)*W_i. To bound derivatives
with respect to all three effective face coordinates, initialize
L_0j=T_0j=0 and Hbar_0=1, and use the rational recurrences

    L_ij=p_i*L_(i-1)j+z_i*1_(i=j),
    T_ij=p_i*T_(i-1)j
           +Hbar_(i-1)*(pa_i*L_(i-1)j+ps_i*1_(i=j)),
    Z_ij=Hbar_(i-1)*(wa_i*L_(i-1)j+ws_i*1_(i=j))
           +w_i*T_(i-1)j,
    Hbar_i=p_i*Hbar_(i-1).                           (6)

Thus L bounds |partial a_i|, T bounds |partial H_i|, and Z bounds the
normalized slope derivative. In particular U uses Z_3 and V uses Z_1+Z_2.
Exact rational evaluation of (5)-(6), which is only envelope arithmetic,
gives the simple uniform strict caps

    |partial_sj U| < (306,296,307)_j,
    |partial_sj V| < (14,10,0)_j.                    (7)

The final zero is an exact dependency, not a rounded small derivative.
The unrounded upper values are below306,296,307 and14,10 respectively;
the companion report saves each exact fraction. Also, the frozen K>3/8
and |D|<145/64 imply

    |U|<145/24, hence |U(s')-U(s)|<145/12.           (8)

Bounds (7) are derivatives only in effective face coordinates at fixed
candidate hardware. They are not derivative bounds in all fourteen
nonlinear coordinates and do not justify transporting an optical value
between different glass or beam candidates.

## 4. Near-return determinant with explicit leakage

Take a terminal row pair e and a middle row pair f of the same candidate.
Each pair uses one axis, but the two pairs may use different axes. Suppose

    terminal e: |Delta s3|>=t,
                |Delta s1|<=epsilon1, |Delta s2|<=epsilon2;
    middle f:   |Delta s2|>=u, |Delta s1|<=epsilonM.   (9)

The terminal coordinate on f is unrestricted. All bounds must concern
the same selected axis within that edge. The phase-free clock theorem
can supply upper errors valid on both axes and a target lower on at least
one axis; axes may then be chosen separately for e and f.

Set alpha=64/605, beta=8/55 and

    A=alpha*t-306*epsilon1-296*epsilon2,
    B=beta*u-14*epsilonM,
    E=14*epsilon1+10*epsilon2,
    H=145/12,
    Delta_rank=A*B-E*H.                             (10)

A smaller independently proved H may be used, for example the minimum
of145/12 and306*d1+296*d2+307*d3 when d_j upper-bound the middle-edge
absolute face changes. No midpoint or separately selected hardware copy
may supply that bound.

If A>0,B>0 and Delta_rank>0, then

    |det((Delta_e U,Delta_e V),(Delta_f U,Delta_f V))|
       >=Delta_rank>0.                             (11)

Proof: replace the terminal second endpoint's first two face coordinates
by those of its first endpoint, retaining its third coordinate. This
hybrid is inside the full seven-degree cube. The exact terminal theorem
and (7) give |Delta_e U|>=A and |Delta_e V|<=E. Similarly change only
the middle second endpoint's first coordinate to obtain
|Delta_f V|>=B; its third coordinate is irrelevant to V. Finally use
|ad-bc|>=|a||d|-|b||c| and (8). No sign alignment of the two desired
increments, wedge amplitudes, frequencies or source positions is assumed.

The original source-eliminating edges satisfy

    v_e=K_i*K_j*(Delta_e U,Delta_e V),
    |det(v_e,v_f)|>(81/4096)*Delta_rank.             (12)

Repeated endpoints simply repeat their positive gain factor. A zero
target or failed allowance returns unresolved, not a singularity claim.
Exact equality Delta_rank=0 survives; the strict gate cannot exclude it.
When t=u=1/7 and all three upstream errors are at most1/1000000,
the rational bound in(10) is positive. This illustrates a nonzero
perturbation allowance, not the existence of those return rows in a scan.
The separate clock author supplies a thin open speed-family specialization
without evaluating physical rotor values.

With positive weights and at least one selected row on each axis,
the v24 edge-Schur formula converts a uniform positive bound(12) into
four-affine rank and a conditional Gram floor. If the useful axes can
switch across the candidate cell, sum the four squared edge minors;
at least one has the bound, so the sum does too. The fixed pairs and
their premises must hold throughout that cell. Rank does not by itself
exclude a data record or localize the fourteen nonlinear coordinates.

## 5. Exact generic interface and failure controls

The companion experiment exposes `near_return_certificate` for exact
rational inputs t,u,terminal upstream caps,middle first-coordinate cap,
and optional middle-coordinate difference caps. It reconstructs (10)-(12),
uses strict inequalities, and marks all actual-source and row-premise
provenance false. It is an arithmetic theorem checker, not an optical
row/clock authentication interface. Fresh replay binds all its caller
arguments and typed fields; no numerical proposer is trusted.

Distinct generic rectangle controls enumerate possible signed edge
orientations and show the determinant lower is attained for the abstract
entry-box relaxation. When A*B<=E*H, an explicit unrelated rank-one
matrix can satisfy those relaxed bounds. Such a failure does not exhibit
an optical ambiguity or disprove rank of an actual candidate. Corrupted
bounds, Boolean aliases, zero targets and strict equality are retained or
refused. The controls also reconstruct (3), all scalar rational envelopes
and the full chain(6), without importing an optical evaluator.

## 6. Primary context and remaining physical obligation

The retained author-hosted Boyd and Vandenberghe, *Convex Optimization*
(2004), Appendix A.5.4, printed648-649 (PDF662-663), was read for its SVD,
Gram-eigenvalue and operator-norm statements:
https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf .
For a nonsingular two-by-two edge matrix these facts imply
sigma_min>=|det|/||matrix||_F, connecting a determinant margin to a
quantitative rank floor. The specialized entrywise perturbation(10) is
proved directly here; no external perturbation theorem or global inverse
theorem is invoked. No new download or whole-book read is claimed.

The new physical consequence is that the exact-return geometry-rank
condition survives explicit upstream mismatch on the full seven-degree
hardware prior. Whole-cell return-premise verification and a useful
observed-data residual gap remain separate requirements. This does not
claim universal clock coverage, all-active uniqueness, full18 recovery,
5-7-degree blind initialization robustness or useful global runtime.
