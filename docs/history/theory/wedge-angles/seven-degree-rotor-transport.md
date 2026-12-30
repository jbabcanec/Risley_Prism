> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_ROTOR_TRANSPORT_2026_09_27.md)

# Seven-degree rotor transport and conditional inner localization

September 27, 2026. New work after frozen v11. No optical state, record,
expression, derivative box, contractor, forward call or inverse trial is
evaluated. The controls use free identities, exact time moments and scalar
parameter-envelope arithmetic. They instantiate no optical observations.

The new seven-degree response caps give explicit forward transport under
unknown speed and phase changes, with the centered phase/speed correlation
retained. Combining that transport with the actual sign-design inverse
modulus localizes the five inner coordinates of every compatible nearby
outer candidate. This is not outer-coordinate identification or proof that
an exact fit exists at a chosen anchor.

Prior-art credit: OUTSIDE_PHASE_ENVELOPES_2026_09_17.md already proves
uniform amplitude-weighted phase Lipschitz bounds and weak-wedge ambiguity
on certified optical envelopes. The existing hardware.py already uses
midpoint-time speed/phase compensation and deterministic two-point floors.
Neither phase Lipschitz continuity, compensation, the two-point method nor
affine profiling is new here. The present additions are explicit constants
on the full seven-degree branch domain, exact native-grid centered moments,
and transport of the newly established finite-design inner inverse modulus.

## 1. Whole-domain forward bound in physical units

Fix the seven hardware coordinates and a native inner point
v=(A1,A2,A3,p_x,p_y), where A_j=sin(ax_j), |ax_j|<=7 degrees.
The rotors may change from r to r'. Speeds N_j are in Hz and phase offsets
ay_j are in degrees. All native speed/phase ranges, collisions and zero
wedges are retained. Put U=(49,44,56). The proved response bound is

    0<F_sj/d<U_j.

For either axis, the exact effective sine is A_j times the corresponding
cosine or sine of pi*ay_j/180+2*pi*N_j*t. Since both trigonometric functions
are 1-Lipschitz in radians and have range[-1,1],

    |Delta s_j(t)|<=|A_j| min(2, (pi/180)|Delta ay_j+360t Delta N_j|).

Integrating the position derivatives along the straight effective-sine
segment proves, for each time and both axes,

    |F(r',v;t)-F(r,v;t)|
       <=d sum_j U_j |A_j|
            min(2,(pi/180)|Delta ay_j+360t Delta N_j|).        (1)

The segment need not be a physical rotor trajectory. It lies in the
independent effective-sine cube on which the derivative bounds hold.
Unknown source, glasses, beams and geometry were retained in those bounds;
the compared systems in (1) have the SAME such coordinates. Hardware changes
are handled separately in Section4, not silently absorbed into this formula.

For an entire inner cell replace |A_j| by any proved cap abar_j. The uniform
rational choice abar_j=1/8 is valid because sin7<1/8; a tighter cell cap
may be used without changing the proof.
Equation (1) is zero for a zero wedge. Thus it cannot imply a positive lower
sensitivity for speed or phase, consistent with the earlier ambiguity results.
The cap at2 prevents the finite-difference bound growing without limit when
the phases separate by many turns. No phase unwrapping assumption is needed;
any fixed representative of the phase difference gives a valid bound.

## 2. Preserve centered phase before absolute values

Choose a time center t_c and define the signed difference in centered phase,
in degrees,

    zeta_j=Delta ay_j+360*t_c*Delta N_j.

For t in[t_min,t_max] and radius R_t=max|t-t_c|, (1) gives

    E_sup=d sum_j U_j abar_j
       min(2,(11/630)(|zeta_j|+360 R_t |Delta N_j|)),          (2)

using pi<22/7. Speeds and phases are not bounded independently until after
their signed compensation is formed. For a whole outer cell one must prove
the joint zeta and speed bounds over that cell. Replacing an arbitrary
speed/phase box by a smaller centered-phase box would be an unauthorized
restriction; transforming coordinates retains its original coupled bounds.

For N=200 samples on the exact grid t_k=k/20,

    t_c=mean(t)=199/40,    R_t=199/40,
    variance(t)=13333/1600,
    mean[(Delta ay+360t Delta N)^2]
       =zeta^2+1079973*(Delta N)^2.                         (3)

Consequently the maximum of the two axis RMS forward differences is bounded
by

    E_RMS=d sum_j U_j abar_j
       min(2,(11/630)*sqrt(zeta_j^2+1079973*(Delta N_j)^2)).  (4)

This follows by Minkowski across the three rotor contributions. Each rotor's
RMS phase drift is computed before summing; no unjustified cancellation
between different rotor columns is assumed. The squared phase drift identity
preserves cancellation between speed and phase within the same rotor.
The min with2 is valid because each single-rotor trigonometric difference has
both an RMS phase-drift bound and an independent pointwise bound2.

Formula (2) uses 360R_t=1791 on this grid. Exact center-phase compensation is
Delta ay=-1791 Delta N degrees, rather than-1800 Delta N: the last sample is
9.95seconds, whereas the nominal observation window ends at10seconds. This
is the exact discrete-grid version of the existing midpoint compensation.
With zeta=0 the RMS speed coefficient is strictly less than the sup speed
coefficient, since1079973<1791^2. This is a deterministic moment identity,
not a statistical rate or stochastic noise assumption.

Supplied clock discrepancies can be included in phase differences before
applying (1), with their own certified envelopes. A native floating time
array is not asserted to equal this exact rational grid. The same general
formulas hold on any supplied grid using its actual mean, variance and span.

## 3. Transport the conditional inner inverse between outer candidates

Let w0 be a fixed outer anchor: thirteen supplied coordinates with both-axis
sign coverage of margin tau at its rotor design. Let v0 be any native inner
point at that anchor. It need not fit the record. Let w be another native
outer candidate and v another inner point. Assume a proved uniform bound

    ||F(w,v)-F(w0,v)||<=E(w,w0)                             (5)

for every v in the relevant inner region, in the chosen full-record norm.
The rotor bounds above supply (5) when only rotors vary. Section4 explains
how a separate hardware bound completes it for all thirteen coordinates.

Write rho=||F(w0,v0)-Y|| and suppose ||F(w,v)-Y||<=eta. The triangle
inequality gives

    ||F(w0,v)-F(w0,v0)||<=rho+eta+E(w,w0).                  (6)

Apply the actual sign-design inverse modulus at the SAME anchor on the
left. For the maximum-coordinate norm across both axes,

    ||p-p0||_infinity+(d0*tau/50)||A-A0||_1
       <=(8/3)[rho+eta+E_sup(w,w0)].                       (7)

For tau=1/8 the wedge coefficient is d0/400. For the maximum of the two
axis RMS norms, if the anchor has m disjoint witnessing rows per orthant,
multiply the right side by sqrt(N/m). On the retained N200,m12 design,
this multiplier together with8/3 is less than11, so the corresponding
bound is at most11[rho+eta+E_RMS].

Only the anchor needs this sign-design premise for (7). Unknown candidate
rotors may be elsewhere in the native prior; a large transport bound then
makes localization weak or vacuous. Within the proved neighboring sign-design
class, every fiber has at most one EXACT zero-error inner fit to the same
full record. Setting rho=eta=0 in (7) gives Lipschitz dependence on outer
coordinates wherever such exact fits EXIST. With positive error allowances,
the compatible inner sets can contain multiple points; (7) gives an
additive-error bound, not uniqueness. The theorem does not assert that every
nearby outer fiber has an exact fit, nor that clipping a nominal
reconstruction produces a fit.

The error eta belongs to the actual candidate-record comparison; rho is a
separately certified anchor residual. Two eta-compatible points for the SAME
record use2eta. Arbitrary unrelated records need their own discrepancy term.
No record, residual or compatible point is instantiated in this work.

For a whole outer cell W, any bound E(W,w0) valid uniformly in (5) restricts
every eta-compatible inner point to the intersection of its native domain
with (7). The unknown outer coordinates remain free. This is a conditional
search-region reduction, not their recovery or calibration.

## 4. Hardware composition and profile sensitivity

A separately proved rowwise hardware bound can be added without changing
the rotor proof. Write w=(h,r), w0=(h0,r0). For the SAME inner v,

    F(h,r,v)-F(h0,r0,v)
      =[F(h,r,v)-F(h0,r,v)]+[F(h0,r,v)-F(h0,r0,v)].          (8)

The first bracket uses the hardware theorem at r; the second uses (1) with
anchor distance d0. Both bounds must hold over their full declared priors.
Their rowwise sums give a genuine thirteen-coordinate transport envelope;
sup or RMS norms can then be bounded. A hardware theorem for only a fixed
index or beam would not suffice. This note does not invent missing hardware
constants; the separate HARDWARE_TRANSPORT work supplies that ingredient.

For a fixed common compact native inner domain V, let

    P_w(Y)=min_(v in V) ||F(w,v)-Y||.

Uniform (5) implies |P_w(Y)-P_w0(Y)|<=E(w,w0). This familiar profile-
continuity step is credited to the existing global affine/profile work.
If a verified lower bound L0<=P_w0(Y) obeys L0>E(W,w0)+eta, the entire
outer cell W has no eta-compatible point. An anchor candidate residual is
an UPPER bound on its profile and must not be substituted for L0.

Neither forward continuity nor stable inner localization supplies a lower
bound on outer sensitivity. Different outer settings can be compensated
by inner changes or remain invisible at zero wedge. Whole-region exclusion
certificates, native-domain retention and a complete outer covering argument
remain separate requirements for blind full18 recovery.

Evidence: `experiments/seven_degree_rotor_transport_2026_09_27.py` and its
source-hashed report under `experiments/results/universal_attack_2026_09_27/`.
