> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/prefix_amplitude_README.md)

# Ordered amplitude cuts with negative increments retained

This version strengthens the295 previously certified native rotor/glass
amplitude constraints. The record, exact ideal clock, thresholds and broad
original18-parameter prior are unchanged. No generating parameters or fitted
values enter the derivation.

For the normalized positive transmitted branch of prism i,

    Delta_i=D_i-E_i,
    ng_i-1<=Delta_i<=sqrt(ng_i^2-1).

The lower bound follows from Delta_i=(ng_i^2-1)/(D_i+E_i) and
D_i+E_i<=ng_i+1. The upper bound follows from
Delta_i^2+2E_i Delta_i=ng_i^2-1. Both preserve the critical closure and
zero-wedge cases.

Reflect an axis by sigma and put r_i=sigma*s_i. Its signed direction
increment has the upper bound

    r_i Delta_i <= f_i(r_i),
    f_i(r)=sqrt(ng_i^2-1)*max(r,0)+(ng_i-1)*min(r,0).

In particular, a negative face contributes a negative bound instead of being
discarded. Retain the actual physical prism order and define

    B0=sigma*sin(beta_axis),
    Bj=B0+sum_(i<=j) f_i(r_i), j=1,2,3,
    Z=max(B0,B1,B2,B3).

Every reflected prefix horizontal ray, including the incoming beam, is at
most its corresponding Bj and hence at most Z. The previous exact affine
amplitude implication `Z<=z -> sigma*Y<=U(z)` therefore applies unchanged.
Each original record-derived threshold supplies the strict necessity
`Z>threshold`. A compiler may retain the safe closed inequality
`Z>=threshold`.

This is always at least as strong as the earlier positive-only sum. If
`oldZ=B0+sum_i sqrt(ng_i^2-1)*max(r_i,0)`, then

    oldZ-Bj=sum_(i>j) sqrt(ng_i^2-1)*max(r_i,0)
             -sum_(i<=j)(ng_i-1)*min(r_i,0) >=0.

Taking the maximum over j proves `Z<=oldZ`. No prism permutation is treated
as a physical symmetry.

`prefix_amplitude_certificate.json` binds the actual record and every proof
source, including the previous threshold derivation. The API is
`prefix_amplitude_cuts.verify(record,certificate)` and
`select_ports(record,certificate,indices)`. The latter replays before
returning ports. Serialized coefficients are exact rational strings.

The native expression needs no optical-state decision variables. A DAG can
use `(r+abs(r))/2`, `(r-abs(r))/2` and
`max(a,b)=(a+b+abs(a-b))/2`. It must form the prefixes in physical order0,1,2.
Safe native envelopes are `ng-1 in[.3,1]`, each negative part in[-1/3,0],
`Bj in[-.5-j/3,.5+j/2]`, and the final maximum in[-.5,2].

Seven exact algebraic identities and four certificate tamper controls pass.
An abstract signed-face control distinguishes the inequalities: the earlier
sum exceeds0.18 while the ordered maximum is below0.10. That control makes
no claim of a compatible optical system.

Rigorous interval evaluation retains the independently recovered saved
candidate at all295 ports. At139 ports the new bound is provably smaller;
the largest reduction is approximately0.106. The candidate is read only
by this final retention control and never sets a theorem constant or search
prior. These pointwise comparisons are implementation controls, not an
additional full-prior exclusion count.

The certificate and compiler bounds have been handed to the native interval
graph task for matched-cover testing. No global1/1000 recovery claim follows
from this mathematical strengthening alone. All previous source and evidence
files remain unchanged.
