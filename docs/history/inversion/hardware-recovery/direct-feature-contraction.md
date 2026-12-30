> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/DIRECT_FEATURE_CONTRACTION_2026_09_22.md)

# A global physical chart for five direct scan features

The selected direct-data feature map is uniformly close enough to the
identity to give a contraction over the full glass, geometry, source and
beam prior. The wedge restriction is explicit. At signed wedge sines
|A_i|<=1/160, the certified Euclidean contraction bound is
**q<=0.652224271**. At |A_i|<=1/80, it is **q<=0.948900193**. These are
about0.358 and0.716 degrees respectively. Zero wedges are included.

Every glass varies from1.3 through the exact stored binary endpoint1.8,
distance from50 to200, gap from2 to15, each source position from-5 to5,
and both independent beam angles from-25 to25 degrees. The bound covers
every rotor state and every sample time. It does not require a nearby
hardware center or treat finite-record fitted features as flat Taylor
coefficients.

This result eliminates five coordinates constructively at each fixed
choice of seven free hardware parameters. It does not select those seven
parameters, establish full-record compatibility, or claim true hardware
accuracy.

## Physical coordinates and the direct feature map

Fix free parameters h=(n1,n2,n3,d,g,t_x,t_y). Let the five flat coordinates
be z=(Cx,Cy,lx1,lx2,lx3): two zero-wedge output constants and the three
X-axis leading coefficients. The observable hardware formulas give

    A_i = lx_i/Gxi(Cx),
    px = Cx - fixed_x_offset(h),
    py = Cy - fixed_y_offset(h).

Each Gxi is affine in Cx and is at least160/13 on the physical prior. The
physical domain at fixed h is the compact convex polytope

    |Cx-fixed_x_offset| <= 5,
    |Cy-fixed_y_offset| <= 5,
    |lx_i| <= Amax*Gxi(Cx).

The selected feature extractor fits a constant plus three real
cosines/sines on the200 native sample times. It keeps all four X features
and only the Y constant. For the physical leading polynomial P1,
extraction gives exactly z. For the full physical scan F,

    Phi_h(z) = z + extraction(F-P1).

The nonlinear term is evaluated through the same physical hardware. It is
not replaced by free polynomial coefficients or an assumed Taylor readout.

The sampling certificate requires candidate absolute speeds between0.2995
and3.5005 Hz, with distinct absolute speeds separated by at least0.499 Hz.
It holds for every phase choice. A true speed family with min|N|>=0.3,
max|N|<=3.5 and absolute-speed gaps>=0.5 satisfies this after component
speed errors<=0.0005 Hz. Signed separation alone is insufficient here.

## Retaining the physical derivative structure

At fixed h, with ki=sqrt(ni^2+(ni^2-1)*t_x^2),

    dA_i/dlx_i = 1/Gxi,
    dA_i/dCx = A_i*(ki-1)*t_x/(ki*Gxi),
    dpx/dCx = dpy/dCy = 1.

Ten exact symbolic controls verify these source/gain identities. Interval
AD of the degree-two wedge-homotopy coefficient bounds D(F-P1) with
respect to the three actual wedge sines and the source position. The
integral remainder and parameter differentiation commute on the certified
compact box. No forward optical sample is generated.

Let ax_i,ay_i bound the two axes' wedge derivatives, px,py bound their
source derivatives, and bi bound |dA_i/dCx|. With gi a valid lower bound
for Gxi, the physical defect derivative rows in z are bounded by

    Rx = (px+sum ax_i*bi, 0, ax1/g1, ax2/g2, ax3/g3),
    Ry = (sum ay_i*bi, py, ay1/g1, ay2/g2, ay3/g3).

The second row includes the X-constant effect on Y through the shared
wedges. Its denominators come from the X beam, while ay may come from any
independent Y beam. Equating the two beams would not be a valid bound.

The normalized real design Gram is at least gamma=0.72. The entire X
feature extractor has norm at most sqrt(2/gamma); the Y constant row has
norm at most1/sqrt(gamma). Therefore

    ||D(Phi_h-I)||_2^2 <= (2*||Rx||_2^2+||Ry||_2^2)/gamma.

The three X linear features are controlled collectively, so no spurious
factor from bounding three output rows separately is introduced. All
feature coordinate scales here equal1.

## Complete finite covers

The |A|<=1/160 certificate uses36 boxes covering the five coordinates
(n1,n2,n3,d,g). The |A|<=1/80 certificate uses181 boxes. Each geometry box
uses eight contiguous positive beam-sine intervals and all64 independent
X/Y pairs. Exact rational volumes, containment and pairwise disjoint
interiors independently verify that the geometry boxes cover the entire
prior, rather than a collection of selected examples.

Negative beams follow by reflecting the one-axis identity
F(-A,-p,-sigma)=-F(A,p,sigma). The absolute wedge/source derivatives are
unchanged. Since each bound already permits all signed A and p, this
reflection remains valid with shared physical wedges and independent
beam signs. Every source and wedge interval is retained intact, and every
rotor state lies in[-1,1]. All physical branch margins remain positive.

An independent root-agent audit passed the derivative construction and
feature norm. A separate exact aggregation audit recomputed all2304 and
11584 beam-pair bounds, checked beam contiguity and the full geometry
cover, and recovered the stated maxima. The final controls also compare
the collective norm formula with the independently implemented sampling
certificate.

## What contraction proves

For a fixed h and a feature target y, let Omega_h be the physical polytope.
The projected map

    T(z) = projection_Omega_h(y-extraction(F-P1)(z))

is, with exact evaluations and projection, a Euclidean contraction with
the certified q. It has one fixed point,
and every feasible initialization converges to it. If y is the feature
vector of a physical member of the same fiber, that member is the fixed
point. Perturbed features give the usual error bound
||feature perturbation||/(1-q).

For an arbitrary target and arbitrary choice of h, the projected fixed
point may lie on a constraint boundary and need not fit the target
features exactly. Even an exact feature fit does not by itself bound the
remaining scan residual. Those existence, remaining-hardware and
full-record compatibility questions must stay separate.

## Files and reproduction

The implementation is
[`direct_feature_contraction.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/direct_feature_contraction.py).
The sampling theorem is in
[`native_feature_chart.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/native_feature_chart.py).
Final reports are
`experiments/results/constructive_turbo_2026_09_22/direct_feature_a160_final.json`
and `direct_feature_a80_final.json` in the same directory. They retain
every interval axis box, worst beam pair, cover geometry and source hash.
The original weaker-Gram reports are historical comparison bounds.

A separate source-first construction improves the inner algorithm: exact
clipped source elimination leaves a three-wedge contraction with
q<=0.803148672 at Amax1/80, using the same completed cover. See
[`SOURCE_FIRST_CONTRACTION_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_FIRST_CONTRACTION_2026_09_22.md).
It is a different projected map and has its own noise bound. An attempted
five-feature refinement to q<0.8 stopped at its500-box evaluation cap with
an incomplete cover; its partial bounds are not a stronger global result.

Run `experiments/direct_feature_contraction_control.py` with the declared
wedge denominator, Gram bound18/25 and a saved geometric seed cover to
reproduce a final certificate. A seed is used only for its geometric
partition, which is verified exactly; every accepted final axis bound is
computed anew. There were no optical observations, fitted hardware cases
or recovery campaigns.
