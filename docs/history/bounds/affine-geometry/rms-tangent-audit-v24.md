> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RMS_TANGENT_INDEPENDENT_AUDIT_V24_2026_09_27.md)

# Independent audit of the moving tangent RMS source

The v24 tangent compiler and proof are sound within their declared scope.
This audit reconstructs the support-plane identity, inspects the actual-source
wrappers statically and uses distinct exact generic systems. It never runs an
optical numerical API or instantiates an optical observation.

For r=Cx-b, the exact expansion about an arbitrary anchor a gives
f(x)=f(a)+2(C^TW(Ca-b)).(x-a)+(x-a)^TG(x-a). Minimizing the linear term over
the whole cube yields c-a^TGa-||2(Ga-h)||_1. This is a lower bound even at
a poor anchor or singular G. At a cube KKT optimizer, the support plane
touches the minimum. Rational anchors approximate a real optimum on the
compact cube, so strict fixed-coefficient gaps are retained. Combining this
with the earlier axis-weight separation does not prove that one anchor or
one finite anchor list works uniformly over every nonlinear cell.

This is the same pointwise convex duality already used by earlier profiles.
The distinction from a common fixed row dual is its dependence on the actual
shared nonlinear coefficients. The v23 Gram determinant already shares that
dependence. V24 specifically removes the ridge charge and matrix inverse and
collects gradients before taking their absolute-value support.

The audit uses a different rank-three polynomial family with four rows:

    C = ((1,0,0,0),(q,1,0,0),(0,q,1,0),(0,0,q,0)),
    b = (-q^3,q^2,-q,1), q in [-1,1].

Each of the three nonzero column inner products with b vanishes identically.
At anchor zero the exact profile is 1+q^2+q^4+q^6. At q=1 with x=(0,1,1,0)
and q=-1 with x=(0,1,-1,0), the residuals are (1,0,3,0) and (-1,0,-3,0).
Thus zero lies in the convex hull of this genuinely variable affine family,
and no single fixed row functional strictly separates it. The collected
tangent excludes the whole interval at original N=11 and eta_x=1/8, with
surplus lower bound 53/64. Multiplying b by q^2-1/4 gives two exact interior
fits while the outer endpoints exclude; the complete-cell test retains them.

A separate dense six-row system has unequal axis weights, a translated box,
original N=19 and 27 prescribed KKT anchors. The residuals are independently
constructed from the desired gradient, not obtained from the author oracle.
For each anchor, the exact minimum calculated from original residual sums
is enclosed by the tangent certificate. At a different nonoptimal anchor,
81 exact cube values dominate the independently reconstructed lower bound.
The tests preserve sparse row keys and do not replace N with selected rows.

Collection retains every original operation as a prefix. Cancellation inside
the four gradient polynomials is performed before abs(g)=max(g,-g), with
bounded exact expansion and whole-node atoms. A resource failure retains the
complete grouped form. A canceled or unused source domain is still checked.
The original noise budget is subtracted once after the weighted residual
sum; zero weights and rank deficiency do not introduce divisions.

The independent symbolic source fixture uses six samples and a distinct
four-row order, unequal weights and a nonzero anchor. Fresh reconstruction
retains original clock/output indices, all fourteen nonlinear inputs and the
full four-affine native box, including attached narrowed bounds and extra
constraints. Formal targets and RMS inputs are never assigned values.
The future numeric wrapper is reviewed statically: it verifies the original
source, full cell, row-keyed data, resource settings and, in data mode,
the exact original-RMS cap before enclosing the complete tangent. Source
compilation alone supplies neither physical existence nor optical exclusion.

No correctness defect was found. Generic controls establish implementation
and algebraic behavior; they do not establish a useful optical cell width,
global confinement or an angular initialization tolerance.
