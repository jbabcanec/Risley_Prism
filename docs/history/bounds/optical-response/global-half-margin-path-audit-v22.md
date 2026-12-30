> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_HALF_MARGIN_PATH_INDEPENDENT_AUDIT_V22_2026_09_27.md)

# Independent audit of the global half-margin comparison path

September 27, 2026. Root audit of the separate wide-angle agent's v22
path proof. No optical model or numerical rotor/source API is imported.
Only free symbolic identities, exact scalar bounds, and unrelated generic
piecewise-linear clamps are evaluated. The response constants are bound
to the separate half-response report and its independent audit.

The interval endpoints follow by inverse rotation at fixed q=+/-1/sqrt2.
Write a=q*c-T*s, B=q*s+T*c on c^2+s^2=1. With q and T fixed,
da/ds=-B/c. The outgoing b=q*c-R*s obeys db/ds=-v/c, so the
moving-boundary derivative is db/da=v/B. This independent derivation
explains the cancellation; independently bounding the two original
partial derivatives would lose it. The positive cosine branch follows
from (n^2-Q^2)(n^2-a^2)-Q^2*a^2=n^2*(n^2-Q^2-a^2)>0.
Native endpoint strictness and the half-margin input bound give positive
denominators. The convex direction identity is applied only after v>0.

Conditional interval endpoints are nonincreasing functions of incoming
direction with Lipschitz constant100/109. The first incoming direction
along the proposed path is monotone. For its second coordinate, either
the raw line moves opposite to both interval endpoints, in which case
endpoint feasibility keeps it inside throughout, or all three move in
the same direction, in which case the clamp is monotone. Constant raw
lines and fixed caps are included. Thus its total variation is exactly
the absolute endpoint displacement. This is an all-path argument, not
an inference from sampled knots.

The independent generic control uses nonparallel piecewise-linear moving
intervals, with different slopes on each of three time pieces. Every
crossing with a raw line or a fixed cap is found by exact rational
arithmetic. All234 endpoint pairs, including time reversals, smaller
fixed caps and a singleton cap, retain endpoints and interval membership
and have exactly the asserted second-coordinate variation. These are
unrelated scalar clamps, not optical or rotor trajectories. A separate
generic returning interval forces a constant raw third coordinate to
backtrack: its variation is positive despite identical endpoints. This
guards against extending second-coordinate monotonicity to the third.

The chain bound is therefore
TV(s1)=delta1, TV(s2)=delta2,
TV(s3)<=max(delta3,(1525/1308)*(3*delta1/2+delta2)).
The last derivative bound uses the moving-boundary cancellation before
taking absolute values. Equality/tie sets cause no missing branch: two
Lipschitz functions have equal derivatives almost everywhere where they
agree. With half-domain derivative caps(18,11,6), integration yields
the stated max cost and its linear bound(57/2,18,6). Exact reserves are
3/436 and1/218 in the first two rounded coefficients.

No defect was found. Both original endpoints must have all three
half-margins, the fixed same-system hardware must be retained, and all
faces must remain in their native fifteen-degree caps. The comparison
path need not follow the rotors. It proves neither convexity of the raw
segment nor a global inverse, physical existence, optical exclusion or
an initialization-error basin. An output-affine comparison needs the
pointwise second-coordinate bound; total variation alone cannot replace
that bound. Author source/report hashes and the separate response audit
are freshly checked and bound by the audit report.
