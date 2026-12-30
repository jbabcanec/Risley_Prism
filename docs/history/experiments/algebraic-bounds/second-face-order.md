> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/second_face_order_README.md)

# Second-face monotonicity on qualified comparison boxes

This proof concerns the independent-axis scalar optical map. It retains the original native prior, all eighteen unknown parameters, and every physical face branch. It does not prove global recovery or unrestricted monotonicity on the whole native prior.

The source-bound X record proves the second and third normalized normal exit roots exceed `1/6` and `2/5`. When two compatible endpoint face triples are componentwise ordered, the scalar optical order-box argument retains these root floors throughout their comparison box. The separate `qualified_order_ports.py` theorem can establish the same premises for additional individual Y ports; both endpoints must qualify. These root-floor transfers concern comparisons between actual observations, not wedge-removal homotopies.

`comparison_direction_caps.py` then gives absolute air-horizontal bounds `(4/5, 24/25, 15/16)` after the three prisms. The proof domain is the reflected five-dimensional rectangle

```
x1 in [0,4/5], x2 in [-24/25,24/25], x3 in [-15/16,15/16],
n2,n3 in the original binary64 [1.3,1.8] bounds.
```

Reflection loses no physical branch. The independent air coordinates enlarge the physical comparison set. A rejected chart cell is removed only when exact interval intersections prove it contains no ray satisfying the necessary optical equations.

For one stage with incoming horizontal `x`, outgoing horizontal `u`, and glass index `n`, define `B=sqrt(n²-x²)`, `v=sqrt(1-u²)` and

```
delta = sqrt((B-v)²+(u-x)²) = D-E >= n-1 > 0,
c = (B-v)/delta,             s = (u-x)/delta,
q = (B*u-x*v)/delta,         E = (B*v+x*u-1)/delta.
```

The exact kernel intersects these equations with the native face, root, direction and gain bounds. The chart has no division by a vanishing exit root. All relevant ray vertical components have positive lower bounds.

For a transported perturbation use `H=(dP/dx)*v_in³`. Its exact stage transport is

```
H_out = K*H_in + J*(P+3*g) + R + distance,
K = B²*E²*v/(D²*v_in³),
J = -s*(n²-1)*(q²*v/D³ + c/(D*(D+E))),
R = 3*n²*E²*v/(B*D²),      g=x/B.
```

For the second face's own perturbation, `H2=gap-C2*(P1+3*g2)` with `C=B*(s*D+q*E*v)/D²`. Write `P1=Qbar1+gap*T1`. The stage-one gain and original beam/source bounds prove `|Qbar1|<181/20` without observations or a fitted candidate. Setting

```
M  = J3*A2 - K3*C2,
Lg = K3 + M*T1 + J3*T2,
```

gives the exact reduced expression

```
H3 = d + M*(Qbar1+3*g2) + gap*Lg + 3*J3*g3 + R3.
```

The enclosure minimizes over `d>=50`, the full symmetric `Qbar1` bound and `gap in [2,15]`, keeping the shared gap coefficient intact. Positive `H3` implies a strictly positive second-face output derivative because the horizontal ray derivatives and the face-angle derivative are positive on this comparison domain.

The recorded weighted cover has **112,081 nodes: 33,758 positive-derivative leaves, 22,283 nonphysical leaves, and zero pending cells**. This is coverage of an auxiliary ray rectangle, not a percentage of the native parameter prior. Every split retains both children. Exact rational volumes and paths detect omitted or overlapping leaf interiors.

The proof layers have distinct APIs:

- `second_face_air_probe.py` is the frozen exact dyadic interval kernel.
- `second_face_x_monotonicity.py` records and audits the original cover.
- `second_face_x_weighted_cover.py` changes only the continuation split priorities; its `verify` checks checkpoint integrity and can accept a valid partial checkpoint.
- **`second_face_x_certificate.py` is the positive theorem gate.** It requires a complete cover, zero pending cells, bound source/record hashes, and a fresh arithmetic replay of every terminal leaf. A partial checkpoint cannot verify as a monotonicity certificate.
- `check_second_face_x_certificate.py` runs the complete replay, serialization and negative controls. Its emitted controls file records completion of those checks.

The certificate keeps first-face monotonicity, temporal ordering and global recovery claims false. Those conclusions require their own separately bound proof composition. Candidate and truth parameters are not read by this derivation or its replay.
