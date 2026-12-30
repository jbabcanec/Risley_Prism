> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_INVERSE_2026_09_22.md)

# Exact positional gains and an angle transform for wider wedge recovery

`broad_wedge_inverse.py` encloses full nonlinear physical derivatives,
without subtracting or truncating a small-wedge Taylor series. Its input
is a hardware/beam/source box and three independent effective face-sine
intervals. It evaluates no optical observation or scan. Complete state
subdivision is allowed; a caller must prove that the cells cover the
declared effective-state cube.

The effective variables are `s_i=A_i u_i`. Enclosing their whole cube
supports ordinary native moving scans with arbitrary rotor phases; it
does not depend on a special rotor schedule or additional measurements.
The separate sampling/contraction theorem supplies its speed-separation
hypotheses.

## 1. Stable exact single-prism identities

Let `a` be the incoming air sine, `n>1` the glass index, and `s` the face
sine. On the certified positive optical branch define

```
c=sqrt(1-s^2),       B=sqrt(n^2-a^2),
q=a*c+B*s,          T=B*c-a*s,
R=sqrt(1-q^2),      Delta=(n^2-1)/(T+R),
U=a+s*Delta,        V=sqrt(1-U^2).
```

Here `U,V` are the outgoing air sine/cosine. If `P` is the incoming
position, `h` the glass thickness and `ell` the following air length,

```
Q=P+h*a/B,
M=1-s*q*Delta/(V*T),
P_out=Q*M+ell*U/V.                                    (1)
```

The source multiplier also equals `B*R/(V*T)>0`. Formula (1) preserves
`M-1` as a term containing `s`; it does not subtract two independent,
nearly equal interval ratios.

The derivatives used by the kernel are exact:

```
U_a = 1+s*q*Delta/(B*R),
U_s = Delta*(1+s*q/(c*R)),
M_a = -s*Delta/(B*V*T)
          * [T+q^2/R+q*U*T/(R*V)+q^2/T].                (2)
```

Write `Vin=sqrt(1-a^2)`. The vertical ratio is evaluated as

```
Vin/V = 1+s*Delta*(U+a)/(V*(Vin+V)).                    (3)
```

Thus the derivative of outgoing tangent with respect to incoming tangent
is `U_a*(Vin/V)^3`; at a flat face it is exactly one. Repeated flat-prism
vertical-cube cancellations are performed algebraically before interval
evaluation.

Define the contact-height coefficient

```
C=B/T*(s+q*R*V/T).
```

Then `M_s=-C*(U/V)_s`, and

```
(U/V)_s=Delta*(1+s*q/(c*R))/V^3.                       (4)
```

If a downstream response has position derivative `Z` and incoming-tangent
derivative `J`, the exact current wedge gain is

```
H=[Z*(ell-Q*C)+J]*(U/V)_s.                             (5)
```

The backward update is

```
J_previous=(Z*ell+J)*U_a*(Vin/V)^3
            +Z*[M*h*n^2*(Vin/B)^3+Q*M_a*Vin^3],
Z_previous=Z*M.
```

The full raw source derivative is the product of the three `M` factors.

## 2. Normalize distance before enclosing geometry

By default positions are propagated as `F/d`, sources as `p/d`, thickness
as `3/d`, and air lengths as `(g/d,g/d,1)`. This cancels the dominant
unknown distance in the final propagation exactly. The returned raw
wedge gains are `H_i/d`; the source derivative remains the dimensionless
`dF/dp`, because both position and source were divided by the same fixed
distance. The caller must retain these units when choosing feature scales.

All physical branch checks are performed over the supplied box: incoming
and outgoing vertical components, glass vertical components, exit TIR,
internal normal, forward exit direction, propagation denominator, and
positive source multiplier. An unresolved interval check is not a proof
that a physical point does not exist.

## 3. Remove the common final tangent amplification

At a fixed hardware/beam fiber let `a0` be the initial air sine,
`V0=sqrt(1-a0^2)`, and `B0j=sqrt(n_j^2-a0^2)`. Define the known
zero-source flat upstream offset, excluding the final distance term,

```
Bflat = (6+2*g)*a0/V0 + 3*sum_j a0/B0j.
```

Use the transformed response

```
W=atan(F/d-Bflat/d).                                  (6)
```

It remains strictly increasing in its own source pointwise. Source
affinity is lost; a clipped monotone scalar inverse replaces division
when the separate fitted-DC derivative margin is positive. Native
coordinate noise at most `eta` changes (6) by at most `eta/d`, since
arctangent has derivative at most one.

Naively multiplying a raw gain interval by `1/[1+(F/d-Bflat/d)^2]`
discards the desired dependence. The kernel instead preserves the final
outgoing-angle derivative and the small upstream position derivatives.

At the last exit let `e` be the normalized exit position minus the
zero-source flat upstream offset. Then

```
F/d-Bflat/d=U/V+e,
D=V^2+(U+V*e)^2 = 1+2*U*V*e+V^2*e^2.                (7)
```

The identity `U^2+V^2=1` is applied before interval evaluation. If
`theta_i` is the outgoing ray-angle derivative with respect to effective
wedge `s_i`, and `e_i` the exit-position derivative,

```
W_i=(theta_i+V^2*e_i)/D,
W_(p/d)=V^2*(dF/dp)/D.                               (8)
```

The large final `1/V^2` never appears in the wedge numerator.

For completeness, the forward derivative recurrence is as follows. Let
`theta_i` and `P_i` be incoming angular and position derivatives. Put

```
angle_transfer=U_a*(Vin/V),
angle_wedge=Delta/(c*R),
small=(M*h*n^2/B^3+Q*M_a)*Vin.
```

For prism `j`, with `own=1` if `i=j` and zero otherwise,

```
theta_i_new=angle_transfer*theta_i+own*angle_wedge,
exit_small_i=M*P_i+small*theta_i,
P_i_new=exit_small_i
          +(ell*theta_i_new-own*Q*C*angle_wedge)/V^2.
```

At the final unit-length normalized propagation, the numerator of (8) is
formed directly as

```
theta_i_new+V^2*exit_small_i-own*Q*C*angle_wedge.
```

It is not obtained by enclosing `P_i_new` first and then multiplying by
`V^2`.

## 4. Preserve the flat-offset subtraction

The kernel also avoids subtracting two large independent position
intervals in (7). It tracks the flat zero-source position `Pflat`, the
defect `eP=P-Pflat`, and the incoming air difference `da=a-a0`.
Initially `Pflat=6*a0/(d*V0)`, `eP=p/d`, and `da=0`.

For each prism, with normalized thickness `h=3/d`,

```
flatQ=Pflat+h*a0/B0,
tg-tg0=da*[1/B+a0*(a+a0)/(B*B0*(B+B0))],
Q=flatQ+eP+h*(tg-tg0),
exit_defect=M*eP+(M-1)*flatQ+M*h*(tg-tg0).
```

The outgoing difference is `dU=da+s*Delta`, and

```
tout-t0=dU*[1/V+a0*(U+a0)/(V*V0*(V+V0))].
```

Update `eP=exit_defect+ell*(tout-t0)` and
`Pflat=flatQ+ell*t0`. The last `exit_defect` is exactly the `e` in (7).
These are exact identities, not paraxial approximations.

## 5. Remove the own-glass amplitude before interval propagation

The optional `glass_gain_normalized=True` divides wedge column `i` by
its own `n_i^2-1` when that derivative is created. In (4) and the own-wedge
angular derivative, replace the numerator `Delta` by `1/(T+R)`. All
later sensitivity propagation is linear in that column; the physical ray
and source multiplier themselves are unchanged. This exactly returns
`H_i/[d*(n_i^2-1)]` and `W_i/(n_i^2-1)`.

Consequently a cell's midpoint gain `ci` corresponds to the actual
fixed-hardware coordinate `v_i=(n_i^2-1)*ci*Ai`. The actual glass factor
must be used; it is not frozen at a hardware-cell midpoint. This cancels
the largest glass-amplitude variation before interval evaluation, rather
than dividing an already broad derivative window. Source-coordinate units
and source gains do not change. The default option remains unnormalized
in glass, and the prior diagnostic below uses that default.

## 6. Controls and current scope

Subsequent result: the combined monotone/geometry implementation completed
the full five-degree hardware cover. See
[BROAD_WEDGE_RELEASE_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_RELEASE_2026_09_22.md).
The single-fiber control below remains a kernel diagnostic, distinct from
that complete 637-leaf proof and its independent audit.

`experiments/broad_wedge_inverse_control.py` verifies 48 exact local
interface identities with SymPy, including both signs and flat limits.
Separate symbolic identities check the centered recurrence and angle
denominator/derivative cancellation. Closed-form flat normal gains verify
raw, normalized-distance and angle units, and exact unit source gain.
No optical trace or observation is evaluated.

`harmonic_physical_init` independently audited the implemented centered
position/air-difference invariants, final upstream offset, angular and
position sensitivities, contact term, unit-length numerator, backward
tangent conversion, and `p/d` source normalization. All passed. Its
separate general rational identities modulo the circle constraints also
check `U_a` and `M_a`, beyond the local fixtures here; see
`EXACT_MONOTONE_WEDGE_KERNEL_AUDIT_2026_09_22.md`.

A complete eight-cell effective-state cube control uses
`|s_i|<=7/80`, which rigorously contains every wedge through five degrees.
For the declared difficult fiber `n_i=float(1.8)`, `d=100`, `g=6`, beam
angle 25 degrees, and full sources `[-5,5]`, it proves positive physical
margins greater than `.4614`. Substituting the derivative-window unions
into the separately proved joint-source sampling formula gives
`q^2<.766363`, hence `q<.876`. This is a complete state-box diagnostic
at that hardware fiber, not a full-hardware coverage statement.

Earlier raw-response windows did not certify the five-degree contraction
at this difficult fiber, even after bounded state subdivision. That was
a limitation of those interval windows, not a nonuniqueness theorem.
The angle transform and algebraic cancellation resolve that particular
bound. A complete hardware/beam cover and all finite data/execution and
full-record compatibility budgets are separate work. This note does not
claim coverage to eighteen degrees or solve the outer hardware/rotor
selection problem.

The implementation, control and report are:

* `risley_lattice/broad_wedge_inverse.py`
* `experiments/broad_wedge_inverse_control.py`
* `experiments/results/constructive_turbo_2026_09_22/broad_wedge_inverse.json`

The independent reviewer checks and any full-hardware cover bind the
actual module hash. No archive data, recovery campaign, or paper main-text
change is part of this artifact.
