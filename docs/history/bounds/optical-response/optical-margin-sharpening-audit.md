> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_MARGIN_SHARPENING_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the prior-wide optical margins

Date: 2026-09-27. Reviewer: inverse_graph agent.

**Verdict: pass within the stated per-axis transmitted model and prior.** I
found no correctness defect in `optical_margin_sharpening_2026_09_27.py` or the
theorem in `OPTICAL_MARGIN_SHARPENING_2026_09_27.md`. The first-stage monotonic
reduction, second-stage critical test, outward rational constants, and separation
of angular scopes are valid. These are value bounds, not inverse accuracy or
uniform derivative/convergence bounds.

Independent control:
`experiments/optical_margin_sharpening_independent_audit_2026_09_27.py`.
Source-bound report:
`experiments/results/constructive_turbo_2026_09_27/optical_margin_sharpening_independent_audit.json`.
The control passes **86 checks**. It uses symbolic identities, exact rational
whole-domain comparisons, and graph-source mutations only. No observation,
physical state, optical forward call, or optical-graph contractor is evaluated.

## 1. First-stage monotonicity really covers the whole rectangle

Write the normalized face components as `(s,c)`, with `c=sqrt(1-s^2)>0`,
and put

```
B=sqrt(n^2-x^2),  q=xc+Bs,  T=Bc-xs,  chi=sqrt(1-q^2),
u=qc-chi*s,       t=qs+chi*c.
```

Here `chi` is the normalized tilted-exit square root; it is distinct from the
face normalization `sqrt(1+a^2)` used elsewhere in the graph.

On the complete rectangle `|x|<=X, |s|<=H`, the strict inequality
`(13/10)^2(1-H^2)>X^2` proves `T>0`. If `xs<=0` this is immediate; otherwise
square `Bc>|xs|` and use
`B^2 c^2-x^2 s^2=n^2(1-s^2)-x^2>0`. Thus `q_x=T/B>0` and `q_s=T/c>0`
before any transmitted-root assumption is used. Odd reflection and the positive
endpoint derivative `q_n=ns/B` bound `|q|` over the entire rectangle by the
all-positive corner at the index upper bound. The stated outward corner
constants prove `|q|<1`, so `chi` is positive throughout this rectangle.

Forward positivity is also established before using the derivatives of `u`.
If `qs>=0`, then `t>0`. If `qs<0`, `q=xc+Bs` implies `|q|<=|x|`. Hence
`chi^2 c^2-q^2 s^2=1-q^2-s^2>=1-X^2-H^2>0`, proving `t>0` in that case too.

Independent symbolic chain calculations verify

```
u_x = t T/(B chi),
u_s = t(T-chi)/(c chi),
u_n = t n s/(B chi).
```

The identity `T^2-chi^2=n^2-1>0` and `T>0` give `T>chi`. Therefore the first
two derivatives are positive everywhere on the rectangle. The last derivative
is used only at the positive-face endpoint, where it is positive. This is a
valid monotonic maximization argument; it does not assume `u_n` has one sign
for both signs of `s`.

For the rational angular outer graph, the correlated input bounds are
`|x|<=1/sqrt(5)` and `|s|<=1/sqrt(10)`, obtained from the exact beam/rotor
identities. The outward caps `X=4473/10000`, `H=3163/10000` satisfy all rectangle
hypotheses. The audited constants give `|q|<977/1000`, `chi>213/1000`,
`|u|<43/50`, and `t>51/100`. The horizontal bound is proved directly by
monotonicity; it need not be rederived from the deliberately rounded vertical
bound `51/100`.

For the native angular theorem, `sin(25 degrees)<423/1000` and
`sin(18 degrees)<31/100` were checked independently using `pi<22/7`, monotonicity
of sine on `[0,1/2]`, and the alternating Taylor upper bound
`z-z^3/6+z^5/120`. This does not reuse the author's interval trigonometric helper.
The stated native rectangle then gives `chi>81/250`, `|u|<4/5`, and `t>3/5`.

## 2. Subsequent critical tests and the global recurrence

The exact source identity

```
E C = Q(Bt+ux-1)
```

combined with `E>=0`, `C>0`, and `Q>0` proves `Bt+ux>=1`. The root branches
and normal gap in the recognized graph supply these hypotheses. Replacing
`ux` by `|x| sqrt(1-t^2)` gives the unit-circle support condition. Its smaller
root is

```
psi_n(X)=(sqrt(n^2-X^2)-X sqrt(n^2-1))/n^2
        =(1-X^2)/(sqrt(n^2-X^2)+X sqrt(n^2-1)).
```

Independent numerator identities verify the proposed unit vector, support
equality, positive derivative at its first intersection, and rationalization.
For fixed index the derivative of this smaller root in `X` is
`-(X/sqrt(n^2-X^2)+sqrt(n^2-1))/n^2<0`. Raising `n` to the enclosing upper
bound increases the support function, so its smaller root remains a safe
lower bound.

Every native stored-binary glass endpoint lies inside
`13/10<=n<1801/1000`, with `(1801/1000)^2<13/4`. For `0<=X<=1`, the factorization

```
[3-(3/2)X]^2-[13/4-X^2]=(1-X)(23-13X)/4>=0
```

proves the denominator in the rationalized root is below 3. This gives
`3t+x^2>=1` without a new positive exit-root margin.

For the second-stage tests the support function is increasing on the entire
tested interval `0<=r<=1/2`: its derivative has the sign of
`B sqrt(1-r^2)-Xr`, whose squared comparison is
`nu^2(1-r^2)-X^2 >= (3/4)nu^2-1>0`. Thus an outward upper bound below 1 at the
test value really places it before the first intersection; the test cannot
accidentally use the descending side of the support curve.

The independent rational comparisons establish `t2>9/100` for the outer graph
and `t2>16/125` for the native angular scope. Applying the global recurrence
to the next incoming unit direction gives respectively
`t3>27/10000` and `t3>256/46875`. Later prisms still require an admitted
transmitted branch; these conclusions do not claim all rotor states transmit.

## 3. All overlay constants and angle scopes

The audit independently checked every stated glass-root lower bound, outgoing
horizontal cap, glass-slope cap, air-slope cap, face/normal cap, denominator
bound, composed transfer constant, and screen-output bound. In particular,
the second and third horizontal caps enclose `sqrt(1-t_lower^2)` exactly.
The incoming component is correctly used in `|Bg|=|A*x/B|`.

The gain bounds `11/8,2,2` remain the existing prior-wide gain theorem. With
the new direction bounds they produce the exact outer screen cap
`32216945/432`; the native angular version gives `5920027/160`. The latter
uses native 18-degree wedges and 25-degree beam-axis angles. It is **not**
applied to the larger tangent box `|a|<=1/3, |b|<=1/2`. The descriptor and
overlay code explicitly preserve that distinction.

The new positive first-exit bound is a derived prior consequence. Later exit
normal components retain lower bound zero, so no unproved common transmitted
root margin has been introduced. Continuous glass, geometry, source, beam,
wedge, phase, and speed coordinates remain unknown.

## 4. Source recognition and use in a composed pipeline

The overlay rebuilds the purely symbolic reference graph and checks the
original variable/physical order, sample-time contract, complete declared
outer bounds, actual stored-binary native priors, and every required original
equality and guard. The independent audit rejects changed beam, rotor, root,
unit, tangential, normal-invariant, transfer, and output equations, as well as
modified priors, bounds, guards, clocks, and variable order. Additional
constraints can strengthen the source without removing any obligation.

The returned bounds are intersections with proved prior-wide enclosures. An
empty intersection is a valid exclusion of that supplied cell; a nonempty
result is not physical existence. All eighteen original physical coordinate
bounds remain unchanged by the overlay. Any caller-supplied narrowing still
needs independent provenance.

The recognizer requires the exact reference variable list and original graph
bounds. A composed implementation should apply this overlay to the base graph
**before** appending geometry/energy auxiliaries, carrying the resulting bounds
and extra constraints forward. An already extended graph is conservatively
unrecognized. No numerical witness evaluator or optical contractor is invoked
by the overlay itself.

These stronger value enclosures can help subsequent whole-cell propagation.
Their usefulness for actual optical inverse confinement is untested here.
They do not enlarge the established conditional inverse-angle theorem or imply
uniform derivative bounds near the later critical exits.
