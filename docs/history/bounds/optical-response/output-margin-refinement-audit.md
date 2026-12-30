> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_MARGIN_REFINEMENT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the strengthened second-exit separator

Date: 2026-09-27. Verdict: the proposed all-domain inequality

```
|Y|+Cnew*E2 >= Anew,
Anew=165063/3125,
Cnew=1024942546639/995400000,
```

is valid under the same retained source equations and prior bounds as the
earlier graph-ready separator. It strengthens its second-exit threshold
from 45 to approximately 52.82. It is not the first proof of bounded-scan
regularity: `ATTACK_OPTICAL_SEPARATORS_2026_09_17.md` already covers |Y|<=50
with chi2>3/3250 and chi3>1/25. The refinement improves those constants and
provides a direct global cut compatible with the new source-checked graph.

Set c=237/250, e=E2, e0=1/19 and Umin=c*18/19=2133/2375. For e<=e0 the
unit-normal argument gives U=|u2|>=c*(1-e)>=Umin. The tighter range still
permits B3<=25/16 because

```
(25/16)^2 - [(1801/1000)^2-Umin^2] = 1270233/288800000 > 0.
```

The earlier support proof therefore still gives the signed final slope
`T3>=9/10-(5c/2)e>0`. Reflect lateral signs so u2=U>0, and let m3 denote
the reflected final face slope. The exact transfer grouping remains

```
Y=A3*A2*L+A3*(gap*T2+3*g3)+d*T3,
g3=U/B3,
|A3*A2*L|<=Csource*e,    Csource=3585725/4032.
```

Independently of the final-face sign,

```
T2 >= U/(U/3+e) >= 3-9e/Umin > 0,
3*g3 >= (48c/25)*(1-e).
```

The middle inequality for T2 has exact nonnegative remainder
`27e^2/[U*(U+3e)]` before replacing U by Umin.

If m3<0, the source identity
`T3-g3=C*(U+m3*B3)/(B3*t3)` is positive, since
`U+m3*B3>=Umin-25/48>0`. Therefore
`A3=(1-m3*T3)/(1-m3*g3)>1`. The middle term is at least

```
2*T2+3*g3 >= 6+48c/25-(18/Umin+48c/25)*e.
```

Combining it with `d*T3>=45-125c*e` gives the asserted constants

```
Anew=51+48c/25,
Cnew=Csource+125c+18/Umin+48c/25.
```

If m3>=0, then u3>=U, so T3>=T2 and the middle term is nonnegative.
This gives the stronger branch bound
`Y>=150-(450/Umin+Csource)*e`. Its difference from the asserted bound
is affine in e and positive at both endpoints:

```
at e=0:    303687/3125,
at e=1/19: 38609287/493750.
```

For e>=1/19 the global inequality is automatic, since

```
Cnew/19-Anew=25975988623/18912600000 > 0.
```

All sign cases, zero gains and the closed critical boundary are retained.
The source and geometry remain free; the lower gap bound 2 and lower
distance bound 50 are actual native priors rather than fitted values.

For an absolute model-output cap R<Anew, the normalized second-root margin is

```
chi2 >= (200/211)*(Anew-R)/Cnew.
```

At R=50 this is exactly `561437452800/216262877340829`, greater than the
earlier 3/3250. The current terminal margin at R=50 also exceeds 1/25.
The data-dependent profile recurrences accept these positive margins in
place of the weaker 45-threshold inputs; their proof does not change.
No feasible optical point, observation, inverse accuracy or runtime is
inferred from these scalar improvements.

`experiments/output_margin_refinement_independent_2026_09_27.py` checks the
fractions and free-symbol identities. It evaluates no optical equations at
a state and makes no forward, observation or contractor call. This audits
the mathematics; actual source-binding code requires its separate review.
