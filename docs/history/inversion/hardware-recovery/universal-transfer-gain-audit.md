> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent all-prism transfer-gain bound

Date: 2026-09-27. This independently checks the proposed strengthening
`0<=A<11/8` at every prism on the retained transmitted forward branch.
It requires no wedge or incoming-angle upper bound. It uses `n>=13/10`,
`x^2<=1`, `u^2+t^2=1`, `t>0`, `B>0`, `D>0`, `E>=0`, `Q>0`,
`C=B-t>0` and the actual transfer equations.

Write `m=V/Q`. Then

```
x=u-m*C,
D=Q*(B-m*x),    E=Q*(t-m*u),
A=B*E/(t*D).
```

The correct exact identity is

```
A-1 = -m*C*(u+m*t) / [t*(B-m*x)].                 (1)
```

To avoid a sign ambiguity in intermediate messages, expand its numerator
directly: `A-1=m*(t*x-B*u)/[t*(B-m*x)]`, and
`t*x-B*u=-C*(u+m*t)`. In particular, the alternative expression
`m*C*(m*t-u)` is incorrect for the source relation `x=u-m*C`.

If `m*u>=0`, (1) gives `A<=1`. Otherwise reflect all horizontal signs so
that `m=mu>0`, `u=-U<0`, and `x=-X`, with `X=U+mu*C<=1`.
If `A>1`, necessarily `U-mu*t>0`, and

```
0 < A-1 = mu*C*(U-mu*t)/[t*(B+mu*X)]
          <= U*(1-U)/(t*B).
```

Here `0<U<1`, `t^2=1-U^2` and `B^2=n^2-x^2>=69/100`. Thus

```
(A-1)^2 <= (100/69)*U^2*(1-U)/(1+U) <= 25/184 < 9/64.
```

The middle inequality follows from
`32*U^3-32*U^2+3*U+3>=0`. Its exact cubic Bernstein coefficients on
the three intervals `[0,1/2]`, `[1/2,3/4]`, `[3/4,1]` are respectively

```
(3, 7/2, 4/3, 1/2),
(1/2, 1/12, 0, 3/4),
(3/4, 3/2, 37/12, 6).
```

All are nonnegative; `9/64-25/184=7/1472>0`. Finally `A>=0` follows
from `B,E>=0` and `t,D>0`. Therefore `0<=A<11/8` everywhere stated,
including a critical exit with `E=0` (where `A=0`), zero wedge, and
all later prism positions. No incoming-margin iteration is used.

The formula and all listed Bernstein coefficients were independently
expanded with Sympy and exact rational arithmetic. No optical state,
sample record or forward evaluation was used. No frozen margin module
was edited. This strengthens a transfer-gain envelope; it does not
remove possible exit-root derivative singularities or prove inverse
convergence. In particular the product gain satisfies
`0<=K=A1*A2*A3<(11/8)^3=1331/512` while all hardware stays unknown.

Reproducible checks are included in
`experiments/composed_optical_modulus_algebra_2026_09_27.py` (26 checks in
total, including the separate Holder arithmetic); its report is
`experiments/results/constructive_turbo_2026_09_27/composed_optical_modulus_algebra.json`.
The gain check expands the exact ideal-membership identity

```
Q*(B*E-t*D)+V*C*(Q*u+V*t)
 = Q*B*(E-Q*t+V*u)-Q*t*(D-Q*B+V*x)
   -V*t*(Q*(u-x)-V*C)+Q*V*u*(C-B+t).
```

The transfer equation `A*t*D=B*E` then gives (1). All factors used for
division are positive on the stated source branch. These checks do not
replace source validation when applying the bound to a modified graph.
