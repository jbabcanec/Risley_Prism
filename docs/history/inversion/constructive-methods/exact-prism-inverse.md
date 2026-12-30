> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_PRISM_INVERSE_2026_09_23.md)

# An exact direction inverse for an individual prism

This is a primitive for the fifteen-degree work, **not a fifteen-degree
scan-recovery theorem**. It neither narrows the continuous glass prior
nor substitutes a glass identity. No scan, physical inverse iteration,
or hardware case hunt was evaluated.

## Exact inverse and branch test

Let `a` and `u` be the incoming and outgoing air-direction sines of ONE
prism, and let its relative glass index be `n>1`. Both air rays point
forward. Define

```
B=sqrt(n²-a²), V=sqrt(1-u²), d=u-a, e=B-V,
L=sqrt(d²+e²), H=B*V+a*u-1.
```

The exact positive-normal, forward transmitted branch exists, with an
effective face angle in `(-pi/2,pi/2)`, precisely when `e>0` and `H>0`.
Its unique effective face angle and sine are

```
phi=atan2(d,e), s=d/L, c=e/L.
```

In the native axis equations this is the instantaneous effective face
sine `s=sin(ax_i)*u_i(t)`, where `u_i` is the known candidate cosine or
sine rotor. It is not directly the physical wedge angle `ax_i`. A
fifteen-degree physical wedge implies `|s|<=sin(15°)`, retaining `c>0`;
the inverse formula itself contains no small-angle approximation.
Reconstruct

```
q=(B*u-a*V)/L,
T=(n²-a*u-B*V)/L,
R=H/L.
```

Then `q²+R²=1`, `q²+T²=n²`, and `T-R=L>0`. Cauchy--Schwarz gives
`n²-a*u-B*V >= n²-n>0`. Therefore `T>0`. Direct reconstruction gives
`a=q*c-T*s`, `B=q*s+T*c`, `u=q*c-R*s`, `V=q*s+R*c`, which are the
positive Snell branch equations. Conversely any such physical prism
has `d=s*(T-R)`, `e=c*(T-R)>0` and `H=R*(T-R)>0`. These identities prove
necessity, sufficiency and uniqueness on the declared face branch.

The interval implementation certifies these conditions on entire
independent `(n,a,u)` boxes. An unresolved interval condition is an
inconclusive enclosure, not exclusion of the box's individual points.

## Regularity beyond the small-wedge regime

Exact partial derivatives, with the other direction and index held fixed,
are

```
phi_u= R/(V*L), phi_a= -T/(B*L), phi_n= -n*s/(B*L).
```

Write the incoming/outgoing air angles as `alpha` and `theta`, and
`Vin=sqrt(1-a²)`. Then

```
phi_theta=R/L,
phi_alpha=-Vin*T/(B*L).
```

Since `L=(n²-1)/(T+R)>=n-1`, `R<=1`, `T<=n` and `Vin/B<=1/n`, both
angular partial magnitudes are at most `1/(n-1)`. Across every ordinary
glass index in the native `1.3..1.8` range, each is at most `10/3`.
For `|phi|<=15°`, the index partial magnitude is bounded by

```
(13/sqrt(69))*(13/50)*(10/3)
  =169/(15*sqrt(69)) <1.357 radians per unit index.
```

This uses the rigorous outer bound `sin(15°)<13/50`, never a fixed glass
index. The inequalities are pointwise partial bounds everywhere on the
declared branch. Integrating them gives an error bound along any supplied
path that stays inside that branch; a straight path across disconnected
or nonconvex admissible sets is not assumed.

As forward total internal reflection is approached (`R` tends to zero,
with the other forward margins preserved), `phi_theta` tends to zero;
the other displayed angular/index partials remain bounded. Thus the
individual inverse face-angle primitive has no `1/R` singularity. The
outgoing-SINE partial can still diverge as `V` tends to zero: output
vertical grazing and exit-face criticality are different boundaries.

## Why this does not settle the three-prism scan inverse

The native data give positions at one screen. They do not give both air
directions for each prism, nor any of the intermediate ray directions.
Applying the formula separately to the three prisms would assume missing
information. A useful global algorithm must recover those directions
while enforcing the common moving-rotor relations and positional geometry.

There is also a conditioning tradeoff in the exact forward map. Its
source-position multiplier is

```
M=B*R/(V*T),
(du/da)=V*T/(B*R),
M*(du/da)=1.
```

Near the exit-face critical boundary, with `B,V,T` nonzero, the source
multiplier tends to zero while the input-direction gain diverges. The
regular inverse face-angle formula therefore does **not** imply a
uniform full-hardware inverse condition number. Positive margins and a
proof joining the intermediate directions to the actual moving scan are
still required. The completed five-degree profile contraction is
unchanged; its rectangular projection does not automatically extend.

## Reproduction

Run `python experiments/exact_prism_inverse_control_2026_09_23.py` from
the repository root. It verifies twelve exact symbolic identities, the
ordinary-index derivative constants, and a complete direction-input box
for the arithmetic primitive. The report is
`experiments/results/constructive_turbo_2026_09_23/exact_prism_inverse.json`.
It deliberately claims no fifteen-degree system recovery or contraction.
