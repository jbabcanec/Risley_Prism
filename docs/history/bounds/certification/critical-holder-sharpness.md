> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CRITICAL_HOLDER_SHARPNESS_2026_09_27.md)

# The earlier quarter-power obstruction strengthened below fifteen degrees

Date: 2026-09-27. This is an exact analytic family in the canonical
axiswise model. No optical state, sampled trajectory, observation, forward
call, or inverse trial is numerically evaluated.

The uniform `1/4` exponent cannot be improved on the full requested
transmitted class, even when every wedge is strictly below 15 degrees.
The failure of every larger exponent already occurs between pairs of
strictly transmitted systems, without using a critical state as a member
of such a pair. The family belongs to the native prior; choosing a family
inside that prior does not impose a calibration assumption on the theorem.

**Prior result and precise strengthening.** Quarter-power sharpness on the
full native prior was already established in
`ATTACK_STATE_CONTRACTION_2026_09_17.md`, section 7, for both ray states and
the observation map. That proof also compares two strictly transmitted
systems rather than relying on a critical boundary state. Its first wedge
tangent tends to `3/10`, corresponding to about 16.7 degrees, and its output
argument selects at least one allowed workpiece distance to prevent
cancellation. Neither quarter-power sharpness itself nor the strict-pair
argument is new here. The present construction strengthens the result in
two specific ways: every wedge is strictly below 15 degrees, and the
nonzero output coefficient is proved for **every** native workpiece
distance, gap, and source position. The earlier file is preserved unchanged.

## Exact family

Use three indices `n1=n2=n3=sqrt(3)`, zero rotation speeds and zero phases,
and zero y beam angle. All of these values are inside the retained native
prior. The construction therefore applies at every point of the ideal
sample grid, with the same direction algebra. Set

```
s=1/4,                   c=sqrt(15)/4,
s3=(sqrt(33)−sqrt(30))/12 = 1/[4(sqrt(33)+sqrt(30))],
c3=(sqrt(15)+sqrt(66))/12.
```

The first two wedge angles have sine `s` and cosine `c`; the third has sine
`s3` and cosine `c3`. Their phases align the primary normal with the x axis.
Then `c3²+s3²=1`, `0<s3<1/40<1/4`, and
`arcsin(1/4)<15 degrees`: the last inequality follows from
`sqrt(6)−sqrt(2)>1`. All three wedges are nonzero and strictly below 15
degrees. The glass is also strictly inside its allowed interval, since
`(13/10)²<3<(9/5)²`.

For `0<=epsilon<=1/256`, prescribe the second prism's normalized tangent
and its incoming air direction by

```
q2=sqrt(1−epsilon),
x1=c*sqrt(1−epsilon)−s*sqrt(2+epsilon).
```

The corresponding positive glass component is
`B2=s*sqrt(1−epsilon)+c*sqrt(2+epsilon)`. Exact rotation identities give
`B2²+x1²=3`, `c*x1+s*B2=q2`, and a positive incoming normal component.
The transmitted second exit is consequently

```
r2=sqrt(epsilon),
x2=c*sqrt(1−epsilon)−s*sqrt(epsilon),
t2=s*sqrt(1−epsilon)+c*sqrt(epsilon).
```

The first prism is supplied by an exact inverse direction construction,
not by solving or evaluating a numerical ray. Define

```
t1=sqrt(1−x1²),
q1=c*x1+s*t1,
x0=c*q1−s*sqrt(3−q1²),
B1=s*q1+c*sqrt(3−q1²).
```

Choose the incident x beam angle `beta(epsilon)=arcsin(x0)` and the
corresponding transformed coordinate `b_x=x0/sqrt(1−x0²)`. The inverse
rotation gives `x0²+B1²=3` and the same tangent `q1`; its nonnegative exit
root is `r1=c*t1−s*x1`. Thus its transmitted outgoing pair is exactly
`(x1,t1)`.

Here are sufficient rational bounds on the entire specified epsilon
interval. They avoid any numerical evaluation of a physical state:

```
3/5 < x1 < 5/8,
3/4 < t1 < 4/5,
15/16 < c < 31/32,
3/4 < q1 < 1031/1280 < 13/16,
r1 > 35/64,
17/64 < x0 < 211/512 < 5/12 < sin(25 degrees).
```

For the first line, `x1(0)>49/80` follows from the rational square-root
bounds `sqrt(15)>387/100` and `sqrt(2)<71/50`. Also `x1(0)<5/8`.
The derivative magnitude on this epsilon interval is less than
`2/3+1/8<1`, and `49/80−1/256>3/5`. The remaining bounds follow by
substitution. To verify the final angular comparison without decimal
trigonometry, use `pi>157/50` and
`157/360−(157/360)^3/6>5/12` as a sine Taylor lower bound. Thus the
incident beam stays strictly inside its native 25-degree bound.

At the third prism put

```
B3=sqrt(3−x2²),
q3=c3*x2+s3*B3,
r3=sqrt(1−q3²),
u3=c3*q3−s3*r3,
t3=s3*q3+c3*r3.
```

At epsilon zero, `x2=c`, `B3=sqrt(33)/4`, and exact radical identities give

```
c3*c+s3*sqrt(33)/4=1,
c3*sqrt(33)/4−s3*c=sqrt(2).
```

For positive epsilon, `221/256<x2<c`. The function
`q(x)=c3*x+s3*sqrt(3−x²)` has strictly positive derivative on that
interval: `q'(x)=c3−s3*x/sqrt(3−x²)>15/16−1/40>0`.
Therefore `0<q3<1`, so `r3>0` and `t3>0`. The second exit is likewise
strictly transmitted for positive epsilon, while the first has the fixed
root margin above. In the y axis the primary normal and incident direction
vanish, giving the unchanged forward pair `(0,1)` at every prism. The whole
system, at every sample, is strictly transmitted when epsilon is positive.

## Consecutive roots produce a nonzero quarter power

Write `z=sqrt(epsilon)`. The exact expressions imply

```
x2=c−z/4+O(z²),
q'(c)=sqrt(2)/(sqrt(33)/4)=4*sqrt(2/33),
q3=1−sqrt(2/33)*z+O(z²),
r3=k*epsilon^(1/4)+O(epsilon^(3/4)),
k=sqrt(2*sqrt(2/33))>0.
```

The parameter perturbation is only linear in epsilon: `x1`, `q1`, `x0`,
and `b_x` are analytic at zero, with nonzero derivative there. Specifically,
`x1'(0)=−c/2−s/(2sqrt(2))<0`, while

```
dq1/dx1=(c*t1−s*x1)/t1>0,
dx0/dq1=c+s*q1/sqrt(3−q1²)>0,
db_x/dx0=(1−x0²)^(-3/2)>0.
```

Every other physical coordinate is fixed along the family. The same
linear scaling holds for the native beam angle in degrees, because the
arcsine derivative is finite and positive here. The exponent conclusion
therefore holds in either parameter convention.

## Exact output cancellation audit

Let `g=gap`, `d=d_W`, and retain arbitrary fixed native source positions,
`2<=g<=15`, and `50<=d<=200`. Define the incident offset
`S=source_x+6*b_x`. The canonical transfer expression factors exactly as

```
Y=A3*[ A2*(A1*S+3*Bg1+g*T1)+3*Bg2+g*T2+3*x2/B3 ]+d*T3,
```

using `Bg3=A3*x2/B3`. At the double-critical limit,
`A2=Bg2=0`, `T2=c/s=4c`, and `A3=0`. Thus upstream source and first-prism
terms disappear from the leading coefficient; the limiting output is
`Y*=d*c3/s3`.

Write `B*=sqrt(33)/4`. In terms of the third normalized exit root,

```
A3=[B*/(s3*sqrt(2))]*r3+O(r3²),
T3=c3/s3−r3/s3²+O(r3²).
```

Since `A2=O(sqrt(epsilon))=O(r3²)`, the final output satisfies

```
Y(epsilon)=Y*+L*k*epsilon^(1/4)+O(epsilon^(1/2)),
L=[s3*(4*g*c*B*+3*c)−d*sqrt(2)]/(s3²*sqrt(2)).
```

This coefficient is uniformly negative for every retained geometry/source
choice. Indeed `s3<1/40`, `c<1`, `B*<3/2`, and `g<=15` give
`s3*(4*g*c*B*+3*c)<93/40`, whereas `d*sqrt(2)>=50`.
There is no source or distance cancellation of the quarter power.
The limiting output obeys `Y*>1875`, from `c3>15/16`, `s3<1/40`, and
`d>=50`. Hence this sharpness family also explains why restricting observed
absolute scan extent could remove the problematic branch; such a restriction
is additional information, not a uniform improvement on the original prior.

## Strict-pair sharpness and limitations

Compare the systems at epsilon and `16*epsilon`, with
`0<epsilon<=1/4096`. Both are strictly transmitted. Their physical parameter
distance is `15*|b_x'(0)|*epsilon+O(epsilon²)`, whereas their output
difference is `|L|*k*epsilon^(1/4)+O(epsilon^(1/2))`. Therefore, for every
`beta>1/4`, the quotient of output difference by parameter distance to the
power beta diverges as epsilon tends to zero. No finite uniform Hölder
constant with exponent greater than one quarter exists on this class.

This is a regularity obstruction for the forward map. It supplies no
inverse ambiguity, recovery failure, runtime lower bound, or observed-data
instance. The chosen zero speeds are permitted by the full native prior;
the theorem does not establish sharpness under an additional requirement
of distinct nonzero speeds or any imposed scan-extent cap. No such
requirement is introduced into the requested full-prior result.

Exact scalar and polynomial checks are in
`experiments/critical_holder_sharpness_2026_09_27.py`; its report is
`experiments/results/constructive_turbo_2026_09_27/critical_holder_sharpness.json`.
No frozen source, earlier report, or research log is modified.
