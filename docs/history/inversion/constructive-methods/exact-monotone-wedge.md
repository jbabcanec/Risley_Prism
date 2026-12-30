> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_WEDGE_2026_09_22.md)

# Exact response windows and a nonlinear source/wedge inverse

The earlier `.716 degree` result controlled the difference from the flat
optical approximation. That estimate need not remain small when the
physical map is still invertible. This note gives a different sufficient
condition in terms of windows for the exact physical response slopes,
retaining their shared source/feature geometry. It also gives an exact
arctangent change of observed coordinates that cancels the common final
tangent amplification before interval bounding.

This is a theorem and algebra-control contribution. The separate
[five-degree full-hardware cover](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/BROAD_WEDGE_RELEASE_2026_09_22.md) has now
passed, with 637 hardware/beam leaves and an independent complete audit.
The abstract windows below are not
presented as measured or proved optical angle ranges. No optical records
or recovery trials are evaluated here.

## 1. An exact positive-factor decomposition

At one prism let a be the incoming air direction sine, n the index, and
alpha its effective exit tilt. Set

`B=sqrt(n^2-a^2)`, `s=sin(alpha)`, `c=cos(alpha)`,

`q=a c+B s`, `T=B c-a s`, `R=sqrt(1-q^2)`,

`b=q c-R s`, `v=q s+R c`.

Here b and v are the outgoing direction sine and cosine. The transmitted
forward branch has `B,T,R,v,c>0`; also `T^2-R^2=n^2-1>0`. Thus the
outgoing angle derivative `T/R-1` is strictly positive.

Let `tg=a/B`, `tout=b/v`, `m=s/c`, `D0=1-m tg`, and `Q=x+3tg`. The exact
position update is

`x_next=Q M+ell tout`,

`M=(1-m tout)/D0=R B/(v T)>0`.

The source response remains positive through every prism. Two useful
derivative identities are

`tout_alpha=(T/R-1)/v^2`,

`M_alpha/tout_alpha=-B(s/T+q R v/T^2)`.

If `U=partial F/partial x_next>0` and
`V=partial F/partial tout` are the downstream position/tangent derivatives,
the effective wedge-sine derivative is exactly

`F_s = U (T/R-1)/(c v^2) * [ell+V/U-Q B(s/T+q R v/T^2)]`.

This separates positive angular/source factors from the remaining
effective-lever bracket. Positivity of that bracket is an additional
condition to prove; transmitted forward margins alone do not silently
prove it. The formula holds at arbitrary rotor states and does not
require a special commensurate scan schedule.

## 2. A cancellation-preserving observed-coordinate transform

Propagate homogeneous position `w=x*vin`, where vin is the incoming air
direction cosine. Its initial value is `w0=p*vin+6*a`. The transfer is

`w_next=w R B/(vin T)+3 a R/T+ell b`.

In particular there is no division by the outgoing direction cosine in
this recurrence. At the final plane `F=w/v`.

Fix the seven candidate free hardware coordinates, hence d and the flat
upstream offset

`B0=t*(6+2g+3 sum_i 1/ki)`,

where `ki=sqrt(ni^2+(ni^2-1)t^2)`. Transform each actual observed X sample
by

`W(y)=atan(y/d-B0/d)`.

This uses the candidate free hardware; it does not require its unknown
true values. The pointwise map is `1/d`-Lipschitz, so native noise eta
becomes at most `eta/d`. It is the full observed record that is transformed,
not estimated Taylor coefficients.

Writing `beta=B0/d`, put

`D=v^2+(w/d-v beta)^2`.

For any inner parameter xi at fixed free hardware,

`W_xi=(w_xi v-w v_xi)/(d D)`.

This identity analytically removes the final `1/v^2` amplification before
interval arithmetic. Equivalently, at the last prism write
`K=Q R B/T`, so `w=d b+K`, and set `zeta=(K-v B0)/d`. Then

`D=v^2+(b+zeta)^2=1+2 b zeta+zeta^2`.

The final cancellation can therefore be bounded without forming the large
final tangent. With normalized source coordinate `z=p/d`, its transformed
source slope is `W_z=v^2 F_p/D>0`. Alternatively, one may propagate w/d
directly; the plate and gap lengths then occur only as `3/d` and `g/d`.

The arctangent transform destroys affine dependence on source position.
The old affine source quotient cannot be reused. The scalar monotone
source solve in the next section is the needed replacement. A clipped
affine approximation to the transformed source equation is not assumed.

## 3. The exact response-window theorem

The theorem applies either to the original physical coordinate F or to
the transformed coordinate W. Denote the chosen one-axis response by f.
Let z be its source coordinate on a fixed closed interval. The three
effective prism sines are `A_i u_i`, where u_i are the known candidate
cosine rotor samples. Suppose the full declared physical rectangle has
certified response windows

`|H_i/c_i-1|<=r_i`,  `H_i=partial f/partial(A_i u_i)`, `c_i>0`,

`|S-c0|<=s0`,  `S=partial f/partial z`, `c0>0`.

The windows include every source value and every candidate wedge/state
point in that rectangle. Midpoints of positive lower/upper windows
minimize these relative radii. Write `v_i=c_i A_i`; the wedge domain V is
again a fixed rectangle.

Use the same actual four-column feature extractor `[1,u1,u2,u3]` as in
the native chart. Its normalized Gram lower bound is gamma. The normalized
coefficient vector is `(constant, raw_linears/sqrt(2))`, with extraction
operator norm at most `1/sqrt(gamma)` in native RMS norm.

The fitted DC source derivative `sigma=P_DC S` is positive if

`b0=s0/sqrt(gamma)<c0`.

For fixed v, solve `P_DC f(v,z)=b_C` by monotone scalar inversion, clipped
at the two native source endpoints. This supplies a unique source
candidate for every b_C. Define the wedge map by fitting the three raw
linears with this source and projecting back to V, as in the source-first
construction.

At a nonsaturated source point, let `psi=P_L S`. For each wedge direction
the direct remainder column is

`E_i=u_i(H_i/c_i-1)`.

Its native RMS norm is at most `r_i*RMS(u_i)`. The source-eliminated
derivative acts on the four normalized extracted E coefficients through

`[-psi/sigma, sqrt(2) I3]`.

The same extraction applied to `S-c0` gives the JOINT constraint

`(sigma-c0)^2+||psi||^2/2 <= b0^2`.

The bound on psi must not be separated from that on sigma before taking
their ratio. For `delta=sigma-c0`, the exact identity

`b0^2(c0+delta)^2-(b0^2-delta^2)(c0^2-b0^2)=(c0 delta+b0^2)^2`

proves

`||psi||^2/sigma^2 <= 2 b0^2/(c0^2-b0^2)`.

Consequently, with `R0^2=sum_i r_i^2 RMS(u_i)^2`,

`q^2 <= 2 R0^2/[gamma-(s0/c0)^2]`.

If this is below one, rectangle projection gives a global contraction
from every feasible wedge start. Saturated source intervals have zero
source response to v and a smaller derivative bound. Smoothness and
positivity of the scalar DC derivative justify integration across the
clipped pieces. Affinity in the source is not required.

This establishes a unique projected inner candidate for each fixed free
hardware and rotor tuple. It does not guarantee arbitrary noisy feature
equations are matched, choose the free hardware/rotors, or certify the
full original record residual.

## 4. Native sampling, noise, and finite scalar execution

On the existing broad absolute-speed class, gamma can be `18/25`. The
finite Dirichlet cap at `2|N|>=.599` gives

`RMS(u_i)^2 <= (1+11/200)/2=211/400`

for all phases. Actual candidate phases/speeds may give a sharper bound.
No statistical assumption is used.

For a change in observed features at fixed v, the same source-eliminated
operator applies to their joint normalized coefficient error. Thus the
map's data gain is

`K^2=2/[gamma-(s0/c0)^2]`,

and its perturbation is at most `K*eta_f`, where eta_f is native RMS error
in the chosen response coordinates. For the normalized arctangent,
`eta_f<=eta_native/d`, plus its explicit arithmetic allowance. The
compatible fixed-point perturbation is at most `K*eta_f/(1-q)`.

Scalar source inversion can be finite and validated. Its derivative is
at least `m=c0-b0>0`. Bisection on a source interval of width L gives
bracket width `L/2^J` after J resolved comparisons. If a certified function
enclosure at a midpoint contains the target and has width e, the distance
to the exact clipped source solution is at most `e/m`. Endpoint clipping
handles out-of-range targets. Every returned source stays in its native
interval. Its finite error, the exact response/feature evaluation errors,
and wedge projection errors all enter the per-update allowance mu.

Given such feasible updates, the usual finite contraction bound is

`q^J diameter(V)+(1-q^J) mu/(1-q)`.

No execution of the optical update or source bisection is claimed by the
symbolic controls here.

## 5. Independent algebra controls and present limitation

`experiments/exact_monotone_wedge_control.py` verifies twelve transfer/gauge
identities modulo the two exact unit-circle equations, as well as the
source covariance square identity and its maximizing point. Its report
is `constructive_turbo_2026_09_22/exact_monotone_wedge.json`.

As abstract window controls, if every slope has max/min ratio at most two
and the source relative radius is at most one quarter, the theorem gives
`q<=.731338`. A slope ratio of 2.5 gives `q<=.940291`; ratio three fails
this sufficient test. The common data gain in these controls is below
1.744083. These numbers demonstrate a certified gain-spread allowance;
they do not assert that a particular optical angle range meets it.

The next concrete obligation is to enclose these exact response windows
over a substantially larger physical wedge range while retaining the
homogeneous/gauge cancellations. The theorem has no built-in small-angle
cutoff, but it must not be reported as a five- or ten-degree optical
recovery theorem until those physical window certificates pass.
