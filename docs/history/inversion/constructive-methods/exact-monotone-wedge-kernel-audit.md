> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_WEDGE_KERNEL_AUDIT_2026_09_22.md)

# Independent read-through of the large-angle slope kernel

Read-only audit of `risley_lattice/broad_wedge_inverse.py`: **PASS**.
The implementation uses exact transmitted Snell identities and outward
dyadic interval operations. This audit does not establish a global
hardware cover, an outer inverse, or an executed optical reconstruction.
No optical record is evaluated and the frozen kernel is not modified.

## Centered position

The initial centered position is `p/d`; the initial flat position is the
source-free upstream displacement. At every prism the stable identity

`a/B-a0/B0=(a-a0)[1/B+a0(a+a0)/(B B0(B+B0))]`

is used with the original air direction a0 and that prism's own index.
Thus `Q=flat_Q+centered_position+thickness*tangent_difference` encloses
the actual incoming position plus its glass propagation. The exit update

`M*centered_position+(M-1)*flat_Q+M*thickness*tangent_difference`

equals `actual_exit_position-flat_Q` exactly. Adding the stable outgoing
air tangent difference propagates the same invariant to the next plane.
The accumulated `air_difference` equals current air sine minus original
air sine; it is not an independent physical approximation.

At the last prism, `flat_Q=B0/d` for the fixed source-free upstream offset
used by the arctangent gauge. Therefore the final `centered_exit` satisfies

`F/d-B0/d=tout_final+centered_exit`.

The coded denominator
`1+2*U*V*centered_exit+V^2*centered_exit^2`
is exactly `V^2[1+(F/d-B0/d)^2]`. Its positivity gate is required, and its
outward interval enclosure is safe even when dependency widens it.

## Angular and position derivatives

The stable local derivatives are

`Ua=1+s*q*Delta/(B*R)`,

`Ma=-s*Delta/(B*V*T)[T+q^2/R+q*U*T/(R*V)+q^2/T]`.

Both are checked independently as general polynomial/rational identities
by `exact_monotone_wedge_control.py`, in addition to the kernel owner's
local identity controls. `Vin/V` is computed through its exact rationalized
difference identity. The outgoing angle derivative is propagated with
`Ua*Vin/V`, and the own effective-wedge angle derivative is `Delta/(cR)`.

For an upstream wedge derivative, the small exit-position contribution is

`M*position_derivative+(M*thickness*n^2/B^3+Q*Ma)*Vin*angle_derivative`.

The own-face contact term is
`-Q*contact*angle_wedge_derivative/V^2`; the air propagation contributes
`length*angle_next/V^2`. Both terms and their signs match differentiation
of the exact position transfer. At the final normalized unit-length
propagation, the saved numerator is precisely

`angle_next+V^2*exit_derivative_small-own*Q*contact*angle_wedge_derivative`,

which equals `V_final^2*d(F/d)/dXi`. The final secant-square cancellation
therefore occurs before interval division by the arctangent denominator.

The backward raw-gain recurrence uses tangent rather than angle state.
Its factor `Ua*(Vin/V)^3` and incoming glass derivative
`n^2*(Vin/B)^3` have the correct coordinate conversions. It is separate
from, and consistent with, the forward angular recurrence.

## Source normalization and scope

The position multiplier is `M=R*B/(V*T)>0` on the checked branch. Its product
Z is both `d(F/d)/d(p/d)` and the raw `dF/dp`. Consequently
`V_final^2*Z/denominator` is the derivative of normalized arctangent W with
respect to normalized source `p/d`, as declared. It is not the derivative
with respect to unnormalized p.

The full effective-wedge cube is covered only when no subboxes are
supplied. Subbox callers must establish their union covers the requested
cube and combine their gain windows before applying the contraction
formula. The source interval passed to the kernel remains the native
physical position interval; division by the actual distance interval is
retained. All beam/glass/geometry subdivisions remain caller obligations.

No material correctness issue was found in the centered recursion,
derivative recurrence, branch guards, or arctangent/source normalization.
