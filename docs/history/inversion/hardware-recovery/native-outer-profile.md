> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NATIVE_OUTER_PROFILE_2026_09_22.md)

# The seven equations left after native source/wedge profiling

The source-first theorem supplies a global inner construction at each
candidate choice of seven hardware coordinates and rotors. It does not
make the remaining geometry affine after the wedges have been profiled.
The exact derivative below preserves that dependence. A rational physical
cubic-polynomial control identifies seven concrete additional native
harmonics with independent residual information. This is a local
preconditioner/control, not a global outer recovery theorem.

Implementation: `risley_lattice/native_outer_profile.py`,
`experiments/native_outer_profile_control.py`, and
`constructive_turbo_2026_09_22/native_outer_profile.json`.
All checks are coefficient algebra and exact native Fourier identities;
no optical observation array or inverse trial is evaluated.

## 1. Exact outer equations and their correlated derivative

Fix candidate rotors. Let `x=(A1,A2,A3,px,py)` be the five inner physical
coordinates and `h=(n1,n2,n3,d,g,tx,ty)` the seven outer coordinates. Let P
be the five actual native feature rows: two fitted constants and the
three fitted X fundamental coefficients. Write F for the full exact
physical record map. On an interior branch that actually satisfies

`P F(x(h),h)=P y`,

the implicit function formula is

`Dx/Dh=-(P F_x)^(-1) P F_h`.

The five-feature contraction supplies invertibility in its own smooth
coordinates; the positive physical gain chart transfers it to x. Thus
the derivative of the remaining record, with the inner variables already
fitted, is exactly

`S=F_h-F_x(P F_x)^(-1)P F_h`,  `P S=0`.

For any seven additional native linear functionals Q, the proposed outer
equations are

`Q[F(x(h),h)-y]=0`,

with Jacobian `Q S`. These are observed-record equations. They do not
replace observed features by their flat Taylor counterparts. The Schur
formula retains the cancellation between direct changes in h and the
compensating changes in the fitted wedges/sources. Taking absolute values
before that subtraction can erase the remaining information.

Clipped source or wedge boundaries require an active-set/generalized
derivative treatment. An arbitrary noisy projected fixed point need not
satisfy the displayed exact feature equation. The formula must not be
applied to those cases merely because an inner iteration converged. The
separate fixed-fiber affine minimax oracle can test compatibility without
this interior premise.

## 2. A precise obstruction to geometry/wedge alternation

The exact affine dependence of a scan on geometry and source positions at
fixed wedges is already known. Alternating that solve with wedge readout
does not, by itself, provide a contraction.

At normal incidence and zero source, let `c_i=n_i-1`, and

`L1=d+2g+3/n2+3/n3`, `L2=d+g+3/n3`, `L3=d`.

Fix three nonzero leading coefficients `l_i`. Every member of the family

`Ai=l_i/(c_i Li)`

has exactly the same complete leading-order X and Y scans. This holds
for every native time and any fixed rotor tuple. On any interior range
where the wedge priors hold, all five `(n1,n2,n3,d,g)` coordinates may
vary. This obstruction does not require an inactive prism.

Even if all indices are fixed, solving geometry exactly from the last two
linears gives

`d_new=l3/(A3 c3)`,
`g_new=l2/(A2 c2)-d_new-3/n3`.

Substitution of the wedge update returns `d_new=d`, `g_new=g` identically.
Its two-by-two Jacobian is the identity. The geometry is unique when the
wedges are held fixed, yet the combined leading-order iteration has every
point of this continuum as a fixed point. A leading-only LP cannot supply
a strict contraction on this direction.

The first surviving pure-last curvature along this compensated distance
curve is

`c003=(n3^2-n3+1) l3^3/[2(n3-1)^2 d^2]`,

`d(c003)/dd=-(n3^2-n3+1) l3^3/[(n3-1)^2 d^3]`.

Thus the distance information first appears at cubic wedge scale. Small
forward error alone does not establish a stable or contractive inverse
for the outer coordinates; a bound must retain this weak denominator and
the geometry/wedge cancellation.

## 3. Seven explicit native residual features

The exact control uses the full physical degree-three polynomial and its
twelve shape derivatives at

`A=(1/160,1/140,-1/120)`,
`n=(7/5,3/2,8/5)`, `d=100`, `g=6`, `px=py=tx=ty=0`.

The rotor frequencies are `(3.1,1.3,.3)` Hz with zero phases. They satisfy
the native feature theorem's minimum absolute speed and separation
conditions. On the original 200 times, their DFT bins are `(31,13,3)`.
The 63 degree-three lattice labels are distinct modulo 200, verified by
exact integer arithmetic. No optical sample values are formed.

The control transforms each raw polynomial monomial into its exact
discrete Fourier coefficients, including any modular alias. It then
forms the derivatives of the ACTUAL five native features. In particular,
the fitted X fundamentals include their cubic contributions; they are not
identified with the three Taylor linears. The inner five-by-five block is
invertible at the declared control point.

Seven further rows give a nonzero profiled seven-by-seven minor:

- X cosine amplitudes at `.5`, `.6`, `.7`, `.9`, `1.5`, and `2.3` Hz;
- Y cosine amplitude at `.6` Hz.

The determinant modulo the prime `1000000007` is `909860559`, proving
rank seven over the rationals. Five of these rows are cubic combinations:
bins `31-2*13`, `13-2*3`, `3*3`, `31-13-3`, and `2*13-3`. The remaining
two are the separate X/Y even harmonics at `2*3`. They retain beam
information that is absent from the surplus leading rows at this point.

Indeed, the three Y fitted fundamental rows have identically zero outer
Schur derivative in this cubic control. Adding them to the X fundamentals
does not produce a local first-order beam/geometry inverse at normal beam
and centered source. The seven extra rows above avoid that dead end.

At the normal centered point, the five glass/geometry Schur columns begin
at cubic wedge order; the two beam columns begin at quadratic wedge
order. The native cubic control therefore identifies which harmonics must
carry the missing information. It does not certify that a full-model
perturbation preserves this particular minor, give a finite outer basin,
or prove the same row choice stays invertible across the full prior.

## 4. Scope verdict and the next precise obligation

No additional outer coordinate is globally recovered by this result.
There is now an explicit set of seven native residual equations, a
correlation-preserving Jacobian, and a rational ordinary-point control
showing that the inner profiling need not discard their information.

To turn this into a useful outer construction, one needs either a
globally valid branch rule for these equations or a data-derived domain
on which a validated map using `Q S` is contractive. The supplied uniform
optical Taylor tails alone do not provide either fact, because the
outer derivative is much weaker than the five inner directions. A
per-input Schur minor or local interval inverse would justify a local
step once its domain is obtained, not a blind global initializer.

Inactive prisms also create exact residual-free hardware fibers, so a
universal invertible outer chart cannot cover all signed/zero wedges.
That is not an obstruction to choosing one compatible physical system:
such fibers may retain free variables. It does mean that a complete
construction must handle those branches instead of assuming a uniformly
positive outer singular value. Global uniqueness remains deferred.
