> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_POLYNOMIAL_BRIDGE_2026_09_22.md)

# Finite polynomial coefficient bridge and its limitations

This note concerns the exact native clock `t_j=j/20`, `0<=j<200`, and
polynomials in the three independent cosine/sine rotor variables. All
controls are polynomial, rational Fourier, or interval design calculations.
No optical record was generated, read, or fitted.

Implementation: `risley_lattice/finite_polynomial_bridge.py`.
Control: `experiments/finite_polynomial_bridge_control.py`.
Report: `experiments/results/finite_polynomial_bridge_2026_09_22/control.json`.

## Exact cubic coefficients are not uniformly observable

The broad separated-speed class contains

`N=(2/5,6/5,27/10) Hz`, with all origin phases zero.

Its absolute frequencies exceed `.3 Hz`, pairwise differences are
`.8,1.5,2.3 Hz`, and circular differences modulo one are `.2,.5,.3 Hz`.
Nevertheless `N2=3N1`. On the X axis,

`u2-4u1^3+3u1=0`,

and on the Y axis,

`v2-3v1+4v1^3=0`.

These identities hold for every time, not merely for the200 samples. Thus
the corresponding degree-three20-column design has exact rank19 on each
axis. In particular the first and second linear coefficients and the pure
first cubic coefficient cannot be recovered separately from an arbitrary
cubic polynomial, even without noise.

This is not a physical hardware ambiguity proof. The nonlinear physical
coefficient manifold can constrain these null directions. A method that
keeps them as physical feasibility variables can still succeed. What is
ruled out is a uniform free-coefficient readout that treats all cubic
Taylor coefficients as known observations throughout this rotor class.

## Exact native quotient at the earlier DFT witness

At speeds `(3.1,1.2,.1) Hz` and zero origin phases, exact Gaussian-rational
Fourier rows modulo200 give these ranks:

- Degree4: both35-column designs have rank35.
- Degree6: both84-column designs have rank84.
- Degree8 X: rank101 of165; every one of the20 selected cubic monomial
  rows changes along some null direction.
- Degree8 Y: rank161 of165; the quadratic rows `q11,q22,q33,q13` are not
  identifiable, while the other selected rows annihilate the exact nullspace.

The implementation returns the complete rational nullspace and tests each
requested coefficient row against it. Rank loss is not silently truncated
away. The degree8 X obstruction also follows from its zero-phase cosine
DFT range having dimension at most101.

For distinct degree-d lattice labels modulo the sample rate, the complex
finite Fourier matrix is full column rank when it has at most200 columns.
Normalized tensor-Chebyshev columns inject into those label columns through
an isometry with disjoint supports. This supplies a sufficient generic
rank condition for degrees3 and4. It is not necessary, and it cannot simply
be applied at degrees6 and8, whose full lattice has more than200 labels.

## A rigorous per-input coefficient enclosure

Let `A` be the200-row normalized tensor-Chebyshev design at certified
nominal rotors; its columns are `2^(support(p)/2) product T_pi(u_i)`.
Let `beta` be the coefficients of the **actual degree-d physical Taylor
polynomial** in this basis. The desired lower monomial coefficients are
`b=B beta`, with B given by the exact Chebyshev-to-monomial map and its
normalization factors.

Choose any computable linear readout R. The implementation proposes the
minimum-L2 readout in binary64 and then verifies its defect with outward
dyadic trigonometry and interval operations. No pseudoinverse rank or
solver status is trusted. For row i, it supplies

- `g_i=||R_i||_1`, exactly aggregated from the binary operator;
- `h_i=sqrt(200)||R_i||_2`, upper enclosed;
- `e_i>=||R_i A-B_i||_2`, including design and arithmetic uncertainty.

Suppose the native input has per-axis error at most eta, the degree-d
physical Taylor remainder is uniformly at most rho, the normalized
Chebyshev coefficient norm is at most M, and

`||(A_true-A)/sqrt(200)|| <= delta_A`.

Then the **finite** enclosure is

`|R_i y-b_i| <= g_i(eta+rho)+(e_i+h_i delta_A)M`.

This follows directly by adding and subtracting `R_i A beta`. It remains
valid at rank loss: the identity defect then records the unobserved
coefficient component. Optical tail and coefficient-norm bounds are
explicit caller inputs; a polynomial control cannot supply them on behalf
of an optical family. Data multiplication/clock errors must be added to
eta or separately certified.

The code also verifies a positive Gram lower bound when possible using
interval Schur/LDL elimination on `A^T A/200-lambda I`. An eigenvalue
calculation proposes lambda but does not certify it. Failure of this
certificate means unresolved conditioning, not a proof of rank loss.

For midpoint phase l2 uncertainty p and frequency l2 uncertainty f,

`delta_A <= sqrt(M2_d*(p^2+(2*pi)^2 mean(tau^2) f^2))`,

where `M2_d=sum_{|m|_1<=d} m1^2` and `mean(tau^2)=39999/4800`.
The proof uses `|exp(ix)-exp(iy)|<=|x-y|`, exact label isotropy, centered
time, and the Chebyshev label isometry. It remains valid with harmonic
aliases and arbitrary nominal phases/frequencies. An independent rotor
box can make this bound large; those correlations should be retained in a
physical profile instead of discarded if the bound is too loose.

## Concrete nonoptical conditioning checks

Degree6 at the zero-phase DFT witness has certified normalized sampling
singular lower bounds `.11241258` (X) and `.34724218` (Y). Its largest
selected-row L1 gains are `47.2752` and `37.7178`.

A genuinely non-DFT fixture at `(3.07,1.17,.14) Hz`, with origin phase turns
`(.02,-.03,.04)`, has certified degree6 singular lower bounds `.30910197`
and `.24520298`, with largest selected-row L1 gains `35.6194` and `40.3178`.
The same fixture's degree8 X lower bound is `.0445381`; its selected-row
gain reaches `210.333`. Degree8 Y's Gram verification does not pass, but
the independently verified readout defects still give conditional row
enclosures; its largest L1 gain is `433.263`.

For illustration, supplying eta=`1e-5`, rho=`1.962e-6`, M=1 and exact
rotors gives worst degree6 selected-coefficient radii from `.0004261` to
`.0005656` across the four degree6 cases. These are supplied-envelope
polynomial examples, not optical recovery trials or a claim that every
fixture lies in the external optical tail family.

## Smaller tails do not remove free-coefficient amplification

For every `u in [-1,1]`, `|T5(u)|<=1` and

`T5(u)=16u^5-20u^3+5u`.

The pair of polynomials `+eta*T5(u3)` and `-eta*T5(u3)` can therefore
produce the identical zero observation under error bounded by eta,
uniformly over all rotor states. Their cubic coefficients differ by
`40 eta`. No method over the unrestricted degree5/6 polynomial family can
guarantee cubic-coefficient error below `20 eta`.

Likewise `T7(u)=64u^7-112u^5+56u^3-7u` gives the lower bound `56 eta` for
degree7/8. At eta=`1e-5` these floors are `.0002` and `.00056`.

This again concerns free polynomials, not physical optical coefficients.
It explains why a degree8 optical tail of order `1e-8` is insufficient by
itself to justify accurate cubic readout under record error `1e-5`.

## The productive next bridge

Keep degree5 through8 coefficients computed from the same physical
hardware. Replace flat Taylor constants/linears by direct native data
features, then invert their small physical correction using the global
positive-gain chart. This can preserve useful dimension reduction without
pretending that unrestricted higher coefficients are independently known.
The associated native-feature theorem is separate from this free-polynomial
certificate and obstruction.
