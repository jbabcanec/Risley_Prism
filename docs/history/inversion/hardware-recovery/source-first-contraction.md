> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_FIRST_CONTRACTION_2026_09_22.md)

# Exact source elimination and a three-wedge contraction

Eliminating the two fitted-DC source coordinates first gives a stronger
inner physical chart. At signed wedge sines |A_i|<=1/80, the three-wedge
map has **q<=0.803148672** over the full glass, distance, gap, source and
independent beam prior. At |A_i|<=1/160, **q<=0.568597237**. No new optical
or physical-box evaluations were needed: the bounds aggregate the existing
complete covers.

This is a different projected map from the five-feature Euclidean
projection. The two maps agree at an exactly feasible noiseless member of
the same free-hardware fiber. Their noisy candidates and error bounds
must not be identified without a separate argument.

## Global clipped source elimination

Fix the seven free physical coordinates (n1,n2,n3,d,g,t_x,t_y), the rotor
parameters and three wedge sines A. The full optical output is affine in
each axis's own source position. Let P0 be that axis's fitted-DC extractor.
Then

    P0 F(A,p) = B(A) + S(A)*p,
    S(A) = 1 + P0 R_p(A),    R=F-P1.

The source-dependent leading rotor columns are annihilated by P0. With
k0=1/sqrt(gamma), gamma=0.72, the saved all-state derivative bounds give

    S(A) >= m = 1-k0*R_p > 0.

The minimum m is 0.997487221 at Amax 1/80 and 0.999408885 at Amax 1/160.
For any target DC b, define

    p(A) = clip((b-B(A))/S(A), -5, 5).

This is continuous, always physical, and requires no nonzero wedge or
special source assumption. It solves the DC equation when the affine root
lies in the source prior; otherwise the returned source is an endpoint.

On an unclipped piece, implicit differentiation yields

    dp/dv = -(P0 R_A / G0)/S,

where v_i=G_i(0)*A_i and G0 denotes the three zero-source leading gains.
On a clipped piece the derivative vanishes almost everywhere. Since the
source stays in [-5,5], the saved physical derivative bounds apply in either
case. Piecewise differentiability and line integration on the wedge
rectangle give the global Lipschitz bound; the target b may be arbitrary.

The Y source is eliminated independently after A is selected. It has the
same positive coefficient bound and no feedback into the X-axis map.

## Three-coordinate physical map

The fixed free hardware defines the rectangular domain

    -Amax*G_i(0) <= v_i <= Amax*G_i(0).

The coordinate scales depend on the chosen free hardware, but are constant
throughout its inner solve. All G_i(0) are positive. The global upper bound
G_i(0)<300 gives rectangle diameter below 13 at Amax 1/80 and below 6.5 at
Amax 1/160.

Let beta_i=(k_i-1)*t_x/k_i, so that G_i(p)=G_i(0)-beta_i*p. From each
saved X-axis parameter box define

    r_i = R_Ai/G_i(0),       h = ||r||_2,
    kL = sqrt(2/gamma),      s = Amax*||beta||_2,
    d = max_i 5*|beta_i|/G_i(0),
    m = 1-k0*R_p.

The clipped-source derivative satisfies ||dp/dv||<=k0*h/m. The three
extracted X linears have leading term G_i(p(A))*A_i and the extracted
physical remainder. Their defect from v has derivative norm at most

    q3 = d + kL*h + (s+kL*R_p)*k0*h/m.

The three terms respectively charge variation of the leading diagonal
gain, the direct physical remainder, and both the leading and remainder
feedback through the eliminated source. The collective linear extractor
norm is used; three separate output-row bounds are not summed.

Projecting the correction onto the v rectangle is nonexpansive in its
Euclidean norm. With exact evaluation and projection, this gives a global
three-coordinate contraction at every fixed choice of the seven free
hardware parameters. Every feasible initialization converges to a unique
projected inner candidate. Arithmetic and finite-step error must be charged
in an execution theorem.

## Separate data perturbation bound

For perturbations of the fitted X DC and three X linears, the projected map
changes by at most

    ||Delta b_linear||_2 + B*|Delta b_DC|,
    B = (s+kL*R_p)/m.

The global B is below 0.009376149 at Amax 1/80 and 0.003729169 at Amax 1/160.
The DC and three linears are extracted collectively from the same X record.
Consequently an X-axis RMS discrepancy eta gives the sharper map
perturbation bound sqrt((2+B^2)/gamma)*eta. Fixed-point error divides this
bound by 1-q3, with a separate finite-iteration and execution-error term.
Y data changes the afterward-eliminated Y source and does not feed back
into the wedge iteration. This does not by itself certify a full-record
residual or choose the seven free hardware parameters.

## Exact aggregation and scope

`source_first_contraction_control.py` checks the source hashes and complete
geometry covers, then evaluates only interval gain formulas on the saved
axis boxes. It aggregates 288 boxes for Amax 1/160 and 1448 for Amax 1/80.
The report is
`experiments/results/constructive_turbo_2026_09_22/source_first_contraction.json`.
It records exact per-box q3 bounds, source margins, feedback constants and
the worst box. The implementation is
[`source_first_contraction.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/source_first_contraction.py).

The root agent independently audited source affinity, clipping and the
almost-everywhere derivative argument, zero-source gain coordinates,
leading gain variation, both feedback terms and the independent Y-source
elimination. The original five-feature certificates remain unchanged.

The separate finite-step and data-error composition is in
[`NATIVE_SOURCE_FIRST_CHART_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NATIVE_SOURCE_FIRST_CHART_2026_09_22.md).
At Amax 1/80, it gives a wedge-vector error below 0.000394185 degrees from
128 updates with per-update error at most 1e-12 and X-record RMS error at
most 1e-5. That comparison requires the true seven free hardware values and
true rotors; it does not identify those remaining parameters.

All statements retain the sampling and physical prior stated in
[`DIRECT_FEATURE_CONTRACTION_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/DIRECT_FEATURE_CONTRACTION_2026_09_22.md).
They give a finite-dimensional inner physical construction, not a claim
that all measured features are feasible, that the remaining seven
parameters have been recovered, or that an optical scan has been fitted.
