> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COMMON_BASELINE_AFFINE_INDEPENDENT_AUDIT_V18_2026_09_27.md)

# Independent audit of the common-baseline affine specialization

September 27, 2026. Verdict: the source-specific factorization and complete
sixteen-corner theorem are sound. The proposed source corner compiler remains
unimplemented, and no optical enclosure or full inverse result follows from
this audit. No frozen file was modified.

I read the final author note, control and report, and the actual baseline and
feature construction in `shared_flat_baseline_v18_2026_09_27.py`. That source
uses one distance `d_W` in every feature `d_W*A*u`; its two baselines are
`p+(6+2*gap+d_W)*beam_tangent+plate_term`. The plate term is independent of
all four affine coordinates. These are exactly the hypotheses of the new
factorization, with native distance strictly positive. This inspection did
not compile or evaluate an optical expression.

For one fixed signed dual, let `w_a=sum_k lambda_ka`. Positive homogeneity of
the two-endpoint gain support gives

    H = sum_a w_a*(p_a+(6+2g+d)*t_a+C_a)
          + d*sum_(k,a,j) max(m_kaj*lambda_ka*A_j*u_kaj,
                             U_j*lambda_ka*A_j*u_kaj).

Consequently the constant term, distance coefficient, gap coefficient and
two source coefficients are precisely those in the author's equation (1).
No wedge, rotor or dual sign assumption was used. The normalized gain bounds
and the dual are fixed for this certificate; silently making either depend
on the affine hardware would invalidate this argument.

For each common nonlinear point `q`, affine barycentric interpolation puts
`H(q,Z)` between its sixteen corner values, including singleton coordinates.
Taking the supremum over `q` commutes with the finite maximum over corners.
No convexity of the nonlinear cell is needed. If additional source constraints
couple `q` and `Z`, this Cartesian-product value remains an outer upper bound;
the theorem does not assert equality on that restricted physical set.

Each complete corner expression must retain the same `q` in its baseline
and support terms. Independent coefficient enclosures are still safe upper
bounds, but may be strictly looser. The maximizing distance endpoint can
change sign with `q`, even when an axis has zero total dual mass. A midpoint
choice or an omitted corner has no general upper-bound guarantee. The
original source domains, all row qualifications, exact clock, original
sample count and separate axis noise budgets remain necessary for a future
actual-source exclusion certificate.

The independent control imports no optical module. It compares the raw and
factored supports at 100 distinct exact generic points, including all
sixteen hardware corners for each of five unrelated nonlinear values.
Twenty additional barycentric identities check the full four-coordinate
interpolation, and a singleton-box fixture verifies degenerate faces. The
control also tests negative distance, negative support, a missing maximizing
corner, variable hardware-dependent dual/gains, and loss of common-variable
correlation. These finite comparisons corroborate the algebra; the proof
above supplies the universal quantifiers.

I inspected the retained Boyd--Vandenberghe author text, Section 3.2.3 and
Section 8.1.3 (printed pages 80--81 and 401--402). Its pointwise support and
projection-dual statements match the author's use. The weak support
separation inequality needs no optimizer or strong-duality claim. This
literature supplies established convex analysis; the new specialization is
the actual positive-distance factorization. The exact fixed-feature profile
and its attaining dual were already established in the v18 baseline note.

The independently generated report binds the final author note, script,
report, actual baseline module, and retained primary-source metadata/text.
All numerical checks here are generic rational algebra. Optical states,
records, observations, rotor evaluations and optical expression evaluations
are all zero.
