> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_COMPLEX_STRIP_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the uniform complex strip

The strip proof passes. Its constants cover the original optical response
for arbitrary native real hardware/source values and all signed wedges in
[-7,7] degrees. This is a holomorphic extension in rotor phases, not complex
hardware or an enlarged physical wedge domain. No numerical optical point,
state, observation, expression or derivative enclosure was evaluated.

The root argument is valid globally: each complex radicand differs from its
corresponding positive real radicand by less than that real value. It therefore
stays in the open right half-plane, where the principal square root is one
holomorphic branch. Its difference from the real positive root is at most
the radicand difference divided by the real root. This requires no unrelated
choice of square-root sheet on different parts of the torus.

For the closed phase strip of width1/128, the elementary exponential bound
gives effective-sine perturbation at most1/1016<1/1000. An independent
product-error calculation reconstructs every B,q,T,R,b,v difference from
primitive sum/product identities. It reproduces the author's exact rational
stage envelopes, verifies both root-disk inequalities and positive T/v
denominators, and closes the outgoing-direction induction. It uses the
frozen REAL quantity caps as hypotheses, not numerical complex ray samples.

The gain error correctly subtracts the real ratio before taking absolute
values. Its numerator contains all cross terms, including both delta-B
delta-R and delta-v delta-T, with positive denominator
(V-delta-v)(T_lower-delta-T). The independent product-error implementation
reproduces the saved gain envelopes and the strict rounded caps7/5,8/5,4.
The original P0=p+6tan(beta) and both gap legs are retained. The final
position envelope315964/325 is below1000; twice that bounds the complex
paired signal below2000. Thus no zero-beam or zero-source simplification
is hidden in the norm bound.

The infinite-strip function is periodic and agrees with the original real
trace. Contour shifting therefore justifies the stated Fourier coefficient
bound. The lattice generating function ((1+r)/(1-r))^3 and the rational
interval127/128<exp(-1/128)<128/129 independently reproduce the order-three
majorant range between33 and34 billion. This is an assessment of a very loose
UPPER-BOUND FORMULA, not evidence that any physical remainder is large.
The audit confirms that useful order-three accuracy and full18 recovery
remain unproved.

Evidence: experiments/seven_degree_complex_strip_independent_audit_2026_09_27.py.
The report binds the final author note, scalar control and PASS82 report.
