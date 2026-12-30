> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COMPOSED_OPTICAL_MODULUS_INDEPENDENT_REVIEW_2026_09_27.md)

# Independent review of the composed optical modulus

Date: 2026-09-27. Reviewed:
`COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md`, its imported
rational-outer margin theorem, and the separate universal transfer-gain note.

Verdict: the constant `120000000000` with exponent `1/4` is a valid
conservative modulus under the stated exact optical identities and outer
prior. It applies first to pairs of transmitted forward states, including
critical exit limits. It also extends to the proposed globally defined
clipped construction, with the raw-direction convention specified below.
It does not prove inverse stability or a practical finite search bound.

## Quantifiers and the extension

Both inputs must lie in the rational outer physical prior, with
`rho=||theta−theta'||_infinity<=1` in the eighteen **transformed** physical
coordinates. The norm is not an angular distance in degrees. There are
200 ideal-grid samples, indexed `0,...,199`. The conclusion is in the
maximum norm of the output coordinates.

For admissible pairs, the first tilted exit has the prior-wide normalized
root margin `r1>213/1000`; later roots may equal zero. Square-root continuity
therefore gives a Lipschitz first stage and a one-half exponent at each of
the following stages, yielding a one-quarter exponent. This is a proved
upper modulus, not a proof that the exponent is optimal. The value margins
do not supply uniform later-root derivative bounds or a `C2` theorem.

The extension requires the following distinction. Project each raw tangent
onto `[-1,1]`, compute its nonnegative root, and form the **raw rotated unit
pair** `(u,t)`. Propagate raw `u` to the next prism and use that same pair in
`E=Qt−Vu`. Clamp `t` only where it is a transfer denominator; similarly
clamp `D` in denominators. Do not substitute the clamped `t` into the raw
unit pair or branch numerator. Then `|u|<=1` throughout and `E=R*r>=0`,
including outside the transmitted parameter set.

The first root margin holds on the entire rational outer prior, even where
later prisms fail transmission. It follows from the prior-wide first-stage
raw tangent bound `|q1|<977/1000`; it does not rely on later admissibility.
Every later glass root remains positive because `n>=13/10` and `|x|<=1`,
giving `B>4/5`. Thus this extension is defined throughout the outer prior.
Fixed interval projections of denominators and transfer/composed quantities
preserve genuine states because those intervals are already proved for
such states. The extension's fit alone is not a physical solution.

## Independent constant check

The exact Cayley rotor derivative has squared norm `4/(1+h²)²`. Initial
phase, amplitude, and `k<=199` therefore give a rotor difference below
`135*rho`. Independent difference estimates recover the proposed bounds
`46*rho` for normalized face cosine and `136*rho` for normalized face sine.
The glass root derivatives are bounded on the whole convex rectangle by
`|B_n|<3`, `|B_x|<2`, giving

```
|Delta q| <= 2|Delta x|+320*rho.
```

The first root factor is below five. Later roots satisfy
`|sqrt(1-q²)−sqrt(1-q'²)|<=sqrt(2|q−q'|)`, also after nonexpansive
tangent clipping. These inequalities reproduce all three stage direction
constants in the reviewed note.

For the gain quotient, use `Q,R<211/200`, `B<2`, `|V|<=1/3`, and
the interval caps on the clamped denominator factors. Independently bounding
the change of `BE` and twice the change of the denominator yields

```
(591/100)|Delta t|+(2/3)|Delta u|
 +(2099/300)|Delta x|+(163899/200)*rho.
```

This is strictly below the note's `7,1,9,824` numerator coefficients.
The denominator lower bound is exactly `2241/1000000`. The clipped-quotient
lemma applies: on active pieces, its partial derivatives are bounded by
`1/m` and `max(|L|,|U|)/m`; on saturated pieces they vanish. Integration on
the segment with denominator at least `m` proves the asserted difference
bound without assuming an unclipped quotient range.

For `Bg=A*x/B`, `|x/B|<=5/4` and
`|Delta(x/B)|<=5|Delta x|+5*rho`. The slope bound and the polynomial
recursions for `K,H,J` then give the published constants. Finally the exact
affine output formula yields a coefficient strictly below `120000000000`;
the exact rational coefficient is stored in the accompanying report.
The separately improved bound `A<11/8` is not needed for this conclusion.
Its correct sign identity is
`A−1=−m*C*(u+m*t)/(t*(B−m*x))`; independent expansion confirms the
opposite-sign numerator used by the gain proof.

## What the exclusion gate establishes

A box center and its box must be in the outer prior, with radius at most
one. The globally defined extension lets an enclosure routine use even a
nontransmitting center. If a verified center residual exceeds
`eta+C*r^(1/4)`, the box contains no compatible transmitted state.
Evaluation error must be subtracted from the center residual or otherwise
placed conservatively. This is a conditional exclusion theorem, not a
claim that every noncompatible box passes that gate.

For a region with a quantified extended-residual gap `gamma>0`, the stated
radius `(gamma/(2C))^4` and evaluation allowance below `gamma/2` suffice.
Infeasible states can nevertheless fit the extension, so original physical
guards need independent rejection gates. Critical or ambiguous compatible
cells must survive. Compactness does not provide a numerical gap, a useful
cover size, global uniqueness, or a desired hardware-localization radius.
An executable validated extension/enclosure routine is still absent.

Control: `experiments/composed_optical_modulus_independent_review_2026_09_27.py`.
Report: `experiments/results/constructive_turbo_2026_09_27/composed_optical_modulus_independent_review.json`.
All tests are free algebra and exact scalar bounds. No optical observations,
states, forward calls, extension evaluations, optical graph contractions,
or inverse trials were used.
