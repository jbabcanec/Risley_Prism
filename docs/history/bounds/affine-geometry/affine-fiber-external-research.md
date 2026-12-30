> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md)

# External research: certified partial minimization and adjustable fibers

September 27, 2026. Primary full texts were retrieved and read. No optical
observations, optical states, forward calls or graph contractions were used.
The accepted affine-profile implementation and its proof/audit are unchanged.

**Recommendation:** retain the exact minimax LP. A small, useful next component
is an optional finite policy of certified affine witnesses, which can improve
the upper bracket across interval coefficients without a rank assumption.
This does not improve an already exact lower bound on the same independent
coefficient box. It is not a solution to the main global-exclusion bottleneck.

## What is already in this repository

`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md` already has the fourteen-dimensional
nonlinear domain with all four affine unknowns free, exact fibers at K=0,
signed residual combinations before interval enclosure, and midpoint-profile
lower/upper perturbation bounds. `ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md`
already proves linear coefficient contraction on a bounded-data class. These
are not new contributions of the September 27 research or profile notes.

The current `affine_fiber_profile_2026_09_27.py` adds an exact finite rational
solver, actual symbolic row binding, and fresh proof replay. The following
literature clarifies which external results apply to that component.

## Primary sources and their actual hypotheses

**1. Adjustable robust optimization gives the relevant quantifier distinction.**
A. Ben-Tal, A. Goryashko, E. Guslitzer and A. Nemirovski, *Adjustable robust
solutions of uncertain linear programs*, Mathematical Programming 99,
351–376 (2004), [DOI](https://doi.org/10.1007/s10107-003-0454-y),
[original author-hosted full text](https://www2.isye.gatech.edu/~nemirovs/MP_Elana_2004.pdf).
Definitions (5)–(6), Theorems 2.1–2.2 and 3.1, and the beginning of Section 4
were read. Original printed page 355 was also rendered to check the hypotheses.

Their adjustable counterpart has `forall uncertainty, exists adjustable
variables`; the ordinary robust counterpart has `exists one variable vector,
forall uncertainty`. The second can be strictly more conservative.
Theorem 2.1 equates them under constraint-wise independent uncertainty plus
a compactness condition. Our two signed inequalities for each absolute
residual share the same uncertain coefficients, so that independence premise
does not hold. The full hardware box supplies compactness, but not independence.

Theorem 2.2 reduces a finite-vertex uncertainty set to a finite LP only with
**fixed recourse matrix**. Theorem 3.1's tractability of affine adjustable
policies also requires fixed recourse. Here the adjustable vector is
z=(d,g,s_x,s_y), and its coefficient matrix A varies with upstream hardware.
These theorems therefore do not justify checking only coefficient corners or
claiming a tractable exact adaptive profile. Section 4 explicitly treats the
extra difficulty of uncertain recourse; affine policies then create quadratic
uncertainty expressions and need additional relaxation/certification machinery.

**2. Orthant interval LPs are established, rank-independent interval algebra.**
Milan Hladík, *AE solutions and AE solvability to general interval linear
systems*, [primary arXiv full text, 1405.7675v1](https://arxiv.org/html/1405.7675v1).
Sections 2.1–2.3 and 3.1–3.2 were inspected, including the orthant decomposition
in Proposition 3 and the differing necessary/sufficient quantifier orders in
Proposition 9.

The midpoint/radius description replaces absolute coordinate values by signed
coordinates on each orthant, giving linear inequalities without a nonsingular
matrix premise. This is the classical framework underlying our recent
optimistic/robust sign LPs; that algebraic idea is not new. The source also
distinguishes existence of one AE solution from AE solvability, where the
solution vector may change after universally quantified parameters are known.
Its general complexity discussion rules out treating a short LP description
on each orthant as a dimension-independent global complexity guarantee.

The paper's independently varying interval entries must not silently replace
the shared optical coefficient map C(q). Such replacement is an outer
relaxation. In particular, the stacked A and −A residual rows have linked
entries. Our replayed row construction preserves those signs; a generic
interval-system translation must preserve the links or acknowledge the extra
relaxation.

**3. Nonsmooth variable projection does not provide the missing global gate.**
Tristan van Leeuwen and Aleksandr Aravkin, *Variable Projection for NonSmooth
Problems*, SIAM Journal on Scientific Computing 43(5), S249–S268 (2021),
[DOI](https://doi.org/10.1137/20M1348650),
[primary full text, arXiv:1601.05011v6](https://arxiv.org/html/1601.05011v6),
[author institution record](https://ir.cwi.nl/pub/30835).

Section 2 assumes Lipschitz partial gradients (A1) and uniform strong convexity
of the eliminated block (A2). Lemma 1, Theorem 2 and Corollary 3 then control
the minimizer map, projected gradient and its Lipschitz constant. The paper
states convergence to a stationary point. Our bounded Chebyshev LP may have
multiple minimizers, zero gain and changing rank, and its maximum absolute
residual is nonsmooth in the coupled variables. Those assumptions are not
available. Adding a positive quadratic penalty would change the profile and
would require an explicit error budget; it cannot silently replace the
deterministic minimax certificate.

A closer-looking interval solver also has a disqualifying premise:
Sergey P. Shary and Behnam Moradi, *Solving interval linear least squares
problems by PPS-methods*, [primary full text, arXiv:2001.07146v1](https://arxiv.org/html/2001.07146v1),
requires every matrix in the interval matrix to have full rank (Section 1.1).
It encloses Euclidean least-squares solution sets through a symmetric extended
system. Its parameter-partitioning idea is relevant, but that particular
algorithm/theorem is not a replacement for our rank-changing bounded minimax
fiber.

## Concrete next implementation: a finite adaptive upper certificate

For a coefficient realization C=(beta,A), let

```
phi(C,z) = max_i (|beta_i + A_i z - y_i| - eta_i)_+,
V(C)     = min_(z in Z) phi(C,z).
```

The current robust branch seeks one z that bounds phi for every C in a box B.
Its best possible value is `min_z max_C phi`, which can exceed
`S(B)=max_C min_z phi`. The profile upper needs only the latter quantifier
order. Both keep ONE shared z across every sample and both axes for each C.

Cover B by finitely many closed coefficient boxes B_s. In every leaf retain
a full-box hardware witness z_s and an exact proof
`phi(C,z_s)<=U_s` for all C in B_s. Then

```
S(B) <= max_s U_s.
```

The certificate is a finite choice rule: given C, use any leaf containing C.
No minimizer continuity, matrix inverse, rank or positive source gain is
needed. The existing module already supplies the per-leaf witness and bound.
A future separate wrapper should verify exact cover, parent/child coefficient
containment, actual row/data mapping and every leaf proof. Unfinished leaves
must retain a parent witness/bound; a resource cap must never remove coverage.
Restricting a parent witness to a child is always valid, so taking its minimum
with a new child bound makes refinement monotone.

The convergence mechanism is the old uniform same-hardware perturbation
bound, applied here to the quantifier gap. With midpoint C_s and

```
e_s = max_i(beta_radius_i + sum_j A_radius_ij max(|Z_j.lower|,|Z_j.upper|)),
```

an affine witness within delta_s of V(C_s) satisfies
`sup_(C in B_s) phi(C,z_s) <= S(B_s)+e_s+delta_s`.
Thus `max_s U_s-S(B)` can be made arbitrarily small as coefficient widths
and certified inner gaps shrink. This is a direct compact-box consequence,
not a claim that a useful partition is cheap or a new general convergence
theorem. For correlated optical C(q), it approximates the rectangular outer
family's S; it does not prove closeness to the smaller realizable optical set.
The exact constants, policy regret and resource-gap qualifications are derived
separately in
`COEFFICIENT_PARTITION_PROFILE_ADDENDUM_2026_09_27.md`.

A concrete exact abstract regression needs only sixteen leaves. Let
Z=[−2,2]^4 and use four residuals z_j plus a fifth residual c·z−5, with
c_j in [1,2]. Then

```
V(c)=5/(1+sum_j c_j),       max_c V(c)=1,
min_z max_c phi(c,z)=5/3.
```

The fixed-C lower follows from `|z_j|<=rho` and
`5<=rho+sum c_j z_j<=rho(1+sum c_j)`; equality takes every z_j=V(c).
For a common robust witness, the scenarios c=(1,1,1,1) and c=(2,2,2,2)
already imply rho>=5/3; z_j=5/6 attains it.
Split each c_j at 3/2. For each of sixteen boxes, let l be the sum of its
lower endpoints. The upper sum is l+2. Choosing every z_j=5/(l+1) makes
both extreme fifth-row residual magnitudes equal to z_j, so U_s=5/(l+1).
The largest leaf bound is exactly 1. These are rational identities, not an
optical experiment or a reported new recovery success.

## Where this helps, and where it cannot

For an independent coefficient box, the exact optimistic oracle already gives
`L(B)=min_(C in B) V(C)`. Consequently any exact cover satisfies
`min_s L(B_s)=L(B)`. Splitting coefficients can improve an unfinished numerical
lower certificate but cannot improve this exact mathematical lower bound.
The missing optical exclusions still require tighter joint coefficient
information from the SAME upstream hardware, such as the already-known signed
combinations before enclosure, validated correlated models, or subdivision of
the fourteen physical coordinates. Allowing each sample its own hardware
would invalidate the inverse problem.

The adaptive wrapper is most useful when interval arithmetic around a center
causes the common-witness upper to dominate the bracket. It should be optional,
not the next large global search. It also cannot supply clipped-extension
coefficient enclosures at an unphysical center; those remain a separate source
obligation. Neither its witnesses nor a zero profile prove optical existence.

Primary text evidence and retrieval hashes are stored under
`experiments/results/universal_attack_2026_09_27/research_affine_fiber/`.
