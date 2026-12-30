> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ROBUST_GEOMETRY_RETURNS_INDEPENDENT_AUDIT_V25_2026_09_27.md)

# Independent audit of approximate geometry returns

The v25 near-return theorem and its exact scalar checker are sound on the
declared full seven-degree effective-sine cube. The constants preserve the
same unknown glass and beam across each row pair. No optical or rotor input,
state, expression, derivative, record or observation was evaluated in this
audit. Its numerical matrices are unrelated rational algebra fixtures.

The local normalized function is the original `W=b*T/(B*R)`, with
`P=1/M=v*T/(B*R)`. The factor B is essential. Independent free-symbol
differentiation checks both W derivatives after eliminating the two unit
direction identities. The outgoing vertical factors cancel before absolute
bounds are applied. The frozen contact identities likewise yield the claimed
P derivatives. Signed contacts are bounded in absolute value; their signs
are not presumed favorable.

The stronger frozen contact bound `|Dcontact|<37/256` is justified by

    D=s{c[1-n²(R/T)³]+s(n²-1)(q/T)³}.

Here T>=nR makes the first bracket nonnegative and at most one, while
`(n²-1)/T³<5/4` follows from `n²-1>=69/100`. With `|s|<=1/8` this gives
the bound directly. This proof is retained in the v10 independent response
audit; its author note's weaker 1/5 estimate alone would not justify the
new smaller constant. All stage root, cosine, Delta and gain bounds are
strict whole-domain envelopes, not values of an evaluated ray.

For an independent chain check, write

    U=P1*P2*W3, V=W1+P1*W2.

Then the six derivative upper bounds follow directly from

    U_3=P1*P2*Ws3,
    U_2=P1*(Ps2*W3+P2*Wa3*fs2),
    U_1=Ps1*P2*W3+P1*Pa2*fs1*W3+P1*P2²*Wa3*fs1,
    V_2=P1*Ws2,
    V_1=Ws1+Ps1*W2+P1*Wa2*fs1, V_3=0.

The displayed right sides stand for nonnegative envelope products in the
controls, not equalities of signed derivatives. They exactly reproduce the
author's rational chain and round strictly below `(306,296,307)` and
`(14,10,0)`. The terminal zero is a genuine dependency of the normalized gap
column. The note does not assert these partial bounds in glass, beam or the
other nonlinear coordinates.

The comparison proof is not based on a midpoint or a sampled path. It
replaces upstream coordinates by a single pair endpoint to make a virtual
exact-return pair. The proved independent seven-degree cube contains this
hybrid and each coordinate segment. The fixed candidate hardware is kept
throughout. The proof cannot be extended to arbitrary fifteen-degree
endpoints by the same argument without an additional path theorem.

Writing the guaranteed desired components as A and B, the leakage as E and
the other component cap as H gives `|det|>=A*B-E*H`, only after A and B are
positive. The checker enforces those two guards as well as a strict positive
determinant surplus. A positive product of two negative putative component
floors is correctly refused. Equality and zero target increments remain
unresolved. Generic fixtures include all sign orientations, larger desired
components, non-extreme leakage, and rank-one counterexamples when the
allowance fails. Such counterexamples concern the entry-box relaxation;
they are not optical ambiguity examples.

The four original endpoint gains occur with multiplicity and give the
factor `(3/8)^4=81/4096`. Different axes may be used for the two edges, but
each edge must use its own consistent axis. If the useful axes vary with
the nonlinear candidate, a sum of all four squared minors retains the
pointwise bound. This does not supply a single fixed axis choice uniformly.
Positive source masses and the original selected-row Schur formula are
still necessary to infer four-affine rank. Original RMS sample counts and
residual budgets are not replaced by pairwise budgets; this scalar checker
does not itself compute a data exclusion or residual certificate.

The checker freshly reconstructs every scalar bound and compares typed
content. Mutation, changed context, malformed inputs and Boolean/integer
aliases are refused. Its source, row-premise and clock-coverage flags remain
false even when its conditional arithmetic inequality is proved. An
impossible supplied scalar premise can yield a vacuous conditional theorem;
the checker is not an existence oracle or an authenticator of actual rows.

The retained Boyd--Vandenberghe Appendix A.5.4 supports the standard SVD and
Gram-norm observation used for interpretation. The specialized determinant
leakage bound is proved here without invoking an external inverse theorem.
The audit checks the retained read-scope bindings, not a new whole-book read.
The remaining physical obligation is to certify the same actual return
premises over a nonlinear candidate set and obtain a useful original-data
gap. No complete clock coverage, positive optical instance or full18
reconstruction is claimed.
