> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FULL18_RECOVERY_TARGET.md)

# The target for complete full-18 inversion

September 16, 2026. Research assessment from the current repository and primary
literature. No builds, installations, optical evaluations, or inverse runs were
performed for this assessment. The immediate experimental route is the physical
weak-prism dictionary; this note preserves the separate all-solution research
direction and its completion requirements.

## A concrete target

A complete inverse must either return an estimate meeting the stated native
accuracy for every compatible system, exhibit compatible alternatives that
prevent that guarantee, or prove physical inconsistency under the declared
model and error allowance. Completing only a local optimization or enumerating
some roots does not meet this target. No reviewed source gives a practical
universal algorithm for the present archive.

The archive has 15,759 certified locally injective admissible truth-centered
boxes. Those results do not establish global uniqueness or locate the boxes
without truth. At exactly zero wedge, speed and phase are invisible; a universal
method must resolve this as ambiguity rather than invent those coordinates.
That exact degeneracy does not classify the locally injective archived cases.

## The strongest algebraic reduction to pursue

The exact transfer construction yields y=beta(q)+A(q)ell, with fourteen nonlinear
physical coordinates q and four unknown affine coordinates
ell=(d_W,gap,source_x,source_y). On a chart with a nonzero four-row minor M=A_I,

\[
 \ell=\operatorname{adj}(M)(y_I-\beta_I)/\det M.
\]

Each other equality becomes

\[
 \det(M)(y_k-\beta_k)-A_k\operatorname{adj}(M)(y_I-\beta_I)=0.
\]

Eighteen selected scalar observations thus give fourteen nonlinear physical
equations, still with necessary algebraic radical auxiliaries. All eighteen
physical coordinates are recovered outputs. The chart condition det(M)!=0,
other nonzero minors, rank-deficient strata, physical root signs and native
priors must all be retained. Nine arbitrary sample pairs are not known to give
a finite or nonsingular inverse. Extra observations remain required filters.

Full-column-rank Jacobian certificates on the complete prefix imply that the
four affine columns are independent at each certified truth. They do not prove
that one fixed four-row minor works for all candidates or cases.

Substitute rational assignment variables before choosing a homotopy. Preserve
sparse radical equations or algebraic extension structure where full substitution
would explode degrees. The 903-variable quadratic graph is a useful exact
representation, not a justification to track 2^903 total-degree paths. Unique
auxiliaries on a physical real branch do not remove their other complex branches.
The reduced algebraic degree is currently unknown.

## Homotopy as an all-root engine

Parameter homotopy can reuse a complete generic solution across many records
with the same polynomial structure. It requires all start solutions; one known
solution transports one branch. A square minimal observation family is a more
appropriate generic family than arbitrary overdetermined observation vectors,
which will generally be inconsistent.
[Official parameter-homotopy guide](https://www.juliahomotopycontinuation.org/guides/parameter-homotopies/).

Polyhedral and multihomogeneous methods can reduce path counts compared with
total degree. Coordinate-zero solutions must be included: zero wedges and zero
speeds are permitted here, so a torus-only solve would omit allowed strata.
[Official polyhedral guide](https://www.juliahomotopycontinuation.org/guides/polyhedral/).

Certified path tracking has rigorous well-posedness and conditioning hypotheses.
Its bit complexity depends on condition length; this is not a uniform inexpensive
bound for weak optical instances.
[Beltran--Leykin](https://arxiv.org/abs/1105.5992).

A complete isolated-root result needs a justified total count or complete start
fiber, every path accounted for including infinity and singular endpoints,
certified distinctness and reality, and physical filtering. Numerical monodromy
stopping or a tolerance-based trace test is not by itself an exact completeness
certificate. The current documented trace-test option has a numerical tolerance
and restricted applicability.
[Official monodromy documentation](https://www.juliahomotopycontinuation.org/HomotopyContinuation.jl/stable/monodromy/).

## Certifying roots versus certifying that none are missing

alphaCertified certifies supplied square-system approximate roots; its original
overdetermined validation is explicitly heuristic. Current interval certification
likewise addresses isolated nonsingular square roots. These are useful components,
not completeness proofs.
[alphaCertified](https://arxiv.org/abs/1011.1091),
[Breiding--Rose--Timme](https://arxiv.org/abs/2011.05000).

An exact rational univariate representation can encode a finite component by a
univariate polynomial and rational coordinate functions. Exact root isolation
then supports exact remaining-equation and branch tests. Hybrid numerical-to-exact
reconstruction and singular-root deflation have published certification theory.
[Akoglu--Hauenstein--Szanto](https://arxiv.org/abs/1408.2721).

The msolve implementation supports dimension/degree computation and real-root
isolation for rational systems with finitely many complex roots. It is a credible
symbolic comparator. No runtime for this optical system is established.
[Official msolve documentation](https://github.com/algebraic-solving/msolve/blob/master/README.md).

## Noise and exceptional strata

At eta>0, compatible parameters generally form a continuum. Enumerating roots of
selected observation equalities cannot represent this feasible set. Preserve the
inequalities and use a semialgebraic description, certified covering, or exact
quantified accuracy decision. At eta=0, stored floating-point observations need
not lie on the image of the mathematical forward map.

Real quantifier elimination decides feasibility and native-tolerance questions,
including strict boundaries and positive-dimensional sets. This proves finite
decidability, not a practical archive runtime. See the precise formulations in
[ALGEBRAIC_INVERSE_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALGEBRAIC_INVERSE_THEORY.md) and
[Basu's survey](https://www.math.purdue.edu/~sbasu/raag_survey2011_final-sep4-2014.pdf).

Discriminant stratification separates regular finite fibers from exceptional
parameter values and can organize reusable continuation. Exceptional strata
still require separate solution; they cannot be discarded as nongeneric.
[Lazard--Rouillier](https://www.ricam.oeaw.ac.at/specsem/srs/groeb/download/RouillierNew_lr05.pdf).

The exact ideal time grid and the stored floating-point grid are distinct
contracts. Their discrepancy requires justification. The existing ten-sample
ideal-grid feasibility witness is not an archived all-18 recovery result.

## The next meaningful algebraic milestone

Before considering any population homotopy campaign, export a minimal inverse
for an actual archived record and assess its dimension and defensible algebraic
degree/path count. Then require complete physical-root or compatible-set
accounting for one record. The complete accounting, rather than a small residual
or a weak marginal bound, is the success criterion.

Cases 271161, 357166 and 723421 are documented examples spanning repaired
initialization, exact speed collision, and an extremely weak wedge. They are
development examples, not a proposed new held-out success-rate study. Their
saved estimates may propose roots; truth must remain outside solving and branch
selection. Any computational work needs a separately stated budget and must
honor the standing prohibition on restarting the archive campaign.

The unknown algebraic degree and singular structure are the decisive missing
facts for this route. An exact reduction plus a mature solver is not yet evidence
that every archived case can be recovered quickly or uniquely.
