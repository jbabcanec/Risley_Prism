> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_TUBE_V17_2026_09_27.md)

# A shared-cell terminal tube with one RMS budget

This note supplies a necessary exclusion certificate for an entire shared
upstream cell. It does not solve a fixed upstream inverse and then substitute
that point for the cell. The new code is
`risley_lattice/terminal_tube_v17_2026_09_27.py`.

The September 17 `T5_TERMINAL_ROTOR_REDUCTION` already separated the last
three rotor coordinates from fifteen unknown upstream coordinates, retained
noisy inverse fibers, and identified the remaining global confinement problem.
The v16 `TERMINAL_OUTPUT_BAND` improved the scalar monotonicity bands and added
a center-free recurrence rectangle gate. Neither is a new dimension reduction
here. The present addition is a joint squared-residual tube and a whole-cell
Fenchel certificate that charges the original per-axis RMS budget once. The
continuous rotor support is the existing exact Bernstein certificate. Exact
collection and source-domain retention reuse the v15 combined-row machinery.

## 1. Restricted ranges, open endpoints, and the noise gate

Fix an arbitrary upstream value xi, without choosing its true value. For a
selected sample/axis let F_xi(s) be the original scalar output as a function
of the last effective face sine. Its admitted domain may first need a finite
branch cover. On every retained branch require a nonempty interval of s,
and a bounded **closed working output interval W**, on whose preimage

    dF_xi/ds >= m > 0.                                      (1)

The slope bound must hold on the original function throughout that preimage.
It is not a derivative bound for a clipped function's flat pieces. The image
of the restricted branch must be an interval; if a source argument does not
prove this, retain separate intervals/branches rather than taking a spurious
inverse through a gap. For the connected terminal scalar branch, positive
derivatives at every crossing of W give uniqueness of each crossing and an
interval preimage. Multiple physical branches still require complete coverage.

For original N samples and per-axis RMS error eta_a, a compatible candidate
has every coordinate residual at most sqrt(N)*eta_a. Thus W must contain

    [y_ka - sqrt(N)*eta_a, y_ka + sqrt(N)*eta_a].             (2)

This is checked exactly by squaring its nonnegative left/right distances in
`rms_working_band_guard`; N is never replaced by the number of selected rows.
The working interval must in addition lie strictly inside a proved original
monotonicity region. In v16, the native terminal band is |F|/d < 3/2 and the
terminal-15-degree band is |F|/d < 1019/597. For a whole cell, use its distance
lower bound and the working-output absolute upper bound when obtaining m.
This note does not improve those scalar constants or the upstream priors.

Let I_xi be the actual attainable restricted output interval. If it is empty,
that branch contains no compatible candidate. Otherwise project y onto its
compact closure:

    r_xi = projection_closure(I_xi)(y),
    delta_xi = |y-r_xi|.

If r_xi is attained, define c_xi=F_xi^{-1}(r_xi). If it is an open endpoint,
use the unique limiting inverse. This limit exists because (1) makes the
inverse 1/m-Lipschitz on I_xi; a sequence approaching its finite endpoint is
Cauchy. The last sine is bounded, and the limit belongs to its closed prior
enclosure. No physical root is asserted at that endpoint. An observation
center outside I_xi is therefore entirely valid. When an open image and W
only touch at an excluded endpoint, their intersection is empty, not a
singleton inverse fiber. `restricted_projection` explicitly preserves these
endpoint distinctions. Its caller must supply an actual interval image, not
an outer endpoint enclosure presented as the image.

For every candidate s in the restricted branch, monotonicity and the
one-dimensional projection signs give

    |F_xi(s)-y| = |F_xi(s)-r_xi| + delta_xi
                 >= m |s-c_xi| + delta_xi,

and hence

    |F_xi(s)-y|^2 >= delta_xi^2 + m^2 |s-c_xi|^2.          (3)

The omitted cross term is nonnegative. Limits prove the same formula for
unattained projection endpoints. This is a **threshold-compatibility**
reduction under (2). Candidates outside W have already violated the noise
budget; (3) is not asserted for them. A global unconditional residual lower
bound would have to include that outside-W branch separately.

At a terminal critical exit, the original limiting output obeys
|F|/d >= 1/M, where M is the exit-face slope cap. This exceeds the v16
monotonicity bands. Thus a bounded working interval strictly inside those
bands avoids that particular critical endpoint; it does not by itself prove
all branch/range or upstream enclosure obligations.

## 2. One whole-cell dual, with the terminal rotor still unknown

Select distinct original row keys (k,a), with k in {0,...,N-1} and a in {x,y}.
Choose fixed nonnegative axis multipliers gamma_a, not both zero. Set
w_ka=gamma_a*m_ka^2. Choose fixed rational dual components v_ka. Whenever
gamma_a=0 require v_ka=0 and omit its conjugate term. Missing selected axes
at a time have zero dual component. A valid terminal rotor satisfies

    s_k = R(k*omega) z,   ||z||^2 <= radius2,
    h = tan(omega/2) in [hlo,hhi].

The full disk relaxes the native phase sector and signed-amplitude prior,
therefore includes zero wedge without dividing by amplitude. The physical
prism order is unchanged. A source application must bind the exact original
sample clock to k and h; this generic module does not make that association.

For w>0, the elementary square completion

    w(t-c)^2 >= 2v(t-c) - v^2/w

and minimization of a linear functional over the disk give

    sum_selected gamma_a |F_ka-y_ka|^2
      >= H(xi) - 2 sqrt(radius2) ||sum_k R(-k*omega) v_k||,

    H(xi) = sum_selected [gamma_a delta_ka(xi)^2
                  - 2v_ka c_ka(xi) - v_ka^2/w_ka].        (4)

Thus any certified whole-shared-cell lower L_H for H and whole-speed norm
upper U yield the necessary bound L_H-2 sqrt(radius2)*U. Strictly exceeding

    N*(gamma_x*eta_x^2 + gamma_y*eta_y^2)                  (5)

excludes the entire covered cell. The strict boundary is retained. Arbitrary
nonnegative axis weights are legitimate because the original two budgets are
both required. They do not replace those budgets by two independent rowwise
error allocations. Unselected row squares are nonnegative and may be dropped.

`rotor_bernstein.supported_rhs_cut` provides the entire closed-speed bound,
with exact rational Bernstein quotients and its proved fallback. The same
normal recurrence and radius are reconstructed on replay. All speed values,
all disk phases, and the zero-radius/zero-wedge branch are retained. Nothing
requires a chosen speed, a separated speed, a recovered phase, or positive
wedge amplitude. The support relaxation may be loose.

## 3. Correlated inverse graphs without finding a root at a center

The generic immutable DAG names each c_ka and delta_ka. It may use the shared
upstream inputs directly, or make inverse centers additional variables in a
joint graph with declared exact equations e_j=0. For fixed rational alpha_j,

    H = H + sum_j alpha_j e_j       on that graph.         (6)

The compiler encloses the right side on the whole supplied box, thereby
bounding H on **every** graph point. It preserves all original DAG nodes and
operation domains, keeps the original grouped expression, and also collects
the full polynomial over exact nonpolynomial atoms before interval arithmetic.
It takes the larger of the two valid lower bounds. A canceled reciprocal or
root never removes its original domain restriction. No x*reciprocal(x) or
unjustified radical cancellation is introduced. Resource caps either preserve
the complete grouped alternative or return unresolved; no partial sum proves
anything. The exact source input box, actual output names, equality zeros,
fixed multipliers, original row keys and budgets are part of replay.

Distance nonnegativity is checked on the whole generic box. Positive slope
constants are checked as constants; their association with the original
derivatives remains a separate hypothesis. Generic exclusion is of the
explicit constrained tube problem, not proof that the supplied graph covers
all physical inverse/projection branches. A graph that discards a possible
endpoint branch cannot support an original-source exclusion.

This provides an implementable center-free alternative to solving all
implicit inverses first. For a non-polynomial implicit graph, a useful next
proposal mechanism is a whole-box affine graph enclosure. If f(x)=0 and
J([x]) encloses its Jacobian, then for any fixed matrix A and any x0 in [x],

    A*x in A*x0 - f(x0) + (A-J([x]))*([x]-x0).           (7)

No zero of f at x0, square Jacobian, or inverse block is needed for this
outer relation. Shared linear coordinates in (7) can choose multipliers
for (6); any final proposal must still pass the actual graph-expression
certificate. Unlike an independent box for each inverse normal, (6) can
cancel shared nuisance terms exactly.

Primary-source credit: Araya, Trombettoni and Neveu, *A Contractor Based on
Convex Interval Taylor* (CPAIOR 2012), describes corner/Hansen interval
linearizations, opposite corners and LP contraction for general equation and
inequality systems. The full text also requires rigorous LP postprocessing;
its method does not guarantee a useful relaxation of this broad optical cell.
Primary URL: https://www.lirmm.fr/~trombetton/publis/xnewton_cpaior_2012.pdf .
Jaulin's author preprint *A new wrapper for a reliable resolution of
underdetermined nonlinear equations* (July 24, 2026), Proposition 1, supplies
the centered affine graph relation with A=Df(x0). Its later gutter projection
requires an invertible selected block. We use only the elementary enclosing
identity above, not a claim that such an optical block has been proved.
Primary URL: https://webperso.ensta.fr/Jaulin/paper_gutter_ijar.pdf .
The retained author full texts and source metadata were read; these sources
were already catalogued in `GLOBAL_INVERSION_RESEARCH_2026_09_27`, not newly
discovered here. Equation (7) is a future proposal route, not an implemented
new optical contractor in this module.

## 4. A strict whole-cell improvement, with no optical example

Use an abstract scalar family F_k(s,q)=2(s-c_k(q)), q in [0,1],

    (c_0,c_1,c_2)=(q,q-1,q),  s in [-1,1],  y_k=0.

These are **generic functions**, not instantiated optical observations or
states. The projected centers are attained, delta=0, m=2. A common nuisance
q may instead be the average of squares of fifteen independently varying
inputs in [0,1], so all those coordinates remain in the whole cell.

The three independent center intervals are [0,1],[-1,0],[0,1]. They all
contain zero, so independent inverse rectangles and their homogeneous rotor
recurrence defects retain the zero rotor. More strongly, each of the three
two-row subproblems admits a single constant rotor with h=0 and radius<=1:
for unequal rows take s=q-1/2, which gives squared residual sum 2; for the
equal pair take s=q, giving zero. These witnesses exist for every q.

Take original N=200, one axis multiplier 1 and the other 0, eta=11/100,
radius2=1 and h in [-1/1000,1/1000]. The selected-subproblem budget is
200*(11/100)^2=121/50, exceeding each pair's cost 2. The other unselected
rows impose no conditions in this abstract counterexample. Yet the fixed
dual (-1,2,-1) gives H=5/2 for **every q**. The exact normal has norm

    |-1 + 2 exp(-i*omega) - exp(-2i*omega)|
       = 4 h^2/(1+h^2) <= 4/1000001.

Consequently the full selected cost is at least
5/2-8/1000001 > 121/50. The implemented dyadic support bound also proves
the strict gap. The original grouped interval gives only -3/2 before the
rotor penalty; exact collection gives 5/2. This is a whole-nuisance-cell
exclusion that every pair and every independent rectangle misses.

Making c_0,c_1,c_2 separate interval inputs loses that cancellation. Add
the actual equations e_i=c_i-(q-offset_i)=0 and alpha_i=2v_i. Formula (6)
then recovers H=5/2 over the complete graph box, without solving a root at
any chosen q. This is also tested with a shared nonpolynomial nuisance atom.

## 5. What is and is not closed

The certificate closes the generic proposal-to-whole-cell algebraic gate.
It has an exact replay checker and no feasible/existence verdict. Empty/open
endpoints, zero axis weights, zero amplitude, strict equality, source-domain
failures, caps and altered equality/data-row associations are controlled.
The result is conditional on the supplied tube graph; every optical source,
projection and full-candidate-coverage flag stays false.

An actual application still needs a complete branch cover and rigorous
whole-upstream enclosures or graph constraints for the projected inverse
centers and range distances. The v16 per-fixed-upstream inverse diameter
does not bound their union over an upstream box. Affine source/geometry
structure need not survive implicit inversion, as T5 already warned.
No useful optical exclusion, practical full15 search cost, full18 recovery,
or broader angular inverse theorem has been demonstrated. No optical data,
state, rotor value, DAG, derivative or contractor was evaluated.
