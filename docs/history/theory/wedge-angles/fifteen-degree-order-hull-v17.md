> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md)

# Data-qualified order hulls and shared distance-wedge constraints

September 27, 2026. New v17 files only. The v16 absolute-output theorem
can certify fifteen-degree half-margins at selected samples. This note
propagates those margins to their order hull, constructs necessary directed
row costs, and preserves shared products `d*|sin(ax_j)|` in row-contrast
constraints. A separate limitation shows why magnitude bounds alone cannot
confine eleven outer coordinates, even when all three wedges are nonzero.

All statements concern the original output frame, physical prism order,
and native prior, with wedges at most15degrees. Glass, geometry, beams,
sources and rotors remain unknown. Numerical controls use only unrelated
rational problems and free scalar identities; no optical or actual rotor
point, expression, derivative, record or observation is evaluated.

## 1. Proven premises and scope

At a fixed axis/time row put `s_kj=A_j*u_kj`, where `A_j=sin(ax_j)` and u
is the corresponding exact sine or cosine rotor factor. The same A, source,
glass, beam, gap and distance occur at every row of the same axis. The
fifteen-degree response result of v15 proves, on `R_ij^2>=1/2`,

    G=F_p>1/5,  F_sj/(d*G)>1/625,
    hence F_sj/d>m:=1/3125, for j=1,2,3.                 (1)

The output-forced-margin theorem of v16 proves, independently of known
hardware, that a strictly transmitted row satisfying

    |F_k|<=B(d),  B(d)=d/14-17501/25984,                  (2)

has all three half-margins. If a candidate cell has `d>=d_min`, an
error-adjusted model interval `F_k in[L_k,H_k]` qualifies as an anchor when
`max(|L_k|,|H_k|)<=B(d_min)`. Such bounds may follow only conditionally on
compatibility with data; that is enough for necessary exclusion tests.
They do not prove physical existence. All measurement, model and evaluation
error must be included. A shared RMS budget can imply coordinate allowances
for this gate; its later flow test still charges the shared noise once.

These antecedents retain native beams, sources, glass endpoints and both
geometry variables. This note adds no calibration. A rational face bound
`|s|<=13/50` merely contains the native fifteen-degree face cap; by itself
it is not proof of exact native angular membership. Strict transmission,
native angles, same-axis/source correspondence and original frame remain
obligations of any optical source adapter.

Prior credits: the September18 T5 ordering verdict established the rotor
ordering route; v11 finite-lag cones retained shared response factors; v15
proved the actual ordered fifteen-degree endpoint argument; v16 supplied
the data-to-margin gate and finite directed-cost/flow calculus. The new
steps here are order-hull inheritance from qualified anchors and the exact
product-contrast interface. Arbitrary mixed seven-degree pair costs are not
extended to fifteen degrees.

## 2. The full order rectangle is admissible

Let a and b now denote two effective-sine triples, with `a<=b`
componentwise, both having the half-margin at the same fixed native
hardware, initial beam and source. Every s in the full rectangle `[a,b]`
has that margin, and its outgoing air direction at every stage lies between
the two endpoint directions.

The proof is an induction, not an assumption of global convexity. For a
single prism, write x for incoming unit sine, w for face sine,
`B=sqrt(n^2-x^2)`, `c=sqrt(1-w^2)`, `q=x*c+B*w`, `T=B*c-x*w`.
Throughout the enclosing native face rectangle, before transmission is
assumed, `T>127/250`, so `q_x=T/B>0` and `q_w=T/c>0`. Thus ordered
endpoint pairs bound q everywhere on their rectangle. Its q remains in
the half-margin band. Forward vertical positivity is also proved there:
if q*w>=0 it is immediate; otherwise q lies strictly between x*c and zero,
so |q|<c and `R*c>|q*w|`. Only then apply the positive derivatives of the
outgoing sine with respect to x and w. Its ordered bounds feed the next
prism. Source position does not enter these direction guards.

Let S be the set of actual data-qualified anchor vectors. Its order hull is

    H(S)={s: there exist actual a,b in S with a<=s<=b}.     (3)

All of H(S) inherits the half-margin. Incomparable anchors contribute no
rectangle between them; arbitrary convex hulls and coordinate extrema
assembled from different incomparable anchors are not justified.

The set H(S) is itself order-convex. If x,y belong to it and x<=z<=y,
take an original lower anchor a<=x and an original upper anchor b>=y.
Then a<=z<=b, so z belongs to the rectangle from those actual anchors.
No physical realizability of arbitrary effective-sine vectors is required:
the independent-face scalar extension is an analytic comparison domain,
and the sampled endpoints are the original physical rows.

## 3. Necessary row costs and inherited exclusions

For any ordered x<=y in H(S), integrate (1) on their rectangle segment:

    F(y)-F(x)>=m*d*sum_j(y_j-x_j).                       (4)

The nonstrict form includes equality and identical points. It uses the
same source at both rows. If a whole candidate subset proves coordinate
gap lower bounds `y_j-x_j>=delta_j>=0` and `d>=d_min`, then

    F(x)-F(y)<=-m*d_min*sum_j delta_j.                    (5)

This is the convention C_xy for the directed-cost machinery of v16.
No upper derivative bound is supplied. An unordered pair is unresolved,
not an invitation to apply the arbitrary mixed seven-degree support cone.

In particular an inherited row bracketed by anchors also obeys
`F(a)<=F(s)<=F(b)`, strengthened by (4). A measured row whose error-adjusted
interval contradicts these bounds excludes that candidate subset even if
the row did not itself pass (2). If the anchor outputs are inside the same
small absolute band, an accepted row in their order interval cannot have
a model output beyond that band. This is a conditional exclusion, not a
way to relabel a conflicting large output as safely admissible.

Data-dependent costs are valid on the common compatible subset. This is
sufficient for a contradiction with the full record. They must not be
advertised as unconditional bounds over the original unfiltered parameter
cell. Source rows, frame, noise contract, bounds and candidate scope must
all refer to the same subset before costs can be combined in a flow test.

## 4. Keep shared d times wedge amplitudes

On a closed wedge-sign branch write `a_j=|A_j|>=0` and
`v_kj=sign(A_j)*u_kj`, with either sign allowed at zero, so `s_kj=a_j*v_kj`.
If an ordered edge e=(l,h) has whole-cell factor gaps

    v_hj-v_lj>=rho_ej>=0,

then (4) and model intervals imply the necessary linear product constraint

    sum_j m*rho_ej*q_j <= U_e:=H_h-L_l,
    q_j=d*a_j>=0.                                       (6)

The same unknown distance appears in all three q_j and every edge. This
does not replace native `(d,a)` by independently chosen products in an
exact inverse: (6) is a necessary relaxation, and the original relations
remain. Fixed zero amplitudes contribute zero even if a factor bound is
missing; merely crossing or approaching zero is not a fixed zero.

For nonnegative rational multipliers lambda_e and target weights w_j>=0,
verify the three coefficient inequalities

    sum_e lambda_e*m*rho_ej >= w_j.                       (7)

Then, without trusting a numerical LP proposal,

    sum_j w_j*d*a_j <= C:=sum_e lambda_e*U_e.             (8)

This retains a joint weighted product bound that coordinate upper intervals
can lose. If proved amplitude floors give `a_*:=sum_j w_j*a_j_lower>0`,
then `d<=C/a_*`. If `C<d_min*a_*`, the necessary relaxation is infeasible.
Equality remains admitted. If a_*=0, no distance bound is inferred by
division; the product inequality is still valid. Nonzero-but-arbitrarily-
weak wedges supply no positive lower floor.

A generic example in the controls has three constraints
`q1+q2<=1`, `q2+q3<=1`, `q1+q3<=1`. Half their sum proves
`q1+q2+q3<=3/2`, while the separate coordinate upper box permits `(1,1,1)`.
With external amplitude floors1/100 this forces d<=50; a tested lower
distance51 makes the necessary system infeasible. Without those floors,
distance is unresolved. This is exact generic algebra, not an optical
record, actual parameter case or claimed observed geometry recovery.

## 5. What many small magnitudes cannot constrain

The weak-wedge limitation is credited to
`OUTSIDE_PHASE_ENVELOPES_2026_09_17.md` and earlier outside-observability
work. The following consequence is about magnitude-only constraints, not
compatibility with an arbitrary supplied sequence of values.

Fix any r>0. Retain arbitrarily and independently every native rotor speed
and phase, every glass index, d and gap: eleven outer coordinates in total.
Choose normal beams, source coordinates with `|p_axis|<=min(5,r/2)`, and
three signed nonzero sine amplitudes satisfying

    0<|A_j|<=min(1/16,r/60000).                            (9)

These amplitudes are inside the proven seven-degree cube, since
`1/16<1/9<sin(7 degrees)`. The flat-wedge, normal-beam identity is F=p.
Integrate the frozen uniform seven-degree caps
`|F_sj|<=d*(49,44,56)_j` from that reference at each arbitrary rotor state.
It follows, simultaneously for every real time and both axes, that

    |F(t)-p| <= d*149*max_j|A_j|
              <= (149/300)*r <r/2,
    hence |F(t)|<r.                                     (10)

No optical record, including a zero record, is generated or evaluated by
this argument. It is a uniform symbolic family proof. All three wedges
are nonzero, and the eleven coordinates named above retain their entire
native projection. The two beams are selected within their native range
for this obstruction; the result does not say magnitude information can
never constrain beams or sources. It does show that arbitrarily many
small-magnitude observations alone cannot confine any of those eleven
coordinates while arbitrarily weak wedges remain allowed. Sign coverage,
actual value contrasts, separately certified amplitude floors and further
source constraints can provide additional information.

## 6. Exact generic kernel and proof boundary

`risley_lattice/fifteen_degree_order_hull_v17_2026_09_27.py` provides:

- `interval_order_hull`: complete three-coordinate order proofs from
  caller-owned feature rectangles and actual anchor pairs;
- `factored_order_hull`: shared nonnegative amplitudes and oriented factor
  rectangles, retaining their products before interval bounds;
- `contrast_product_certificate`: exact verification of (7)-(8), with
  safe zero-floor handling and a strict necessary-system exclusion gate.

Rows have distinct generic names. All bounds concern one scalar response
axis and the same candidate system. Missing features, missing anchor output
bounds, negative order gaps, incomplete witnesses or resource exhaustion
return unresolved. Proven partial costs may survive unrelated missing
witnesses. Every positively used contrast multiplier requires its complete
edge and output witnesses. A zero multiplier does not require an unused
contrast. Replay reconstructs all values from caller-owned inputs and uses
typed canonical hashes, rejecting changed scope, bounds and boolean aliases.

There is no optical source adapter in this module. Its input bound
provenance, native membership, exact rotor/source association and physical
realizability flags remain false. An external full-prior application must
retain every needed closed sign branch and the original constraints, not
silently select a favorable orthant. The generic kernels certify rational
consequences of their complete premises; they do not authenticate those
premises for an optical source or produce an actual optical exclusion.

The author control and report use the matching
`fifteen_degree_order_hull_v17_2026_09_27` / `fifteen_degree_order_hull_v17.json`
namespace. No frozen module, proof, report, living log or paper main source
is changed.
