> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_BASELINE_SUPPORT_V19_2026_09_27.md)

# Verified positive-distance support on all sixteen affine corners

September 27, 2026. New v19 implementation. Frozen v1-v18 files are unchanged.
This closes the source-specific compiler gap identified in
`COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md`; it does not claim a useful
optical enclosure, physical reconstruction or a completed full18 inverse.
Every numerical control is an unrelated generic expression. Original-source
tests compile symbols only and forbid all numerical optical entry points.

## 1. Reused theorem and exact compiler contract

For fixed rational row weights `lambda_ka`, each qualified row has

    F_ka = p_a+(6+2g+d)t_a+C_a(q)
              +d*sum_j gamma_ka,j*xi_ka,j(q),
    xi_ka,j = sin(ax_j)*u_ka,j,   m_ka,j <= gamma_ka,j <= U_ka,j.

The symbols gamma here are gains *per unit distance*. All four affine
coordinates `Z=(d,g,p_x,p_y)` and the same fourteen nonlinear coordinates
remain unknown. All rows share Z. The actual physical identity follows from
the safe reverse-flattening staircase, not an arbitrary mixed-sign path
between candidate rows. Its fixed native upper gains are `(11/2,11/2,6)`.
The new v19 physical lower bounds are `(59/200,6/25,21/1000)` on half-margin
rows. The implemented direct-output source wrapper uses the stronger third
bound from v18, hence `(59/200,6/25,8337/88000)`.

Let `w_a=sum_k lambda_ka`. The row-cone support is

    H = sum_a w_a*[p_a+(6+2g+d)t_a+C_a]
          +d*sum_(k,a,j) max(m_ka,j*lambda_ka*xi_ka,j,
                             U_ka,j*lambda_ka*xi_ka,j).             (1)

Because the same `d>0` multiplies each feature, this is exactly the support
of the independent gain-box relaxation. The max terms depend only on q.
For each q, H is affine in all four Z; no sign of its distance coefficient
is assumed. It follows that

    sup_(q in Q,Z in Zbox) H(q,Z)
       = max_(v in all16 corners of Zbox) sup_(q in Q) H(q,v).       (2)

Singleton coordinates keep duplicate corners. Coupled physical restrictions
only reduce the admissible product set, so (2) supplies an outer upper bound
when those restrictions are retained. The same q occurs throughout each
whole corner expression. Independently maximizing coefficient intervals is
valid but may lose correlation. Choosing only d_max is unsafe when its
coefficient is negative.

The generic compiler accepts arbitrary named q-only beam, plate and xi
outputs, and exactly four ordered affine input names. A complete structural
dependency pass refuses any affine input ancestor in those outputs. The
fixed baseline form is `p+(6+2g+d)t+C`; this is not a declaration that
arbitrary caller features are affine. Dual and gain arrays are fixed across
every corner. This reuses the frozen v14 affine extraction/substitution and
v15 grouped/polynomial collection engines, rather than creating a second
unverified corner algorithm.

## 2. Fresh branch selection and complete enclosures

The certifier first evaluates **every node of the actual supplied DAG** over
the full input box using exact outward dyadic arithmetic. A zero multiplied
reciprocal or canceled radical keeps its original domain obligation. If any
domain or resource check fails, the cell is unresolved.

For each product `lambda*xi`, this fresh enclosure may prove it nonnegative
or nonpositive. The max in (1) then equals its upper- or lower-gain branch,
respectively. Otherwise the max remains. Equality at zero is harmless; no
division by wedge amplitude, rotor component or dual weight occurs. The
symbolic compiler alone labels nonzero branch choices unverified. Only the
certifier's fresh full-cell evaluation authorizes them; replay reconstructs
the choices from the same DAG and box.

The compiler retains both grouped and exactly collected support forms. It
then uses structural affine extraction to append **all sixteen raw corner
expressions** for each available form, preserving every original operation
as a prefix. Each completed form is evaluated over the entire nonlinear box.
Its upper bound is the maximum of its sixteen corner upper endpoints. The
minimum among completed forms is still a valid upper bound U_H.

Collection is transactional. A collection cap can leave the complete
grouped form available, but never a partial polynomial sum. Fewer than
sixteen authorized corner outputs cannot produce a bound for that form.
An unresolved form does not invalidate another fully completed form.
No midpoint, finite scenario or proposed optimizer objective is used as a
whole-cell bound. `max_corner_calls` counts sixteen enclosed corner outputs
per accepted evaluation attempt; they are enclosed in one shared DAG pass.
The node/operation/bit caps apply separately to each arithmetic pass, not
to a claimed total wall-clock budget.

## 3. Shared deterministic noise and proposal replay

For selected original row indices with separate full-record RMS allowances
eta_x, eta_y and original sample count N, compatibility implies

    lambda*y - H <= sqrt(N)*eta_x*||lambda_x||_2
                           +sqrt(N)*eta_y*||lambda_y||_2.          (3)

The gate excludes only when `lambda*y-U_H` is strictly larger than this
sum. It tests the two-radical inequality by exact rational sign and squared
comparisons, reusing the frozen v17 kernel. Equality survives. Neither
subsampling nor using only one axis changes N. The two independent axis
error balls are not replaced by one smaller pooled ball.

An untrusted selector may supply

    {'row_ids': ordered distinct strings, 'row_weights': exact rationals}.

The proposal adapter binds these IDs to the caller's actual ordered rows and
uses only the weights. Its scenario scores, objectives and status fields
cannot authorize exclusion. One lambda is used for the whole cell and every
corner. Fresh replay binds source DAG, full input box, row outputs/IDs,
gains, weights, observations, noise, original N, settings, branch choices
and all corner certificates. Typed digests reject Boolean/integer aliases.

## 4. Original-source binding and remaining physical obligations

`compile_affine_baseline_source` freshly authenticates the v18
flat-terminal source/carrier against the actual reduced graph. It retains
the full carrier DAG prefix, including original and substituted expression
domains, and appends direct analytic xi, beam and plate outputs. The exact
unit-rotor recurrence uses the original sample clock and physical prism
order. Its interval component clamps agree with unit-circle identities for
all real rotor inputs. No original source coordinate or candidate bound is
replaced by a recovered or supplied value.

The compiler retains all eighteen input names, source fingerprint, narrowed
and native bounds, ordered sample/axis mapping, actual row indices and
clock. The analytic xi outputs exclude the four affine input ancestors.
Original coupled constraints remain candidate obligations; the authenticated
universal carrier is an extension and is not a physical-existence proof.

The separate future numerical source wrapper requires fresh source replay,
the full eighteen-coordinate contained candidate box, exactly the selected
row target map and the same ordered proposal IDs. It checks all wedge
tangent intervals against `tan(15 degrees)=2-sqrt(3)` using rational squared
comparisons. For each used row its direct output qualification uses

    B(d_min)=d_min/14-17501/25984,
    slack=B(d_min)-abs(y_ka)>=0,
    slack^2 >= N*eta_a^2.                                         (4)

This supplies half-margins for every compatible point, using the actual
uncentered model coordinate and the same noise budget as (3). It permits
the stronger direct-output gain triple above. Inherited order-hull
qualification is not integrated. Failed membership, data qualification,
resource or enclosure checks remain unresolved. Collisions, signed/zero
wedges and narrowed cells excluding the external flat reference survive.

The source wrapper and its numerical replay function are implemented but
**never executed** in this work. Full200 tests are symbolic compilation only.
The generic enclosure theorem cannot by itself establish the practical
sharpness, existence or termination of an optical inverse search. No new
gate is integrated into the frozen v7 cover driver.

## 5. Generic evidence and API

For the unrelated scalar family `q in[1,2]`, `d in[2,3]`, `g in[0,1]`,
`p_x in[-1,1]`, take `t_x=-q`, `C_x=6q`, `xi=q`, gain interval `[1,2]`
and one unit dual. The response support is

    p_x-(d+2g)q+max(dq,2dq)=p_x+(d-2g)q.

Separate natural evaluation gives upper11. The new gate proves the max
branch from the full q interval, collects the common q expression and
certifies all sixteen corners with upper7. Thus a generic observed value9
is excluded at zero noise, while the separate bound cannot exclude it.
This is evidence about an abstract expression family, not optical data.

The new module is `affine_baseline_support_v19_2026_09_27.py`. Main APIs:

* `compile_affine_baseline_support` builds both complete support forms.
* `certify_affine_baseline_support` and `verify_affine_baseline_support`
  check the whole-box generic exclusion with exact contextual replay.
* `certify_affine_baseline_proposal` and its verifier consume ordered IDs
  and one signed weight vector from an untrusted proposal.
* `compile_affine_baseline_source` and its verifier are symbolic.
* `certify_affine_baseline_source` and its verifier are future numerical
  optical entry points, statically reviewed and unexecuted.

This implementation credits the exact source-specific v18 support theorem,
the v18 common-baseline profile, the v18/v19 physical staircase gains and
the earlier shared-corner/collection machinery. Classical support-function
separation and the primary references are recorded in the v18 research note;
no new generic convex-duality theorem is claimed here.
