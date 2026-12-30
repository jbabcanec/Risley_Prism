> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GEOMETRY_MINOR_SUM_V26_2026_09_27.md)

# A source-bound finite sum of squared geometry minors

New v26 work, September 27, 2026. Frozen v1-v25 are unchanged. This fills
the v25 carrier's fixed-orientation gap: one finite sum can retain all four
axis choices of the controlled terminal/middle row pairs. It does not
select a favorable axis or minor orientation at a numerical center.
No optical state, rotor, observation or expression is numerically evaluated.

## 1. Exact weighted determinant lower bound

Keep the v24/v25 original affine rows, their original row keys and order,
and their common fourteen unknown nonlinear coordinates. A positively
scaled row is `(D,J,Kx,0)` or `(D,J,0,Ky)`. Fixed positive column scales
are explicit; the resulting floor belongs to those scaled coordinates.
Both fixed axis weights lambda_x,lambda_y are positive and sum to one.
Set G=A^T W A and S_a=sum_(i in axis a) lambda_a K_i^2.

For a same-axis edge e=(i,j), let

    v_e=K_i(D_j,J_j)-K_j(D_i,J_i),
    Omega_(e,f)=det(v_e,v_f).

The previously proved moving-source Schur identity gives, when both masses
are positive,

    det G=sum_(unordered distinct edges e,f)
           [S_x S_y lambda_a^2 lambda_b^2/(S_a S_b)] Omega_(e,f)^2. (1)

Every term is nonnegative. Edges may share an endpoint and may belong to
the same or different axes. Each edge itself must stay within one axis.
No division by an individual source coefficient is needed.

For proposed positive bounds s_a<=S_a<=u_a, retain any finite selection P
of DISTINCT unordered pairs of undirected edges and use constants

    c_(e,f)=lambda_x^2 lambda_y^2                 if a!=b,
    c_(e,f)=(s_(1-a)/u_a) lambda_a^4              if a=b. (2)

The cross-axis masses cancel exactly. The same-axis term retains the
opposite source mass; replacing it by an unconditional constant would be
invalid. Thus

    det G >= L=sum_((e,f) in P) c_(e,f) Omega_(e,f)^2.            (3)

The compiler canonicalizes both edge orientations and the order of the
two edges. It rejects repeated canonical pairs rather than adding the
same Cauchy-Binet term twice. Repeated use of one edge in different pairs
is allowed. The four axis choices for distinct fixed time pairs give
four distinct terms, including two same-axis terms.

The six whole-domain guards are the two lower and two upper mass bounds,
`L-delta>=0` for a positive rational delta, and `T-tr(G)>=0` for positive
T. They are checked together over the complete coefficient domain.
Positive determinant and Gram semidefiniteness imply four positive
eigenvalues. The product of the three eigenvalues other than the smallest
is at most `(T/3)^3`. Consequently

    G >= gamma I,             gamma=27*delta/T^3.                (4)

The weighted sum is degree eight in the coefficient outputs; each minor
is degree four. The new appended DAG uses no reciprocal operation. The
ratios in (2) are exact rational proposal constants, never divisions by
unknown masses. Zero weights, zero column scales, missing axes and failed
positive-floor proposals cannot prove a full four-column floor; they are
returned unresolved, not excluded. This interface does not replace the
existing lower-dimensional/rank-deficient branches.

## 2. Orientation-free rank can succeed when every fixed minor fails

Consider this unrelated rational family, not an optical coefficient family:
for t in[-1,1], put x=(1-t^2)/(1+t^2), y=2t/(1+t^2), and use rows

    x axis: (0,0,1,0), (x,0,1,0), (0,1,1,0),
    y axis: (0,0,0,1), (y,0,0,1), (0,1,0,1).

With equal axis weights and the first row as each edge base, the four
terminal/middle minors are x,x,y,y up to signs. Every individual minor
vanishes somewhere in the interval, so neither an oriented nor an absolute
positive lower bound for any one of them holds on the whole interval.
Yet S_x=S_y=3/2 and (3) is exactly `(x^2+y^2)/8=1/8`.

Generic exact polynomial collection certifies a conservative positive
delta without simplifying a reciprocal across its original domain. The
reciprocal of 1+t^2 is an opaque source atom. Collecting the shared
numerator exposes `(1+2t^2+t^4)/(8*(1+t^2)^2)` and gives a positive
interval lower bound. In contrast, bounding four separate squares can
lose their common dependence. This is a concrete benefit of collecting
the complete weighted sum before enclosure.

Multiplying both terminal vectors by t creates a second unrelated family
with an interior all-minor rank loss at t=0 although both endpoints have
full rank. The whole-region gate retains that family. These examples
establish neither optical rank nor an optical ambiguity.

## 3. API, source agreement and domain retention

`compile_minor_sum_program` builds the generic shared program from named
coefficient outputs. `four_axis_pairs` supplies the four choices for two
distinct fixed sample pairs. `enclose_generic_minor_sum` and its fresh
replay function are used only on unrelated generic families in this work.
`compile_optical_minor_sum` and `verify_optical_minor_sum` reconstruct the
actual equation-source carrier symbolically. There is no numerical
optical wrapper.

The actual-source compiler uses the frozen center extension compiler and
retains its complete declaration: full native affine box, restricted source
bounds and extra constraints, exact source clock, original prism order,
row output indices and the fourteen nonlinear input bounds. Its original
source fingerprint is checked again after construction. All eighteen
parameters remain present; no hardware truth or observation is supplied.
Universal extension agreement with original transmitted physics remains
its original conditional statement. A data-conditioned extension additionally
retains its data/root-margin obligations. `data_cap_verified` remains false.
Source authentication does not prove those premises, an optical guard or
the existence of compatible physical parameters.

Every original DAG operation stays as an exact prefix, including unused
roots and reciprocals. Generic evaluation verifies the original domains
before relying on the appended guards. Exact bounded collection treats
nonpolynomial operations as atoms, does not cancel unsupported quotients,
and falls back transactionally to the complete grouped program when its
budget is exhausted. Original and collected enclosures of the same guard
are intersected. Fresh reconstruction binds the source, original sample
count, ordered rows, canonical pair set, all weights/scales/mass proposals,
delta, trace and resource settings. Typed comparison rejects Boolean/integer
proof aliases and self-rehashed metadata changes.

Rank alone uses no data. Any subsequent residual argument must preserve
the original separate-axis RMS budget and original N even when only six
coefficient rows are selected. This carrier creates no extra edge noise
balls, profiles no record and proves no observed-data exclusion.

The v25 analytic clock theorem can motivate fixed pairs whose four-minor
sum has a whole-region floor. This carrier now represents that finite sum,
but it does not verify the theorem's return, amplitude, clock-error or
candidate-region premises automatically. Useful optical enclosure and
integration into the original-data solver remain separate obligations.

## 4. Controls and limitations

The companion experiment checks the shared rational family, exact dense
Gram floors, same-axis mass ratios, scaling, orientation invariance,
duplicate refusal, hidden interior loss, malformed/replayed contexts and
uncanceled original domains. Actual optical checks construct and replay
only symbolic sources, with numerical optical, polynomial, rotor/witness,
observation and coefficient-enclosure entrypoints blocked. Full200 source
compilation adds no observations or nonlinear inputs. Neither the v25
frozen carrier nor prior reports are edited. No actual optical rank floor,
physical existence, full18 recovery or blind initialization robustness is
claimed.
