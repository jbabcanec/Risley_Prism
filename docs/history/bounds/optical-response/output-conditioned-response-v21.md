> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md)

# Output-conditioned unflattened responses on fifteen-degree local tubes

September 27, 2026. This v21 note keeps all eighteen native unknowns and
changes no frozen v1-v20 file. It concerns the original three-prism output
on a fifteen-degree quarter-margin region, R_i^2>=1/4 at all three exits.
The connecting path must be justified, for example by the v21 half-anchor
test (15/4,25/12,19/10) dot |Delta s|<=5/32 in
QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md. The older frozen v20
test (8,4,2) dot |Delta s|<=3/20 remains sufficient. Arbitrary half-margin endpoints are not
assumed to have an admissible segment. No optical or rotor value, observation,
expression, derivative box, forward call or numerical experiment is executed.

For each axis and every point of that region, the original unflattened
response has the exact representation

    F_sj = L_j*F + H_j,
    |L_j| < A_j=(16,21/2,13/2)_j,
    |H_j| < d*B_j, B=(70,75/2,13).                       (1)

The coefficients H_j contain no source-position contribution. Neither L_j
nor H_j is assigned a sign. Both may still depend on unknown directions,
glass, geometry and beam. This is an upper response theorem, not positivity
or a full inverse theorem. At a directly output-qualified row |F|/d<1/14,
it gives

    |F_sj|/d < (498/7,153/4,377/28)_j.                  (2)

These are approximately(71.14,38.25,13.46), versus the parallel v21
unconditional quarter-margin caps(93,50,24), and versus v20's much looser
(2011,890,196). The additional output conditioning improves the new
unconditional bounds by about24%,24%,44% in this band. Most of the large
improvement over v20 comes from the separately credited vertical-margin
correlation below. For larger outputs, the minimum of the independently
proved unconditional and output-affine upper bounds remains valid.

## 1. Prior identities and retained domains

Use the frozen scalar and position conventions

    B=sqrt(n^2-a^2), c=sqrt(1-s^2), q=a*c+B*s, T=B*c-a*s,
    R=sqrt(1-q^2), b=q*c-R*s, v=q*s+R*c, Delta=T-R,
    M=B*R/(v*T), f_a=1/M, f_s=v*Delta/(c*R),
    Q=P+3*a/B, Pnext=M*Q+ell*b/v, ell=(g,g,d).

Native signed faces satisfy |s|<=sin15<13/50, c>24/25. The actual binary64
glass interval is retained by 13/10<=n<29/16; d>=50, g<=15, source bounds
and both native beam angles remain. On the original forward branch B,T,R,v
are positive. Before transmission, T>127/250 as in v20; thus no sign of
a denominator is supplied by an unverified output claim.

The source/angular reciprocity, contact identities, adjoint recurrence and
global M<11/8 are prior results. In particular v15 already eliminates the
terminal contact, and OUTPUT_FORCED_FIFTEEN_MARGIN_V16 equations(16)-(18)
already give F/G source elimination and its incoming-direction counterpart.
We do not claim those identities as new. The new step is an explicit
backward output-affine recurrence, with quantitative all-three bounds after
the contact positions have been removed.

The v15 convex identity

    b=(w*a+Delta*q)/(w+Delta), w=(R+v)/(1+c)>0

propagates the native initial |a0|<7/16 and every |q_i|<=sqrt(3)/2 to
|a_i|,|b_i|<sqrt(3)/2. This is the key strengthening independently derived
in the parallel v21 quarter-margin work: v_i>1/2 and B_i,T_i>24/25,
instead of using only the v20 vertical bound1/4. It follows that

    1/M=(c-a*s/B)*(c+q*s/R)
        <(475/384)*(291/200)=1843/1024<9/5,
    Jglass=3*n^2/B^3=(3/B)*(1+a^2/B^2)<6.              (3)

Both factors in (3) are positive. We use U=11/8 and u=9/5 below.

## 2. Local output coefficients with the contact already eliminated

Write the frozen contacts as C=-M_s*v^3/f_s and D=-M*M_a*v^3, and define

    K=s+q*R*v/T,  Jc=c+q*R*b/T,
    Jd=c-b*s*n^2*R^2/(B*T^2).

The old terminal and incoming identities give

    Ls := M_s/M = -Delta*K/(c*R^2*v),
    La := M_a/M = s*[n^2/(B^2*T)-T/(B*R^2*v)],
    gamma_s := Delta*Jc/(c*R^2*v),
    gamma_a := (T/B)*Jd/(v*R^2),
    1+(b/v)*C/M = v*Jc/R,
    1+(b/v)*D/M = v*Jd/R.                             (4)

These remove one forward-vertical denominator before any absolute values.
The sign of La is opposite to s: D=s*Delta*[c/T+q^2*v*(T+R)/T^3], whose
bracket is positive. Therefore

    |La| <= |s|*[T/(B*R^2*v)-n^2/(B^2*T)]
         < (13/50)*(475/48-16/29) <49/20=:l.           (5)

The zero-s case is included without division by s. We used n^2/B^2>=1,
T<29/16, R^2>=1/4 and v>1/2; dropping the subtractive term prematurely
would weaken this bound.

For a slightly sharper Delta bound, let delta=11/10. Since
delta^2+2*(1/2)*delta=231/100>585/256>n^2-1,
the identity (R+Delta)^2-R^2=n^2-1 proves Delta<11/10. Consequently

    f_s < (11/10)*(1+91/192)=3113/1920=:f,
    Delta/(c*R^2*v)<55/6.                              (6)

V15's global scalar Bernstein inequalities give |K|<2831/4000=:k.
For Jc, an additional elementary bound is |q|*R/T<47/100. Put x=R^2.
The polynomial

    (2209/10000)*(69/100+x)-x*(1-x)
      =(x-7791/20000)^2+268719/400000000

is positive, proving the ratio bound with its positive denominator. Hence
|Jc|<1+(47/100)*(7/8)=1129/800=:j. Also
0<Jd<=1+|b*s|/B<475/384, where its positive floor is the old v16 result.
Thus

    |Ls|<a=(55/6)*k=31141/4800,
    |gamma_s|<h=(55/6)*j=12419/960,
    |gamma_a|<h_a=8*(475/384)^2=225625/18432.           (7)

The first prism admits a further source-uniform improvement: its native
incoming |a0|<7/16 and b1=a0+s1*Delta1 give |b1|<1447/2000 and v1>69/100.
No source position has been fixed. Therefore

    a1=(1375/207)*k=31141/6624,
    h1=(1375/207)*(268009/200000),                       (8)

bound |Ls1| and |gamma_s1| respectively; 268009/200000 equals
1+(47/100)*(1447/2000). Other stages use (7).

## 3. Backward output-affine recurrence

Let Z_i=product_(r>i)M_r and write the final output at the state after prism i
as

    F=Z_i*P_i+W_i,   W_3=0,
    W_(i-1)=Z_i*[3*M_i*a_(i-1)/B_i+ell_i*b_i/v_i]+W_i.

Thus W_i is a downstream offset with no source-position term. Let the angular
adjoint at fixed P_i be E_i=partial F/partial a_i. Define exact coefficients
by E_i=l_i*F+w_i, starting l_3=w_3=0. Substitute

    Q_i=[F-Z_i*ell_i*b_i/v_i-W_i]/(Z_i*M_i)

in the frozen contact recurrence **before bounding Q_i**. Equations(4) give

    l_(i-1)=La_i+l_i/M_i,
    w_(i-1)=Z_i*M_i*Jglass_i
              +Z_i*ell_i*gamma_a_i-La_i*W_i+w_i/M_i,
    L_j=Ls_j+f_sj*l_j,
    H_j=Z_j*ell_j*gamma_s_j-Ls_j*W_j+f_sj*w_j.          (9)

Every division above has a proved positive denominator. These identities
retain the geometry and source cancellation exactly. No sign is assigned
to W_i,w_i or Ls_i, and no independent source-position bound enters (9).

For explicit uniform bounds, |b/v|<sqrt3<7/4 and
3|a|/(B*d)<7/128. The shared geometry gives g/d<=3/10. Therefore

    |W2|/d < Wbar2=U*(7/128)+7/4=1869/1024,
    |W1|/d < Wbar1=U^2*(7/128)+U*(21/40)+Wbar2
                           =108563/40960.              (10)

With l=49/20 and u=9/5, define

    e2=33/200+h_a=5716657/460800,
    e1=U*[33/200+(3/10)*h_a]+l*Wbar2+u*e2
                     =394182851/12288000.

Taking absolute values in (9) proves |w2|/d<e2 and |w1|/d<e1. Here
33/200=U*6/50 bounds M_i*Jglass_i/d. These envelopes maximize only positive
coefficients of1/d and g/d over their complete native intervals; they do
not set the true geometry or choose different actual gap values.

For the output coefficients, (9) gives

    Aexact=(a1+f*l*(1+u), a+f*l, a)
      =(104816371/6624000,80333/7680,31141/4800),
    Bexact=(U^2*(3/10)*h1+a1*Wbar1+f*e1,
            U*(3/10)*h+a*Wbar2+f*e2, h)
      =(4191580905941/60293120000,32993615501/884736000,12419/960).

Exact rational comparison proves the rounded bounds (1).

## 4. Transport and remaining obligations

For a proved connecting path s(z), (1) implies

    |dF/dz| <= [sum_j A_j*|s'_j(z)|]*|F|
                   +d*sum_j B_j*|s'_j(z)|.             (11)

Endpoint comparison may use an integrating-factor theorem without assuming
that the output remains small in the interior. The companion v21 transport
work handles that step. The small-output specialization(2) is pointwise;
it must not silently replace (11) along an unqualified interior segment.

All18 unknowns, the native binary64 indices, signed sources and wedges, both
axes and shared geometry remain. Collisions and zero amplitudes cause no
division or deleted branch. This note provides analytic coefficients for
the original output, not numerical enclosures or observed-data exclusion.
It does not establish arbitrary fifteen-degree path convexity, general
joint injectivity, a global speed floor or blind hardware recovery.

The matching exact control passes 79 checks, including free local derivative
and contact identities, both complete backward recurrences, positive-domain
comparisons and the complete native geometry envelopes. An initial control
assertion incorrectly made the rational lower envelope for T strict; that
envelope equals127/250 exactly, while strictness follows from the physical
B,c inequalities. The control was corrected without changing the theorem.
