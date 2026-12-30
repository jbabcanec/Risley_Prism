> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md)

# Positive canonical wedge responses through seven degrees

September 27, 2026. This follow-up preserves the frozen v1-v9 evidence.
All calculations below are free symbolic identities or exact, whole-domain
scalar inequalities. No optical point, sample record, numerical optical
expression, derivative box, contractor or inverse iteration is evaluated.

For every retained native hardware/source choice and every rotor state on
the seven-degree branch domain, the original three-prism output satisfies

    F_p>0,             F_{s_j}/(d F_p)>1/50,  j=1,2,3.             (1)

Here p is the physical source position in one axis, d is the final distance,
and s_j is that axis's effective face sine, treated as an independent
coordinate. The statement applies to both axes. It does not assert that a
physical wedge-angle column is positive at every time: that derivative also
contains its signed rotor component and the angle-unit conversion.

The native seven-degree class is contained in |s_j|<=1/8 and initial beam
tangent |t0|<=15/32. The exact native glass endpoints, all d in[50,200],
gap g in[2,15], both source positions in[-5,5], and arbitrary rotor states
are retained. The proof also holds on this scalar effective-sine outer cube.
No frequency separation is needed for (1). A conditional inverse using
rotor features still needs its separate design/Gram assumptions.

The new information is uniform positivity of the full, source-dependent
three-prism wedge response, including every upstream and downstream position
term. This is stronger than positivity of the scalar direction transfer.
It is not a positive covariance theorem, a seven-degree inverse theorem,
or full18 recovery. The actual coupled covariance bound remains open.

## 1. Exact source and angular transfers

For one prism write

    a = incoming air direction sine,  s = effective face sine,
    c=sqrt(1-s^2), B=sqrt(n^2-a^2),
    q=a c+B s,       T=B c-a s,
    R=sqrt(1-q^2),   Delta=T-R,
    b=q c-R s,       v=q s+R c.

The seven-degree branch theorem gives c,B,T,R,v>0. Also
q^2+T^2=n^2, b^2+v^2=1, T^2-R^2=n^2-1, and
Delta=(n^2-1)/(T+R)>0. In this note Q denotes a position, not the
homogeneous normal coordinate with the same name in the reduced graph:

    Q=P+3a/B,       P'=M Q+ell b/v,
    M=B R/(v T),   ell=g,g,d for the three stages.                (2)

The old source/angular reciprocity is f_a=1/M for b=f(a,s).
The old monotone wedge formula is f_s=v Delta/(c R)>0. Their useful
product has no exit-root or outgoing-vertical denominator:

    eta=M f_s=B Delta/(c T).                                    (3)

The source-affine position recurrence and source/angular reciprocity are
prior work; see ATTACK_STATE_CONTRACTION_2026_09_17.md and the subsequent
exact transfer notes. The scalar branch method is credited to
EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md; its quantitative seven-degree
extension is SEVEN_DEGREE_RESEARCH_2026_09_27.md. The uniform M<11/8
bound is the earlier UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md.
We do not count those facts as new results here.

Define two contact coefficients by the actual partial derivatives:

    C=-M_s v^3/f_s = (B/T)(s+q R v/T),
    D=-M M_a v^3
      =s Delta [c/T+q^2 v (T+R)/T^3].                           (4)

In particular sign(D)=sign(s), including D=0 at s=0. These identities
retain correlations lost by separately enclosing M_a,M_s,f_s. They follow
by differentiating (2), using R v+q b=c and q v-R b=s. The control reduces
both identities modulo the two unit-circle polynomial identities.

A second useful correlation is

    H=M^2 v^3=B^2 R^2 v/T^2<=1.                                (5)

Indeed T^2-B^2 R^2=(n^2-1)q^2+a^2 R^2>=0 and 0<v<=1.
This is substantially sharper than an independent M upper bound in the
backward lever recurrence below; the numerator's positivity is proved
before using it.

## 2. Uniform contact bounds

Throughout n>=13/10 and |s|<=1/8, T^2>=69/100+R^2 and T>4/5.
Put x=R^2 in[0,1]. The two polynomials

    p1(x)=(121/1024)(69/100+x)-(1-x)x^2,
    p2(x)=(4/25)(69/100+x)-x(1-x)^2

are strictly positive. On each of the four consecutive intervals of length
1/4 their degree-three Bernstein coefficients are positive. The smallest
coefficients across all intervals are respectively 1247/307200 and 449/60000;
the accompanying control reconstructs all coefficients exactly. Thus

    |q| R^2/T<11/32,           q^2 R/T<2/5.

Since B/T=c+q s/T<=37/32 and v=q s+R c,

    |C|<(37/32)(1/8+11/32+1/20)=3071/5120<3/5.                 (6)

In (4), Delta/T<1 and Delta(T+R)/T^2=(n^2-1)/T^2<1.
Consequently

    |D|<(1/8)[1+q^2 v/T]
        <(1/8)[1+2/5+5/32]=249/1280<1/5.                      (7)

No incident-angle or sign choice is fixed in these estimates.

## 3. Downstream levers preserve all three wedge signs

Index the incoming sine of prism i by a_(i-1), its outgoing sine by a_i,
and its outgoing vertical component by v_i. Start P0=p+6t0 and apply (2).
Let F=P3, G_i=product_(r<=i) M_r with G_0=1. Thus F_p=G_3.
For the downstream map at stage i define

    Z_i=partial F/partial P_i>0,
    Lambda_i=(partial F/partial a_i at fixed P_i)/Z_i.

Then Lambda_3=0 and exact differentiation gives

    Lambda_(i-1)=3n_i^2/B_i^3
      +[ell_i-Q_i D_i+v_i^3 Lambda_i]/H_i.                     (8)

Define L_i=ell_i+v_i^3 Lambda_i-Q_i C_i. The exact wedge response is

    F_{s_i}/F_p = eta_i L_i/(G_(i-1) H_i).                     (9)

This is the cancellation-preserving lever formula: the entire downstream
source gain cancels, and every remaining multiplicative factor is positive.
The signed source enters Q_i and is retained in the bound for L_i.

The frozen seven-degree direction bounds imply incoming caps
7/16,7/12,3/4; B_i>6/5,8/7,21/20; v_1>13/16, v_2>2/3;
and |a_1/v_1|<7/9, |a_2/v_2|<8/7. Together with M_i<11/8 they give

    |P0|<=125/16,
    |Q1|<=q1=285/32,
    |Q2|<=q2(g)=3527/256+(7/9)g,
    |Q3|<=q3(g)=302299/14336+(1115/504)g.                       (10)

These are whole-domain position majorants, not sampled trajectories.
Because B_i<=n_i<29/16, 3n_i^2/B_i^3>48/29. Set h=48/29 and

    A2=h+d-q3/5,
    B2=g+(8/27)A2-q2/5,
    A1=h+B2.

Every expression is affine in d,g. Exact corner comparison on the native
rectangle gives A2>40 and B2>12. Hence the relevant numerators in (8)
are positive, so (5) can be used to obtain Lambda_2>A2 and Lambda_1>A1.
Equations (6), (8) and (10) now give the affine lower envelopes

    L1>l1=g+(2197/4096)A1-3q1/5,
    L2>l2=g+(8/27)A2-3q2/5,
    L3>l3=d-3q3/5.

Their exact minima on d in[50,200], g in[2,15] are

    min l1=565155915749/129313013760>4,
    min l2=20816729/3157056>6,
    min l3=1249903/71680>17.

Applying the same affine corner comparison after subtracting a multiple
of d yields the stronger normalized bounds

    L1/d>2/25,          L2/d>3/25,          L3/d>17/50.          (11)

In particular, all three full wedge levers remain positive even with
adverse signs of source, beam and the other wedges.

## 4. Response-ratio floor and further exact cancellations

Since T<=n, R<=1 and n>=13/10, Delta>=n-1>=3/10. Also
cT/B=c^2-a s c/B<35/32, using |a|<=3/4 and B>1. Therefore

    eta>48/175.

Using H<=1, G_(i-1)<=(11/8)^(i-1) and (11) in (9), respectively,

    F_s1/(dF_p)>96/4375>1/50,
    F_s2/(dF_p)>1152/48125>1/50,
    F_s3/(dF_p)>26112/529375>1/50.                            (12)

For the frozen feature scale c_j^scale>0 this proves
kappa_j=F_sj/(d c_j^scale F_p)>1/(50 c_j^scale). The repeated letter c
in the earlier feature notation does not denote the face cosine here.

There are two additional exact identities useful for future correlated
bounds. With total outgoing sine a_3,

    (partial_sj a_3)/(partial_a0 a_3)=G_(j-1) eta_j.            (13)

All downstream angular amplification cancels. Also

    partial_sj log G_3
      =-eta_j [C_j/H_j
          +sum_(i>j) D_i/(H_i product_(r=j)^(i-1) M_r)].       (14)

These follow from f_a=1/M, (4), and the chain rule. Formula (14) can feed
the residual-proportional gain term of SOURCE_NORMALIZED_RESPONSE_2026_09_27.md.
It is an identity, not a claimed small numerical bound for that term.

At fixed hardware and rotor state, integrating (1) on a componentwise
ordered effective-sine segment gives a signed output separation. Opposing
effective-wedge increments can still cancel, and physical wedge changes
have rotor signs varying between samples. Positive (12) consequently does
not imply positivity of the source-eliminated covariance or a fixed-metric
joint inverse. Relative response radii and their correlation with the
actual rotor design remain the next quantitative target.

## 5. Reproducibility and scope

`experiments/seven_degree_response_ratios_2026_09_27.py` checks the free
derivative identities, exact polynomial remainders, Bernstein coefficients,
stage inequalities, affine minima and response floors. Its report is
`experiments/results/universal_attack_2026_09_27/seven_degree_response_ratios.json`.
It imports no optical forward model, graph or enclosure routine. Native
binary64 index endpoints are checked only against the rational proof bounds.
Earlier five-degree inverse certificates, the seven-degree branch proof,
and all frozen files are unchanged. There is no new recovery experiment,
noise threshold for wedge recovery, or full18 uniqueness claim.
