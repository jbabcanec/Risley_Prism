> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md)

# Upper response envelopes and a common-factor mixed-sign cone

September 27, 2026. New follow-up after frozen v10; no earlier file is
changed. Only free symbolic identities and exact whole-domain scalar
inequalities are used. There are zero optical states, observations,
expression evaluations, derivative boxes, contractors or forward calls.

Two useful upper bounds for the actual three-prism map are

    0<F_sj/d<(49,44,56)_j,
    0<r_j=F_sj/(d F_p)<(125,112,143)_j.                    (1)

More importantly, all three columns have a common positive factor:

    F_sj/d=Phi*w_j,             Phi=1/(G*v3^3)>0,         (2)

with the following rigorous open intervals:

    w1 in (32/175,                 3168/721),
    w2 in (294912/3129875,         3740/707),
    w3 in (2717908992/43470833875, 16940/3609).             (3)

The common factor must be retained before forming a mixed-sign secant.
This is substantially stronger than using three independent intervals
from (1), and extends the earlier ordered-increment test to some opposing
increments. It does not prove positivity of the joint covariance or a
general seven-degree inverse.

Scope is the same seven-degree effective-sine cube and rational outer
domain proved in v10. All native glass, beam, geometry and source ranges
remain, with arbitrary rotor states and both axes. The exact native index
endpoints are not replaced by decimal endpoints. The variables s_j are
independent effective face sines; a physical wedge column also contains
its signed rotor component and angle conversion. In finite-lag statements
the same system's hardware and source are held fixed along the effective-
sine segment. They may all remain unknown in a necessary-condition test.

## 1. Frozen inputs and useful scalar upper bounds

Use the exact notation of SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md:

    Q_i=P_(i-1)+3a_(i-1)/B_i,
    P_i=M_i Q_i+ell_i a_i/v_i,   ell=(g,g,d),
    G_i=product_(r<=i) M_r, G=G3,
    eta_i=M_i f_s_i=B_i(T_i-R_i)/(c_i T_i),
    C_i=-M_s_i v_i^3/f_s_i,   D_i=-M_i M_a_i v_i^3,
    H_i=M_i^2 v_i^3,         J_i=3n_i^2/B_i^3.

The v10 bounds used here are

    M_i>m_i=(3072/3577,55296/69445,57344/100589),
    M_i<U=11/8,        G>g0=1391569403904/3569540986655,
    v_i>V_i=(13/16,2/3,2/5),
    |a_(i-1)|<A_i=(7/16,7/12,3/4),
    B_i>Bmin_i=(6/5,8/7,21/20),
    |q_i|<Qmax_i=(2/3,13/16,125/128),
    R_i>Rmin_i=(11/15,9/16,1/5),
    |C_i|<C0=3/5,       |D_i|<D0=37/256,      H_i<=1.

The sharper D0 is the independently checked alternative identity in the
v10 response audit. No new numerical derivative enclosure is used.
The full native source and beam bounds yield the signed-position envelopes

    |Q1|<=q1=285/32,
    |Q2|<=q2(g)=3527/256+(7/9)g,
    |Q3|<=q3(g)=302299/14336+(1115/504)g.                   (4)

Since c_i^2>=63/64, c_i>99/100. The identity
T_i^2=R_i^2+n_i^2-1 with n_i<29/16 implies

    Delta_i=T_i-R_i<delta_i=(1,17/16,4/3).

For each stage the exact sufficient comparison is
2*Rmin_i*delta_i+delta_i^2>585/256. Consequently

    f_s_i=Delta_i[1+q_i s_i/(c_i R_i)]<fbar_i,
    fbar_i=delta_i[1+Qmax_i/(8*(99/100)*Rmin_i)],

    eta_i<ebar_i=delta_i/[63/64-A_i/(8Bmin_i)],
    J_i<jbar_i=(3/Bmin_i)[1+(A_i/Bmin_i)^2].              (5)

The denominators in (5) are positive. The last expression keeps
n_i^2=B_i^2+a_(i-1)^2 before taking bounds, avoiding an unrelated maximum
index in the numerator. The old lower eta_i>48/175 is retained.

## 2. Upper bounds without squaring each inverse source gain

Let Z_i=partial F/partial P_i=product_(r>i)M_r and let
Acal_i=partial F/partial a_i at fixed P_i, with Acal_3=0.
The exact backward chain rule is

    Acal_(i-1)=Z_i M_i J_i
       +Z_i(ell_i-Q_i D_i)/(M_i v_i^3)+Acal_i/M_i,

    F_s_i=f_s_i[Z_i(ell_i-Q_i C_i)/v_i^3+Acal_i].        (6)

The positivity of Acal_1,Acal_2 follows from the earlier positive Lambda
recurrence. Formula (6) uses one inverse M at each angular propagation.
Bounding Lambda=Acal/Z first and then multiplying by an unrelated G upper
bound would lose this cancellation and gives substantially larger caps.

For the actual d,g define the following upper envelopes, retaining their
geometry dependence throughout:

    E2=U*jbar3+(d+D0*q3(g))/(m3*V3^3),
    E1=U^2*jbar2+U*(g+D0*q2(g))/(m2*V2^3)+E2/m2,

    B1=fbar1[U^2*(g+C0*q1)/V1^3+E1],
    B2=fbar2[U*(g+C0*q2(g))/V2^3+E2],
    B3=fbar3*(d+C0*q3(g))/V3^3.                          (7)

Then Acal_i<Ei and F_s_i<Bi. Every coefficient of d,g and the constant
term in these affine expressions is positive. Hence Bi/d is maximized
over the complete native geometry rectangle at d=50,g=15. Exact rational
comparison gives Bi/d<49,44,56 respectively. Dividing by the exact g0
gives the source-relative upper bounds 125,112,143 in (1).

The expressions (7), rather than only the rounded universal constants,
can be used with tighter geometry intervals. No geometry or source has
been calibrated or fixed to obtain the theorem.

## 3. Preserve the common final-distance factor

Set h=H3=M3^2 v3^3 in(0,1] and K_j=eta_j G_(j-1).
Expanding the exact backward recurrence gives (2) with w_j=K_j*chi_j,
where

    chi3=1-Q3*C3/d,

    chi2=1-Q3*D3/d+J3*h/d
            +(g-Q2*C2)*h/(d*v2^3),

    chi1=1-Q3*D3/d+J3*h/d
            +(g-Q2*D2)*h/(d*v2^3)
            +J2*M2^2*h/d
            +(g-Q1*C1)*M2^2*h/(d*v1^3).                 (8)

This is an exact source-dependent identity. In particular the last-distance
term is the same one before any independent enclosures are introduced.

Write x_+=max(x,0), alpha2=27/8, alpha1=7744/2197. For lower bounds,
one must split negative numerators BEFORE using h<=1. The exact deficits

    Dchi1(g)=D0*q3(g)+alpha2*(D0*q2(g)-g)_+
                          +alpha1*(C0*q1-g)_+,
    Dchi2(g)=D0*q3(g)+alpha2*(C0*q2(g)-g)_+,
    Dchi3(g)=C0*q3(g)

give chi_j>1-Dchij(g)/d. Each deficit is convex and nonnegative in g.
Its maximum on[2,15] is at an endpoint; then d>=50 suffices. The exact
minimum lower envelopes are respectively

    1226294196781/1814180659200 >2/3,
    3635578021/8257536000       >2/5,
    1249903/3584000            >1/3.

The upper numerators are

    Uchi1=D0*q3+jbar3+alpha2*(g+D0*q2)
                         +U^2*jbar2+alpha1*(g+C0*q1),
    Uchi2=D0*q3+jbar3+alpha2*(g+C0*q2),
    Uchi3=C0*q3.

They give chi_j<1+Uchij/d, and their maxima occur at d=50,g=15.
Exact rational comparison proves

    2/3<chi1<33/8,   2/5<chi2<10/3,   1/3<chi3<5/3.     (9)

Combine (9), eta>48/175, eta<ebar, G_(j-1)>product_(r<j)m_r,
and G_(j-1)<U^(j-1) to obtain (3). Finally

    512/1331 < Phi < 1/[g0*(2/5)^3].                    (10)

The lower bound follows from G<U^3 and v3<=1. This positive shared
multiplier is not replaced by independent copies when taking a secant.

## 4. Quantitative mixed-sign finite-lag condition

Take two effective-sine vectors of the same fixed hardware/source system,
and the straight segment between them inside the proved cube. Denote their
difference by Delta s. Integrating (2) and normalizing by the single
positive integral Phibar yields exactly

    Delta F=d*Phibar*sum_j wbar_j*Delta s_j,

where each wbar_j remains in its interval (3), because the averaging
weights are the same positive Phi along the segment. Let l_j,u_j be the
endpoints of (3). Therefore the mixed-sign sufficient dominance test is

    L=sum_(Delta s_j>=0) l_j*Delta s_j
       +sum_(Delta s_j<0) u_j*Delta s_j >0.              (11)

If (11) holds, Delta F>d*(512/1331)*L. No multiplication of a possibly
negative L by a lower Phi bound is permitted. For a negative or unresolved
cone sum, retain both endpoints and apply ordinary signed interval product
rules. Reversing the increment gives a decreasing test.

The free rational increment (1/100,-1/4000,0) passes (11). The independent
source-relative windows from (1) and the v10 lower r windows do not prove
its sign. This comparison uses a formal increment, not evaluated optical
states or a claim that a particular native rotor pair realizes it. The
new test can be applied only after a candidate system or parameter cell
proves the corresponding signed increments.

This strengthens the quantitative premise of the September17 finite-lag
separators and September18 rotor-ordering mechanism; it does not supply a
complete rotor cover or resolve their broad full18 obstruction. Observed
differences must include their deterministic two-row error allowance;
per-axis RMS eta permits sqrt(2N)*eta for a pair, not2eta. No observation,
including a synthetic zero record, is instantiated in the accompanying
control. Joint covariance positivity, small response variation relative to
the paraxial feature scales, and general seven-degree inversion remain open.

Evidence: `experiments/seven_degree_response_envelopes_2026_09_27.py` and
its source-hashed report under `experiments/results/universal_attack_2026_09_27/`.
