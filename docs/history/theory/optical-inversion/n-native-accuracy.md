> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/N_native_accuracy.md)

# N. A nonempty finite-record theorem at native accuracy 1/1000

2026-09-29. **Computer-assisted theorem**, solely because physical-order
separation uses G3's validated curvature inequality. All other steps below
are analytic, algebraic or exact rational inequalities.

This proves a P=2 theorem with a finite, explicitly specified sufficient
record length and a strictly positive hard noise allowance for every
declared integer wedge scale a>=10. Every native physical competitor is
covered. Taking the union of these scales removes the positive lower
wedge cutoff; P_full_wedge_range.md gives the precise quantifiers and
the unavoidable exact-zero obstruction. The constants are conservative;
the theorem does not assert accuracy at K=200 or at an instrumental
allowance such as 10^(-5). No solver or optical record is used in the proof.

## 1. Explicit shape modulus once rotors are matched

Let a>=4 be an integer, a0=1/a<=.31, and let a_c be (M1). Suppose the
intrinsic extensions of a truth with |Ai|>=a0 and a native competitor
with matched rotor signs and |Ai'|>=a_c have distance <=epsilon.
The following formulas give one bound for every remaining coordinate.

First require

    0<epsilon<=1,
    epsilon<mG(a0),
    mG(a0)=min(1,[a0^8/(24*204800^5*16384^3)]^2).     (N1)

G3 then proves the same physical order. It uses only the small real
tilt square, where L's extensions equal the physical responses. The
truth's last wedge has modulus >=1/a. Its flat first-prism slices
satisfy E4's domain, for both axes. Define, using E4's explicit integers
E and C_a,

    v(epsilon)=600(4 C_a epsilon)^(1/E).              (N2)

E4 gives errors at most v in A2,n2,d and in each flat-slice sigma,Q.
In particular it proves this without any hypothesis that either true
beam axis is centered or normally incident.

For each fixed |u1|<=1/100, E2 supplies entering tangents |T|<.49,
offsets |Q|<18 and |X0|/d<.85 for both systems. The last response is
physical for every real |u2|<=1, since its incoming sine is <.432 and
|q2|<.432+1.8*.31<1. On the complex disk |u2|<=1/2 it is analytic
with modulus <400. For example |s|<=.155, |q|<.72, |R|>.69,
|v|>.56 and |Hface|>1.13 give this bound directly.

Use four nodes 0,h,2h,3h with h=(epsilon/2073600)^(1/4). F's
interpolation lemma with r=1/2 and per-function bound 400 gives the
pairwise quadratic-coefficient error

    e2(epsilon)=17280 sqrt(epsilon).                (N3)

Indeed h<r/6 for epsilon<=1, the two-function remainder is
1600(6h)^4=epsilon, and the coefficient row norm is 6/h^2.
All node values have discrepancy <=epsilon by the torus bound.

Take C2=1600 (Cauchy's bound), Xmax=180 and A_min=a_c in E2. An
explicit entering-ray modulus is therefore

    Rerr=e2/(50 a_c^2)
          +1600[2v/(50 a_c^3)+v/(2500 a_c^2)],
    verr=epsilon/50+180v/2500,
    T_err=[Rerr+7v+(945/676)verr]/(111/33800),
    tau_err=(3240/2197)T_err+(1125/2197)v,
    P_err=epsilon+200T_err+v/2+3tau_err.             (N4)

The coefficient 1125/2197 equals
nmax*Tmax*(1+Tmax^2)/nmin^3 with nmin=1.3,nmax=1.8,Tmax=.5;
3240/2197 equals nmax^2/nmin^3. Thus (N4) is precisely E2(R5,R6).
The direction-angle discrepancy is at most T_err radians. At u1=0
the tangent discrepancy also directly bounds the source tangent.

For completeness define a finite-value coefficient modulus on the
small upstream interval. Set W1=20/3, W3=4/3 and, for delta>0,

    h_M(delta)=min(1/300,[delta/(5184 M)]^(1/4)),
    B_j(delta;M)=2 W_j delta/h_M(delta)^j, j=1,3,
    B_j(0;M)=0.                                   (N5)

If two functions are analytic on |u|<=1/2 with norms <=M and differ
by <=delta on |u|<=1/100, F(F7) bounds their coefficient differences
by (N5). The chosen h makes all four nodes belong to the known real
interval and the pairwise Taylor remainder <=delta.

The first outgoing angle has analytic norm <2 on |u1|<=1/2. The
entry position of prism 2 has norm <100 there. Here are explicit
envelopes: |s1|<=.155, |q1|<.71, |R1|>.70, |v1|>.58,
|Hface1|>1.13, |b1|<.92, |ell1|<3.4, |t1|<1.6.
Thus |P1|<3.4*9.05+15*1.6<100. The convergent arcsine series gives
|theta1|<=arcsin(.71)+arcsin(.155)<2. These are analytic positive
branches through u1=0, not estimates on sampled optical states.

Put

    e1=B_1(T_err;2), e3=B_3(T_err;2),
    eP0=P_err, eP1=B_1(P_err;100), cmin=3a_c/10.

Use F with Fmin=.3,Fmax=1,C1=C3=1,Tmax=.5. The inequality F<1
follows from n^2+(n^2-1)T^2<=3.8<4. Its angular errors are

    eR=6e3/cmin^3+18e1/cmin^4,
    eH=3T_err,
    eF=[eR+(1+10+200/9)eH]/3,
    eA1=(10/3)e1+(100/9)eF,
    en1=(20/13)eF+(15/13)T_err.                     (N6)

Use P0max=17,P1max=200,taumax=.4,gmax=15 in F(F6). The first
two bounds follow respectively from the native zero-tilt formula
and Cauchy's inequality with M=100,r=1/2. Explicitly,

    etau1=(3240/2197)T_err+(1125/2197)en1,
    eD=(5/4)eF+(12/5)T_err+etau1/2,
    eU=eP1/a_c+200eA1/a_c^2+(9/10)eP0
          +17(etau1+T_err),
    eg=(10/3)(eU+15eD),
    ep=eP0+eg/2+21T_err+3etau1.                    (N7)

These estimates apply separately on both axes; the shared gap and
first-prism hardware satisfy either axis's bound. Multiplication by
67 converts sine-wedge errors to degrees on the native interval;
multiplication by 60 converts tangent/direction errors to degrees.
Define the native shape modulus

    Omega_a(epsilon)=max(67v,67eA1,en1,60T_err,eg,ep). (N8)

It bounds all ten nonspeed/nonphase native coordinates. It is explicit,
nondecreasing and tends to zero as epsilon decreases to zero. This last
assertion follows directly from the positive exponents in (N2)--(N7):
B_j(delta;M) tends to zero for j=1,3. No unspecified inverse norm or
minimum over hardware occurs in (N8).

A closed power bound avoids even a search for a sufficiently small
epsilon. Evaluate the formulas (N2)--(N8) at epsilon=1, solely to define
the positive algebraic constant B_a=Omega_a(1). Then

    Omega_a(epsilon)<=B_a epsilon^(1/(4E)), 0<epsilon<=1. (N8a)

To verify this, E>=2 and every term of (N4) is bounded by its value
at 1 times epsilon^(1/E). Furthermore (N5) is exactly

    B_j(delta;M)=2W_j max(300^j delta,
                       (5184M)^(j/4)delta^(1-j/4)).

For 0<rho<=1 it satisfies B_j(rho delta;M)<=
rho^(1-j/4)B_j(delta;M). Thus every term in (N6),(N7) is bounded
by its value at 1 times epsilon^(1/(4E)); taking the maximum proves
(N8a). Evaluating a formula at 1 here is not applying the order
theorem at that error; it only defines its known bounding constant.

## 2. Choosing a nonempty regime and actual positive constants

Fix t=1/1000 and any declared integer a>=10. In (M1) set a0=1/a
and define directly

    epsilon=min(1/2,mG(1/a)/2,[t/(2B_a)]^(4E)).      (N9)

Every number here is given by the finite integer recurrences of E4
and the rational/radical formulas above. In particular epsilon is
a specified positive real algebraic number, not an unquantified
small-enough constant. Equations (N8a),(N9) imply Omega_a(epsilon)
<=t/2 and the strict order condition (N1).

Apply M section 5 with this epsilon and requested rotor accuracy t/2.
Use its explicit ceiling rule for q0,q1,q2. To select a nonempty speed
class after these degrees have been fixed, put

    Q=4q2^2, L=4Q^2+2Q+1, D=2Q+1,
    delta=10/L.                                    (N10)

Require the truth to satisfy

    |Ai|>=1/a,
    dist(v.N,20Z)>=delta for 0<|v|_1<=2Q.          (N11)

The truth and every competitor must be physical at the measured
timestamps, as in the original problem. No whole-torus margin is
imposed on competitors or needed in M. Let K0 and eta0 be the explicit
expressions (M12) using (N9),(N10). More generally one may declare
any rational 0<delta<=10 in place of 10/L, impose the same finite
test (N11), and use that delta in (M12). The proof of N2 is unchanged;
nonemptiness for a different delta must be established separately.
P2 gives a second explicit choice admitting the fixed speeds sqrt(2),
sqrt(3) at every wedge scale.

**Lemma N1 (nonvacuity).** For every integer a>=10, the regime (N11)
with delta=10/L contains a nonempty open set of native, whole-torus-
physical hardware in each of the four wedge-sign choices; eta0>0
and K0 is finite.

Proof. I_nonresonance_and_fibers.md gives the exact speed pair

    N1=20/L+sqrt(2)/(100 Q L),
    N2=20D/L+sqrt(3)/(100 Q L),

whose nonzero integer relations of length <=2Q have circular distance
greater than 499/(25L)>delta. Its two speeds are strictly inside the
native speed interval. The finite set of strict inequalities remains
valid in an open neighborhood of this pair.

Independently choose either sign for each Ai and take
1/a<|Ai|<min(.12,2/a), 1.35<ni<1.45, 90<d<110,
4<g<6, |sin(beta_x)|,|sin(beta_y)|<.01, |p_x|,|p_y|<.1,
and phases in a small open interval around zero. The first tangential
Snell sine is <.01+1.45*.12=.184; its outgoing horizontal sine is
<.304. The last tangential sine is <.304+1.45*.12=.478.
All vertical and face-intersection denominators are bounded away
from zero by the same bounds (or by L1). Thus the entire torus is
physical. These are inequalities for an open parameter domain,
not a generated or tested example. All choices in M are finite
positive arithmetic expressions, proving the final claim. QED.

**Theorem N2 (full-prior finite-record confinement).** Let K>=K0,
0<=eta<=eta0, and let a native P=2 truth satisfy (N11) and have
physical samples at k/20. Suppose the two measured coordinates at
each timestamp differ from the truth by at most eta. Then every
native physical specification compatible with those measurements
within the same eta has the same physical rotor order, and

    max_{j=1,...,14}|theta_j'-theta_j|<=1/2000<1/1000. (N12)

All coordinates in (N12) are in their original units: degrees, Hz,
indices and geometric lengths. The full native prior quantifier
includes candidates outside the truth's regime (N11).

Proof. L provides a common, uniformly controlled extension for every
candidate using only native physical parameters. M1 proves the rotor
matching, wedge floor, signs and phase/speed bounds for every compatible
candidate. M2 and M's explicit budget give torus error <=epsilon.
G3 with (N9) fixes the physical order. Equations (N2)--(N8) give
each shape error <=t/2. M's rotor target t/2 bounds the other four
coordinates by t/2. No candidate membership in (N11) is assumed.
This proves (N12). QED.

The same proof works for any declared rational 0<t<=1: use that t in
(N9), rotor target t/2 in M, and replace 1/2000 by t/2 and 1/1000
by t in (N12) and the selection/rounding statement below. Thus 1/1000 is a
chosen accuracy, not a fixed resolution limit.

More generally, (M5),(M11),(N8) are explicit coordinate bounds, not
just the fixed tolerance statement. For degrees satisfying (M4), use
the computed e and alpha in M11 to obtain eps_T; whenever eps_T<mG,
the shape errors are bounded by Omega_a(eps_T). At fixed degrees and
record length these sufficient bounds have a truncation floor even
when eta=0. Increasing the declared degrees and K reduces that floor.

## 3. Constructing a compatible physical representative

**Proposition N3.** For rational observations and rational allowance,
a finite exact procedure returns a compatible physical representative
whenever the compatibility set is nonempty. Under Theorem N2 it can
select that representative inside the declared truth regime. Every
compatible native specification then lies within 1/2000 of the selected
representative, coordinate by coordinate. Arbitrarily accurate native
approximations are computable; rounding each selected coordinate within
1/2000 gives an enclosing radius 1/1000 for the entire compatible set.

Proof. Use the uniform-sampling polynomial graph of
EXACT_DECISION_ENGINE.md, restricted to two prisms, or the following
equivalent construction. For rotor i represent its one-step phase
by c_i+is_i=exp(2pi i Ni/20), on the arc
[-7pi/20,7pi/20], and its initial phase by a second unit-circle pair
on [-pi/10,pi/10]. At timestamp k their product with (c_i+is_i)^k
gives the required sine and cosine by polynomial recursion.
Wedge and beam angles are also represented by their sine and positive
cosine, restricted to the native arcs. All arc endpoints are real
algebraic numbers since they are trigonometric values at rational
multiples of pi.

Keep every positive optical square root as an auxiliary variable,
impose its defining polynomial, and clear transfer denominators only
while retaining their branch signs and nonvanishing guards. The
timestamp compatibility bands and native prior are then a finite
semialgebraic formula. A complete sign-invariant cylindrical
decomposition, for example E4's full projection and lifting, either
proves it empty or selects an algebraic point in a compatible cell.
Strict branch guards are allowed. The true specification guarantees
nonemptiness under N2. The arc charts are one-to-one, and computable
inverse trigonometric functions recover the native angles and speeds.

Under N2, impose (N11) on the selected representative as well. This
does not restrict the competitors in the guarantee. It preserves
nonemptiness because the unknown truth satisfies (N11). The extra
conditions are themselves semialgebraic in the one-step clock: write
z_i=c_i+is_i. For every integer vector v required in (N11), impose

    Re(z1^v1 z2^v2)<=cos(pi*delta/10).

Negative powers mean conjugate powers on the unit circle. This is
exactly dist(v.N,20Z)>=delta, and the right side is a specified real
algebraic constant for rational delta. At delta=10/L it is cos(pi/L).
Add a^2 A_i^2>=1 for the wedge floors. The same
complete procedure can therefore select a compatible representative
in the regime. Apply N2 again with this representative as the truth:
it has the required regime, guards and residual, so every native
compatible specification is within 1/2000 of it. This proves the
stated entire-fiber radius, including the rounding allowance.

This construction adds no residual allowance. The exact selected
representative fits within eta. If only rounded coordinates are
reported, (N12) plus the declared rounding bound is the error claim;
one must not claim the rounded point still fits within eta without
checking its residual separately. QED.

This is an existence-and-construction theorem. It asserts neither a
feasible runtime for full projection nor that the saved bounded backend
implements an unlimited version of it. No decision on optical data
has been executed for this result.

## 4. Limits of the theorem

The theorem closes global E, full-prior competitor coverage, physical
order, nonvacuity, constructive selection and the native 1/1000 target
for the explicitly allowed longer-record formulation. Its record
bound is sufficient; it is not the shortest possible record length.

It does not establish the original K=200 instrumental-noise target.
The explicit E4 integer recurrence and uniform Fejer estimates are
far too conservative for that claim. Nor does (N11) say that systems
failing its finite nonresonance test are physically nonidentifiable.
In particular it does not classify every all-active collision fiber.
That separate exceptional-fiber question is addressed explicitly in
O_exceptional_fibers.md; no ambiguity is inferred just from a failed
spectral separation inequality.
