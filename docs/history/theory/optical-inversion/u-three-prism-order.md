> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/U_three_prism_order.md)

# U. A quantitative physical-order invariant for three prisms

2026-09-30. Computer-assisted theorem on the entire R5 product family.
All three glasses, wedges, phases, distances and beam coordinates remain
unknown. The proof retains the third prism's flat-plate propagation,
including when that plate lies between or after the two active rotors.
No nominal configuration, sampled recovery rate or statistical argument
is used. This is not a Lean theorem.

This extends the corrected curvature expression of G3 from P=2 to P=3
on R5. It identifies the complete physical order with an explicit
separation bound using coefficients of total degree at most three.
Its input remains a labelled normalized response, supplied by the rotor
and torus part of R; coefficients are not given directly by raw timestamps.

## 1. Observable expression and theorem

Hold one rotor at zero tilt and expand the response of the other two in
normalized inputs u1,u2 at zero. Define L1=[u1]X, L2=[u2]X and
Cij=[u1^i u2^j]X. Taylor coefficients include factorial denominators.
Set

    W=(L1 C12-L2 C21)L1 L2-C11(L1^2 C02-L2^2 C20),
    S=W L1 L2.                                            (U1)

**Theorem U1.** In R5, if the rotor labelled 1 physically precedes the
rotor labelled 2 and both wedges are nonzero, then S>0. Reversing their
physical order gives S<0. If either wedge is zero then S=0. For two
nonzero wedges satisfying |A1|,|A2|>=a0,

    |S| > 65000 a0^8.                                    (U2)

This applies to EACH of the three pairs, whichever location the remaining
flat prism occupies. The three signs therefore determine the complete
physical order. Either measured axis suffices. The same orientation sign
holds for both axes, arbitrary allowed beam signs and offsets, and either
sign of either wedge. Constants are in the native position units.

The competitor may change every hardware coordinate within R5; it need
not share any glasses or geometry with the truth. A wrong-order competitor
has the opposite sign or zero, so it cannot approach the truth's invariant
closer than the positive margin U2.

## 2. Retaining the third plate analytically

Use physical positions i<j in {1,2,3} for the two active rotors. Let
T be the source tangent and F_k=sqrt(n_k^2+(n_k^2-1)T^2)-1. Put

    H=1+T^2, f=F_i, h=F_j, D=d+(3-j)g, r=1/D,
    tau_k(T)=T/(F_k+1).

At fixed glass, derivatives of tau are

    n_k^2=((F_k+1)^2+T^2)/H,
    tau_k'=n_k^2/(F_k+1)^3,
    tau_k''=-3n_k^2(n_k^2-1)T/(F_k+1)^5,
    tau_k'''=-3n_k^2(n_k^2-1)/(F_k+1)^5
                  +15n_k^2(n_k^2-1)^2 T^2/(F_k+1)^7.      (U3)

Parametrize the first active prism by its outgoing tangent x, and the
second by its face tangent m. The response divided by D has form

    G(x,m)=q(x)lambda(x,m)+L(t(x,m)),
    L(t)=t+3r sum_(k>j) tau_k(t).                         (U4)

The terms after j retain every downstream flat plate. At x=T write
q=q(T), v=q'(T), w=q''(T), l=L'(T), ll=L''(T), lll=L'''(T).
The position before the first active prism and propagation between the
active prisms give

    q1=r[p+(6+(i-1)g)T+3 sum_(k<=i) tau_k],
    q=q1+r(j-i)gT+3r sum_(i<k<=j) tau_k,
    v=r(j-i)g+3r sum_(i<k<=j) tau_k'
                                 -q1 T/[(f+1)H],
    w=q1[-2+T^2(f+2)(f-1)/(f+1)^2]/(f H^2)
                                 +3r sum_(i<k<=j) tau_k'',
    l=1+3r sum_(k>j) tau_k',
    ll=3r sum_(k>j) tau_k'', lll=3r sum_(k>j) tau_k'''.    (U5)

For (i,j)=(1,3), the middle plate is retained in the sums between i and j.
For (1,2), the last plate is retained in L. For (2,3), the first flat plate
is retained in q1. Dropping any of these terms would change the theorem.

To verify the first-prism part of w, its outgoing tangent has coefficients
b=Hf and c=HTf(3f+2)/2 in its face tangent; the propagation factor has
coefficients e=-Tf/(f+1) and e2=-f[H+T^2/(f+1)^2]. Thus its second
derivative after reparametrization by outgoing tangent is
2q1(e2/b^2-e c/b^3), equal to U5's q1 term. The reproducer checks this
identity and all three tau derivatives exactly.

For the second active prism set

    b=Hh, c=HTh(3h+2)/2,
    e=-Th/(h+1), e2=-h[H+T^2/(h+1)^2].

Primes below mean fixed-glass derivatives with respect to T; algebraically
they are evaluated using

    partial_T + [h(h+2)T/((h+1)H)] partial_h.

The coefficients of G in coordinates (x-T,m) are

    L1=v+l, L2=q e+l b,
    C20=(w+ll)/2, C02=q e2+l c+ll b^2/2,
    C11=v e+q e'+ll b+l b',
    C12=v e2+q e2'+ll c+l c'+lll b^2/2+ll b b',
    C21=(w e+2v e'+q e''+lll b+2ll b'+l b'')/2.           (U6)

All these expressions are rational. Substitute them into U1's W and write

    W=h^2 R.                                              (U7)

Factoring this rational expression before interval evaluation preserves
cancellations, especially those introduced to remove independent input
coordinate changes. No observation fitting is involved.

## 3. Exact continuum inequalities

**Lemma U2.** After U5 is substituted, for each of the three pairs, on

    0<=T<=.021, .3<=F1,F2,F3<=.401,
    1/215<=r<=1/50, 2<=g<=15, -1<=p<=1,                  (U8)

one has

    R>1/50, L1>1, L2>29/100.                             (U9)

Proof. Integer interval arithmetic with denominator 2^70 evaluates the
factored rational expression on the ENTIRE seven-dimensional box. Each
case succeeds on the root box; no subdivision is needed. The exact
intervals are saved in the report. For orientation, rounded lower bounds
for R are .4488 for (1,2), .0265 for (1,3), and .4459 for (2,3).
Every acceptance comparison is with the exact rational 1/50. The third
plate formulas and their shared r are retained. QED.

U8 contains the whole R5 family: |T|<.020005, F_k in [.3,.401], and
50<=D<=215. Negative T is covered by simultaneous reflection
(T,p)->(-T,-p). Under this reflection q,w,ll change sign, v,l,lll
do not; substitution in U6 shows that R,L1,L2 are unchanged. The program
also checks the corresponding symbolic reflection identity for R.

## 4. Return to the measured normalized coordinates

Under an independent input change whose first derivative is a, W changes
by a^3. Terms involving the second derivative cancel. For example, an
input substitution x=a u+z u^2+... changes

    L1 -> a L1, C20 -> z L1+a^2 C20, C11 -> a C11,
    C12 -> a C12, C21 -> z C11+a^2 C21,

and direct substitution gives W -> a^3 W. Exchange of the two labels
negates W. These polynomial identities are checked exactly.

For our coordinates, dx/du_i=H f A_i and dm/du_j=A_j. Output rescaling
by D multiplies W by D^4 and L1 L2 by D^2. Consequently the actual
observable S in native units is

    S=D^6(Hf)^4 A_i^4 A_j^4 h^2 R L1 L2.                 (U10)

Using U9, D>=50, Hf>=.3 and h>=.3 gives

    S/a0^8 > 50^6(.3)^4(.3)^2(1/50)(29/100)
             =528525/8 >65000.

This proves U1/U2 and also explains why unknown wedge signs cannot
reverse the physical-order verdict. If a wedge vanishes, its response
coordinate is constant and U1 vanishes directly. QED.

## 5. A conservative coefficient-error budget

The polynomial S is the sum of four degree-six monomials in the seven
observable coefficients:

    L1^3 L2^2 C12 - L1^2 L2^3 C21
       - C11 L1^3 L2 C02 + C11 L1 L2^3 C20.

If two coefficient vectors have every entry bounded by B and pairwise
error at most E, segment differentiation gives

    |Delta S| <=24 B^5 E.                                (U11)

An exact uniform choice is B=50. The same interval evaluation encloses
all seven coefficients in U6. To convert them to normalized inputs put
a=Hf A_i and z=HTf(3f+2)A_i^2/2. The seven measured coefficients are

    D a L1, D A_j L2, D(z L1+a^2 C20), D A_j^2 C02,
    D a A_j C11, D a A_j^2 C12, D A_j(z C11+a^2 C21).

Here the right-hand symbols refer to U6. Use D<=215, |A_i|,|A_j|<=.31
and the enclosing intervals. The largest bounds for the three pair
positions are below 37.64, 45.66, and 36.21 respectively. The program
checks each against the exact rational bound 50; these are all-box
derivative estimates, not derivatives evaluated at nominal hardware.

Thus a sufficient pairwise jet allowance to exclude all wrong orders is

    E <= [65000/(48 B^5)] a0^8.                          (U12)

The factor 48 reserves half the separation margin. Only the truth needs
the wedge floor. Competitors with zero wedges have S=0 and are excluded
by the same argument. This bound is conservative, but is an ordinary
explicit power bound, with no polynomial-elimination height recurrence.
For a0=.1 the right-hand side exceeds 4*10^(-14).

For a finite readout, S's complex majorant proof permits independent
sine-tilt changes of modulus .31/19 about the flat state, and so gives
a holomorphic normalized polydisk of radius 1/20 with |X|<800.
Finite values can supply the jets by tensor Chebyshev interpolation on
a smaller square inside that polydisk, with T14's aliasing argument.
This uses S's Section 3 sine-tilt perturbation inequalities, not a claim that phase
strip analyticity alone implies a sine-coordinate polydisk.
U12 is a budget on the recovered coefficients,
not a directly declared detector-noise allowance. Neither the order
certificate nor the last-prism inverse alone supplies the moving-record
bridge or proves a 200-sample guarantee.

## 6. Reproduction

    python experiments/p2_theory_2026_09_28/U_three_prism_order.py

Report: experiments/results/p3_broad_2026_09_29/three_prism_order.json.
The script imports only the exact interval primitive from T's reproducer;
it derives its own symbolic optical identities. The fixed domain, all
three enclosing interval results and the coefficient-error budget are
saved. The theorem is restricted to R5; the wider native P=3 competitor
class remains outside this proof.
