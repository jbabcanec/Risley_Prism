> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/AC_vector_layer_stripping.md)

# AC. A direct three-prism inverse for full vector Snell optics

2026-10-01. Exact algebraic reconstruction with controlled measurements.

This note changes both the optical model and the measurement protocol.
It uses three-dimensional vector Snell refraction, whereas the repository's
canonical model traces the two transverse axes independently. The protocol
uses two parallel observation planes and separately controllable rotors.
No code implementing the canonical forward model is changed. This is not
a theorem about its original 200-position, one-screen free-running record.

The main construction does not use optical Taylor coefficients. A single
rotating prism gives an exactly observable quadric. Five distinct states
automatically determine that quadric when the incoming ray is off axis;
four states suffice when their directly computed rank is four. One scalar
cubic determines the glass, wedge and
unknown incoming direction. Applying this inverse from the last prism
backward determines the full angular hardware. The same measurements then
give the distance, gap and source position by explicit linear formulas.

The guaranteed-rank version uses fifteen retained configurations and
thirty two-dimensional screen positions, or sixty scalar coordinates.
It requires a nonzero incoming transverse ray during each of the three
sweeps, including a nonzero source transverse ray for the first prism.
Twelve configurations and twenty-four screen positions suffice when the
three four-row ranks are checked directly.

## 1. Model and measurement contract

Represent an air ray by transverse direction a in R^2 and positive axial
component sqrt(1-|a|^2). The glass index is n>=13/10. A prism has a flat
entry plane, axial reference thickness 3 and an exit plane

    z=z_exit+m.x,                  m=tan(alpha)(cos gamma,sin gamma).

Assume 0<|alpha|<=18 degrees. The known source-to-first-entry distance is
6; the two inter-prism gaps equal one unknown g; the last-exit-reference
to-first-observation-plane distance is one unknown d. The source position
p in R^2 and source air direction a0 in R^2 are unknown. All encountered
rays lie on the strictly transmitted forward branch, with nonzero plane
intersection denominators.

The two observation planes are parallel, normal to the common optical
axis, and share a calibrated transverse coordinate system. Their known
separation is H>0. At each retained rotor configuration they measure X
and X_plus in R^2. Hence the outgoing air direction is known exactly from

    tau=(X_plus-X)/H,
    v=1/sqrt(1+|tau|^2),             b=v tau.               (AC1)

The reconstruction first assumes exact positions. Section 7 states the
separate finite-precision obligations. The physical actuator order is
known. Each rotor can be held fixed while another rotates. No flat-wedge
state, phase encoder, calibrated incident beam, nominal glass, nominal
wedge, or known gap/distance is assumed.

## 2. The exact one-prism quadric

Fix an unknown incoming air direction a while one prism rotates. Put

    B=sqrt(n^2-|a|^2),           v=sqrt(1-|b|^2)>0.

Tangential momentum continuity at the exit plane gives

    b-a=(B-v)m.                                         (AC2)

On the physical branch B-v>0. The wedge magnitude is constant, so with
t=|tan(alpha)|>0,

    |b-a|^2=t^2(B-v)^2.                                 (AC3)

Using |b|^2=1-v^2, this becomes

    2a.b-2t^2 Bv+(1+t^2)v^2-(1+|a|^2-t^2 B^2)=0.        (AC4)

Thus every outgoing direction lies on one quadric with the five features

    (b_x,b_y,v,v^2,1).

Collect at least four outgoing directions and form the matrix D whose
rows are these five features. Impose the directly checkable condition

    rank(D)=4.                                          (AC5)

Its one-dimensional nullspace contains (AC4). The v^2 coefficient is
strictly positive, so normalize it to one and write the recovered relation

    c1 b_x+c2 b_y+c3 v+v^2+c5=0.                         (AC6)

This relation is obtained by linear algebra on observed directions.
With four rows, its coefficients can equivalently be written as signed
four-by-four minors followed by one division. Additional rows check the
same relation. A constant-incidence on-axis ring does not satisfy (AC5);
the theorem declares this observable rank condition rather than assuming
that every rotating ring determines its glass.

**Lemma AC0 (five states give rank automatically).** If a!=0, any five
distinct physical face orientations produce a matrix D of rank four.

**Proof.** Equation (AC2) recovers m uniquely from b, so distinct faces
give distinct outgoing directions. Rotate the transverse coordinates so
a=(a_x,0), with a_x!=0. The physical quadric then writes b_x=p2(v), where
p2 is a quadratic polynomial with nonzero leading coefficient. If D had
rank less than four, it would have a second independent null relation.
Subtract a multiple of the physical relation to eliminate its v^2 term.
This gives a nonzero affine plane containing all five outgoing directions.

If the plane has a nonzero b_y coefficient, it expresses b_y=q2(v) for
another polynomial of degree at most two. Unit length gives

    p2(v)^2+q2(v)^2+v^2-1=0.

This is a nonzero quartic: its leading coefficient is the sum of squares
of the quadratic coefficients, and the first is nonzero. It has at most
four real roots, and the two polynomial expressions assign at most one
outgoing direction to each root. If the plane's b_y coefficient is zero
but its b_x coefficient is nonzero, it and b_x=p2(v) allow at most two
values of v, each giving at most two b_y values on the unit sphere. If
both transverse coefficients vanish, there is at most one value of v
and at most two directions. A nonzero constant-only relation has no
solutions. All cases contradict five distinct directions. The physical
quadric already bounds rank by four, so it equals four. QED.

For a nonzero constant rotor speed |N|<=3.5 Hz, five consecutive states
at spacing 1/20 second have distinct face orientations: the whole span
is .2 second and covers less than one turn. No knowledge of the starting
orientation is needed. This is an exact rank theorem; a lower singular
value for noisy measurements is a separate quantitative requirement.

## 3. One cubic recovers all angular hardware of that prism

Put z=cos^2(alpha). Since |alpha|<=18 degrees,

    9/10 < cos^2(18 degrees) <= z < 1.

Comparing (AC4) and (AC6) gives

    a=(c1,c2)/(2z),             B=-c3/[2(1-z)],
    c5=psi(z):=-z-(c1^2+c2^2)/(4z)+c3^2/[4(1-z)].        (AC7)

The last equation is precisely the scalar cubic

    4z^3+(4c5-4)z^2+(c1^2+c2^2+c3^2-4c5)z
                                      -(c1^2+c2^2)=0.     (AC8)

After recovering its admissible root, restore

    n=sqrt(B^2+|a|^2),       |alpha|=acos(sqrt(z)),
    m_j=(b_j-a)/(B-v_j).                                 (AC9)

The vectors m_j give the actual face orientations in the laboratory
frame. They determine a signed wedge and rotor phase only after choosing
the usual sign/phase convention: (alpha,gamma) and (-alpha,gamma+pi)
describe the same plane. A given phase sector of width less than pi
selects the sign when the reference state belongs to that sector.

**Theorem AC1 (global one-prism angular inverse).** For compatible
direction data satisfying (AC5), with n>=13/10, |a|<1 and
0<|alpha|<=18 degrees, (AC8) has exactly one admissible root. Equations
(AC7)--(AC9) uniquely recover the incoming direction, glass, wedge
magnitude and all retained physical face orientations. Every restored
state must retain the transmitted-branch and prior checks.

**Proof.** Compatibility supplies one root. Let z0 be an admissible root
and write a(z), B(z) for (AC7). Since B(z0)>0, c3<0. For z>=z0, B(z)
increases and |a(z)| decreases. Direct differentiation gives

    psi'(z)=|a(z)|^2+B(z)^2-1=n(z)^2-1,
    (n(z)^2)'=2[B(z)^2/(1-z)-|a(z)|^2/z].                (AC10)

At z0, n^2>=169/100 and |a|^2<1, hence B^2>69/100.
Using z>9/10, the second derivative identity remains bounded below for
all z>=z0 by

    2[(69/100)/(1/10)-1/(9/10)]=521/45>0.

Consequently psi'(z)>=69/100 after that root. It cannot take the value
c5 at any larger root. If there were two admissible roots, applying this
argument to the smaller would give a contradiction. The coefficients
are uniquely determined by rank four, and (AC7)--(AC9) then uniquely
determine all the stated quantities. QED.

The cubic need not be solved by an unstable expanded radical formula.
Isolate its real roots and retain the unique root satisfying the physical
conditions. The proof supplies the uniform slope 69/100 at and to the
right of the admissible root. It does not claim that every root of the
cubic is physical.

For comparison, if a is already known, no cubic is needed. For two states
with r_j=|b_j-a| and r1!=r2, (AC3) gives directly

    t=(r1-r2)/(v2-v1),
    B=(r1 v2-r2 v1)/(r1-r2),       n=sqrt(B^2+|a|^2).     (AC11)

Here t>0 on compatible data. This is the exact straight-line relation
r=t(B-v), not an approximation to it.

## 4. Reverse the known last prism and repeat

Once n and m are known, an outgoing unit air vector k_out=(b,v) can be
refracted backward through the prism without iteration. Define the unit
normal directed toward the outgoing medium by

    N=(-m,1)/sqrt(1+|m|^2),     R=k_out.N>0,
    T=sqrt(R^2+n^2-1),
    k_glass=k_out+(T-R)N.                               (AC12)

The transverse component of k_glass is the incoming air transverse
direction a: tangential momentum is unchanged at the flat entry face.
Its positive air axial component is sqrt(1-|a|^2). The internal momentum
has length n because |k_glass|^2=1+T^2-R^2=n^2. These formulas use the
physical positive-root branch.

The angular calibration consists of three stages:

1. Hold prisms 1 and 2 at arbitrary fixed orientations. Rotate prism 3
   through four states satisfying (AC5). Theorem AC1 recovers n3,
   |alpha3|, its four face vectors, and the unknown ray entering it.
   Hold prism 3 at one of those recovered orientations.
2. Keep prism 1 fixed and rotate prism 2 through four states. Apply
   (AC12) through the now-known, fixed prism 3 to every outgoing measured
   direction. The resulting four directions are the outputs of prism 2.
   Require rank four for those rows and apply Theorem AC1. Hold prism 2
   at one of its recovered orientations.
3. Rotate prism 1 through four states while prisms 2 and 3 remain fixed
   at their known orientations. Undo those two prisms using (AC12).
   Rank four and Theorem AC1 recover n1, |alpha1|, its orientations and
   the unknown source direction a0.

The rotors being held fixed are not assumed flat. Rotation cannot make
a physical three-dimensional wedge into a plate. The method instead
removes each calibrated downstream prism by its exact inverse.

This uses twelve retained configurations and twenty-four screen positions
under the directly checked four-row ranks, or fifteen configurations and
thirty screen positions under Lemma AC0 when the incoming direction during
each sweep is nonzero. Every configuration supplies a pair of
two-dimensional positions. The required rank conditions
involve only measured or already recovered directions; they are not
truth-initialization assumptions.

## 5. The same data determine distance, gap and source position

For one prism let P be its transverse position at the flat entry plane.
The exact position at the next flat reference plane, an axial distance
G after the exit reference plane, is

    X=M(P+3a/B)+G tau,         tau=b/v,
    M=(I-b m^T/v)(I-a m^T/B)^(-1).                       (AC13)

This follows by solving the line/exit-plane intersection, followed by
free propagation. Both two-by-two matrices are invertible on the strict
branch; their determinant ratio is

    det M=[1-m.b/v]/[1-m.a/B]>0.

During a sweep of one prism, P and a are fixed. Set

    U_j=M_j^(-1)X_j,        V_j=M_j^(-1)tau_j,
    Q=P+3a/B.

Equation (AC13) becomes the observable affine line relation

    U_j=Q+G V_j.                                        (AC14)

For any pair with V_j!=V_l, recover

    G=((U_j-U_l).(V_j-V_l))/|V_j-V_l|^2,
    Q=U_j-G V_j,                  P=Q-3a/B.              (AC15)

The remaining states check exactly the same G and Q.

**Lemma AC2.** The angular rank condition (AC5) guarantees that at least
two V_j differ. No further geometry-rank hypothesis is needed.

**Proof.** Suppose all V_j equal c. Multiplying M_j c=tau_j by the
matrices in (AC13) and rearranging gives

    b_j=c v_j+(a/B-c)(m_j.b_j).                          (AC16)

If d_vec=a/B-c is nonzero, choose a nonzero transverse e perpendicular
to it. Then e.b_j-(e.c)v_j=0 for every j. This is a nonzero null vector
of D with zero v^2 and constant coefficients. It is linearly independent
of the physical quadric, whose v^2 coefficient is one. Hence rank(D)<=3,
contradicting (AC5). If d_vec=0, (AC16) gives b_j=c v_j. Unit norm and
v_j>0 then make every direction identical, again contradicting (AC5).
QED.

Apply (AC15) to the last-prism sweep, with X_j the first observation
plane positions. This recovers d and the entry position of prism 3.
For every middle-prism state, undo the known last-prism position map:

    P3=M3^(-1)(X-d tau3)-3a2/B3.                        (AC17)

The a2, B3 and M3 here vary with the state and are calculated from its
already recovered directions. These P3 are the next-plane positions
in (AC13) for prism 2. Formula (AC15) now recovers the common gap g and
the entry position of prism 2. Lemma AC2 again supplies a usable pair.

For each first-prism state, undo prism 3 using d and prism 2 using g.
Then undo the first-prism position transfer using g. The resulting P1
is constant, and the source position is

    p=P1-6a0/sqrt(1-|a0|^2).                             (AC18)

Thus the twelve shape coordinates are recovered: three glasses, three
wedge magnitudes with their orientation convention, two beam-direction
coordinates, two source-position coordinates, the common gap and d.

## 6. Speeds, phases and the complete controlled inverse

Let a rotor move at one constant speed during its calibration sweep,
with retained timestamps t_j. Its reconstructed complex tilt vector is

    m_x(t)+i m_y(t)=tan(alpha) exp(i(gamma0+omega t)).

For two times separated by h, their ratio is exp(i omega h). If the
declared speed range obeys |omega|h<pi, then

    omega=Arg(m(t+h)/m(t))/h.                            (AC19)

For |N|<=3.5 Hz, h=1/20 second satisfies this alias-free condition.
The physical face orientation at the chosen reference time is already
known. Convert to gamma0 under the declared sign/phase convention.

After the third stage, all three held orientations are known. A common
release time can therefore be used as a phase origin. If each actuator
resumes its calibrated constant speed, its speed and initial face vector
are both known. Calibration of a new release must not be described as
recovery of an earlier, untracked pre-calibration phase origin.

**Theorem AC3 (three-prism controlled inverse).** Assume the exact
full-vector model, paired screen measurements, known physical actuator
order, ideal held orientations, strict physical branches, and rank four
at each of the three angular stages above. Then all twelve shape
coordinates are recovered uniquely, up to the explicit wedge-sign/phase
convention, by linear algebra, three scalar cubic inversions, square
roots and the formulas (AC12)--(AC18). No multivariate nonlinear search
or initial estimate of the unknown hardware is used. Under the constant
speed and phase-origin conditions of this section, (AC19) also recovers
the three speeds and three initial face orientations.

In particular, five distinct states at each stage guarantee the angular
rank assumptions whenever that stage's incoming transverse direction is
nonzero. This gives a fifteen-configuration exact inverse under those
explicit physical conditions.

**Proof.** Apply Theorem AC1 and the unique physical reverse refraction
successively to prisms 3, 2 and 1. Lemma AC2 and (AC15) recover d and g
from those same sweeps. Invert the remaining position maps to obtain p.
Equation (AC19) recovers the dynamical coordinates on its declared
alias-free branch. Every step is unique on compatible data. QED.

Unknown actuator order is a different problem. Enumerating six orders
produces a finite list of candidates and their consistency checks, but
the four-point quadric argument alone does not prove that only one order
survives. The theorem above retains known physical order explicitly.

## 7. Finite precision and what this result does not claim

All input precision is attached to actual paired screen positions.
For per-axis screen errors bounded by eta, the tangent error in (AC1)
is bounded coordinatewise by 2 eta/H. The map
tau -> (tau,1)/sqrt(1+|tau|^2) has Euclidean operator norm at most one,
so the outgoing unit-vector error is at most 2sqrt(2) eta/H.

The subsequent inverse has explicit, measurable conditioning quantities:
the four-row linear-system inverse or smallest singular value in (AC5),
the distance from z to 1, the positive Snell branch margins, and
|V_j-V_l| in (AC15). Intervals on observed directions can enclose the
quadric coefficients, the admissible cubic root and every later algebraic
step. The source of each error remains the given screen allowance.

No numerical theorem asserting native .001 accuracy at eta=1e-8 over a
whole hardware box is proved here. In particular, rank four without a
quantitative conditioning bound is not such a guarantee. The structural
inverse is global on compatible data satisfying the declared rank and
branch conditions; its finite-precision reach remains to be quantified.
The protocol supplies additional controlled information and uses a
different optical model from the original blind scan.

## 8. A related triangular interaction identity

The full-vector model has an additional algebraic structure useful for
future free-running analysis. Let w_i=A_i exp(i gamma_i) be the complex
transverse sine vector of prism i, and let h_i=n_i-1. Simultaneously scale
the incoming transverse direction a0 and all w_i by a formal parameter
epsilon. The one-prism transverse Snell map has the exact Taylor jet

    b=a+h w+h |a+n w|^2 w/(2n)+O(epsilon^5).              (AC20)

To obtain this jet directly from (AC2), expand
B=n-|a|^2/(2n)+O(epsilon^4),
v=1-|a+h w|^2/2+O(epsilon^4), and
m=w+|w|^2 w/2+O(epsilon^5).
The cubic coefficient multiplying w is
[h|w|^2+|a+h w|^2-|a|^2/n]/2=h|a+n w|^2/(2n).

The first-order output is a0+sum_i L_i exp(i gamma_i), where
L_i=h_i A_i when phases are incorporated in gamma_i. With phases instead
included in complex L_i, the cubic coefficient C_(2ei-ej) satisfies

    C_(2ei-ej)=L_i^2 conjugate(L_j)/(2h_i),  j<i,
    C_(2ei-ej)=0,                              i<j.       (AC21)

The directed nonzero pattern encodes physical order. A nonzero source
direction acts as a static reference, giving

    C_(2ei)=L_i^2 conjugate(a0)/(2h_i).                   (AC22)

Thus, at this jet-input level, any nonzero upstream reference gives the
explicit material readout

    n_i=1+L_i^2 conjugate(L_j)/(2C_(2ei-ej)),

or the analogous formula using (AC22). The ratio is real and positive
on compatible data. Wedge amplitude and phase then follow from L_i/h_i.

These are coefficients of the simultaneous small-amplitude jet, not
asserted to be the exact Fourier coefficients at a fixed finite wedge
size. Higher optical orders also contribute to those Fourier modes.
This appendix is not used to justify the exact quadric/layer-stripping
inverse in sections 2--6.

## 9. Reproduction

    python experiments/p2_theory_2026_09_28/AC_vector_layer_stripping.py

The checker verifies the quadric reduction, the scalar cubic and its
derivative identities, backward vector Snell normalization, the position
transfer determinant, and all nine cubic interaction/reference identities.
It uses symbolic algebra and rational comparisons only. No optical
trajectory, archived recovery record or solver fit is generated.

Report: `experiments/results/p3_vector_2026_10_01/vector_layer_stripping.json`.
