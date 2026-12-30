> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/C_analyticity_tail.md)

# C. An explicit analytic strip from branch margins

2026-09-29. Theorem and proof. Applies to any finite number P of prisms,
in particular P = 2 and P = 3. No optical record is evaluated.

## 1. Hypotheses and exact recurrence

Require the strict transmitted forward branch on the **whole real torus**,
with exit-root square at least delta_t > 0 and outgoing vertical component
at least delta_v > 0, uniformly for every member of the declared class.
Take 0 < delta_t,delta_v <= 1. Use the native bounds

    |A_i| <= a = 31/100,  13/10 <= n_i <= b = 9/5,
    |sin beta| < 1,  |p + 6 tan beta| <= P0 = 8,
    0 <= D_i <= 200.

The source bound follows from |p| <= 5 and tan(25 degrees) < 1/2.
The rational wedge envelope contains sin(18 degrees).

On one axis let a_in be the incoming horizontal unit component, s the
face sine, and P_in the coordinate on the flat entry plane. Set

    w = sqrt(1-s^2), B = sqrt(n^2-a_in^2),
    q = a_in*w+B*s, R = sqrt(1-q^2),
    b_out = q*w-R*s, v = R*w+q*s, T = B*w-a_in*s.

Then the exact transfer of RAY_STATE_INVERSE.md section 1 is

    P_next = (B*R*P_in + 3*a_in*R)/(v*T) + D_i*b_out/v.       (C1)

Indeed q is the tangential component at the exit, R its positive normal
component, and T the incoming glass normal component. Thus the formula
there for M,H becomes M=BR/(vT), H=a_in R/(vT). It also agrees with
M=(1-m*t)/(1-m*tau), where m=s/w, t=b_out/v, tau=a_in/B.

Uniform real lower bounds, independent of i, are

    w >= w0 = 19/20, B >= B0 = 4/5,
    T >= T0 = B0*w0-a = 9/20,
    R >= R0 = sqrt(delta_t), v >= v0 = delta_v.               (C2)

The bounds on w and B follow by squaring. The bound on T follows by the
triangle inequality, since |a_in| <= 1. On the real branch |q|,|b_out|,
R,w <= 1 and B <= b. No extra positive-travel or aperture premise is used.

## 2. Explicit radius

All constants in this section are positive real expressions in the declared
margins. A constraint with zero denominator is omitted. Initialize L_a=0
and a list of radius caps containing 1. For i=1,...,P define

    L_w = (2a+1)/w0,
    L_B = 3 L_a/B0,
    L_q = 2 L_w + L_a + (b+1) + a L_B,
    L_R = 3 L_q/R0,
    L_b = 2 L_w + L_q + 2 + a L_R,
    L_v = 2 L_w + L_R + 2 + a L_q,
    L_T = (b+1)L_w + L_B + 2 + a L_a.                        (C3)

Append to the list

    1/L_a, 1/L_w, 1/L_B, 1/L_q, 1/L_R, 1/L_b,
    w0^2/[2(2a+1)], B0^2/(6 L_a), R0^2/(6 L_q),
    v0/(2 L_v), T0/(2 L_T).

Set L_a=L_b before the next iteration. Define r_star as **one half** the
minimum of this finite list, and

    sigma = log(1+r_star/a).                                (C4)

This is an explicit strictly positive number. Its size is not asserted to
be useful for the 200-sample problem.

### Lemma C1 (complex tube)

Replacing each real face sine s_i by s_i+e_i with |e_i|<=r_star preserves
a single holomorphic continuation of every square root and denominator
in (C1). At stage i the changes in a_in,w,B,q,R,b_out,v,T are bounded
by their respective L constants times r_star. Moreover

    |v_complex| >= v0/2, |T_complex| >= T0/2,
    |a_in_complex|, |R_complex|, |b_out_complex| <= 2,
    |B_complex| <= b+1.

Proof. If x>=c^2>0 and |e|<=c^2/2, the square root on the right half-plane
is analytic and

    |sqrt(x+e)-sqrt(x)| = |e|/|sqrt(x+e)+sqrt(x)| <= |e|/c.

For w its squared argument changes by at most (2a+1)r, for B by
3 L_a r, and for R by 3 L_q r, as long as r<=1 and the corresponding
input change is at most one. These are precisely the caps in (C3).
For q, expand the products about their real values:

    |Delta q| <= 2|Delta w| + |Delta a_in|
                 + (b+1)|Delta s| + a|Delta B|.

The expansions for b_out,v,T give the last three lines of (C3). The
unit caps justify each factor 2 or b+1 used in these inequalities.
The denominator caps and (C2) finish the induction. The extra factor
one half in r_star leaves an open neighborhood of the closed tube.
Principal square roots have positive real part there and agree on
overlaps, so the continuations patch into one holomorphic function. QED.

## 3. Strip norm and coefficients

For z=x+iy, either trigonometric function obeys

    |cos(z)-cos(x)| <= exp(|y|)-1,
    |sin(z)-sin(x)| <= exp(|y|)-1.

For example integrate its derivative along the vertical segment and use
|sin(x+it)|,|cos(x+it)| <= exp(|t|). Thus |Im gamma_i|<=sigma implies
|A_i cos(gamma_i)-A_i cos(Re gamma_i)|<=r_star, and likewise for sine.
Lemma C1 applies on the entire polystrip.

Define explicitly

    U_0=8,
    U_i = [8(b+1)/(v0*T0)] U_(i-1)
            + 48/(v0*T0) + 4 D_i,max/v0,
    M = 2 U_P,                                               (C5)

using D_i,max=15 for i<P and 200 for i=P. From (C1), each complex axis
has modulus at most U_P. Therefore Z=G_x+i G_y has modulus at most M.
This use of Z is a holomorphic linear combination of the two axis
functions, not complex conjugation of either function.

### Theorem C2 (explicit coefficient and tail bounds)

For all m in Z^P,

    |zeta_m| <= M exp(-sigma |m|_1).                         (C6)

Proof. In the Fourier integral move each contour to imaginary part
-sigma sign(m_i). Periodicity cancels the vertical sides; the exponential
factor has modulus exp(-sigma |m|_1). Apply (C5). The continuation exists
past the closed contours by the strict slack in Lemma C1. QED.

Put x=exp(-sigma), q=Kmax. For P=2 this gives exactly

    tau_2(q) = 4 M x^(q+1) [(q+1)-q x]/(1-x)^2.             (C7)

For P=3 the number of integer vectors on shell l>=1 is 4l^2+2, so

    tau_3(q) = M x^(q+1) {
       [4(q+1)^2+2]/(1-x)
       + 8(q+1)x/(1-x)^2 + 4x(1+x)/(1-x)^3 }.              (C8)

These follow by differentiating the geometric series. They bound both
the omitted absolute coefficient sum and the pointwise complex tail.
The first weighted sum needed by D is

    S_1 <= 2 P M x (1+x)^(P-1)/(1-x)^(P+1).               (C9)

It is x times the derivative of M[(1+x)/(1-x)]^P. In A one may take
S_A,S_g <= M{[(1+x)/(1-x)]^P-1} and the respective tails from (C7),(C8).
Using finite shell sums instead gives smaller S_A,S_g.

## 4. Scope

This supplies C's previously missing explicit constants. It applies
uniformly to a class whose whole-torus branch margins are declared.
Margins only at the measured timestamps do not imply its hypotheses.
The same estimates must hold for every competitor to which B/D are
applied. They cannot be inferred merely from a small record residual.

No numerical strip, native noise tolerance, or positive assembled
200-sample threshold is claimed. The deliberately conservative tube
may require an impractically large cutoff and record length.
