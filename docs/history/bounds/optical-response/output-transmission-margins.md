> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md)

# The scan itself bounds the later transmission margins

The following two necessary inequalities hold at every axis and sample of
every transmitted point in the original rational angular outer prior. All
eighteen physical coordinates remain unknown. Write Y for the exact screen
coordinate, and E2,E3 for the second and third prism's nonnegative scaled
exit roots, using `reduced_transfer_graph.py` notation. Then

    |Y| + C2 E2 >= 45,              C2 = 4063517/4032,
    (150+4M)E3 + 3|Y|E3 + |Y| >= 150,  M = 192535/512.       (1)

These are global consequences of the existing optical equations and native
priors. They add no transmission-margin assumption. In particular, if the
exact compatible model output obeys |Y|<=R, then

    E2 >= max(0,(45-R)/C2),
    E3 >= max(0,(150-R)/(150+3R+4M)).                         (2)

Both roots are uniformly positive whenever R<45. They need not be positive
under this argument for large outputs; the global inequalities still apply
and those critical branches remain. With R_i=sqrt(1+a_i^2)<=211/200 and
E_i=R_i*chi_i, the normalized tilted-exit roots satisfy
chi_i >= (200/211) times the corresponding bound in (2).

The constants concern the screen coordinates in the canonical model's
physical coordinate system. Arbitrarily recentering an observed pattern
does not preserve this theorem. For deterministic coordinatewise data error
eta, use R=|Y_observed|+eta. A per-axis RMS allowance must first be converted
to a valid coordinate allowance (sqrt(N) times RMS is sufficient). No
observation or physical state is instantiated in this derivation or its
controls. In particular, the scalar illustration R=20 is an abstract
amplitude premise, not a claim about an observed or attainable optical record.

## Source identities and imported uniform bounds

Use the prior-wide bounds and branch proofs from
`OPTICAL_MARGIN_SHARPENING_2026_09_27.md`, together with the independent
all-prism gain theorem in `UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md`.
Put g=11/8 and c=237/250. At each prism,

    B^2=n^2-x^2, C=B-t>=0, Q(u-x)=V C,
    D=Q B-V x>0, E=Q t-V u>=0,
    A=B E/(t D), Bg=A*x/B, T=u/t, u^2+t^2=1, t>0.

The actual face slope m=V/Q satisfies |m|<=1/3. The same native distance
d is in[50,200], gap in[2,15], source coordinates in[-5,5] and beam tangents
in[-1/2,1/2]. Every gain obeys 0<=A<=g. The incoming glass-slope bounds are
(3/8,9/10,6/5), and outgoing air-slope bounds are
(17/10,166/15,10000/27). Also t2>=9/100 and n<nu=1801/1000.

No exact decimal glass endpoint replaces the graph's stored-binary native
endpoint. These rational caps contain it. The theorem applies to the full
rational angular outer graph, so it also applies to the retained native
angular prior without inserting its separate tighter 18/25-degree constants.

## 1. Terminal criticality forces a large screen coordinate

The exact output is

    Y = d*T3 + A3*P,
    P = A2*A1*(source+6*beam) + 3*A2*Bg1 + 3*Bg2
        + gap*(A2*T1+T2) + 3*x3/B3.

Here x3 is the direction entering prism3, namely u2. The uniform bounds give

    |P| <= 8g^2 + 3g^2*(3/8) + 3g*(9/10)
            + 15*(g*(17/10)+166/15) + 3*(6/5)
         = 115521/512.

Since D3/B3=Q3-V3*x3/B3>=1-(1/3)(6/5)=3/5,
B3/D3<=5/3. Multiplying the output by t3 therefore gives

    d*|u3| <= |Y|*t3 + M*E3,       M=(5/3)*(115521/512).

The root relation E3=Q3*t3-V3*u3 gives t3<=|u3|/3+E3.
The unit direction gives 1<=|u3|+t3<=4|u3|/3+E3.
Set R=|Y|. If R<150 and E3<1, combining these inequalities with d>=50
yields

    (150-R)(1-E3) <= 4(R+M)E3,

which is the second inequality in (1). If R>=150 or E3>=1, that inequality
is automatically true. Thus it holds globally, without dividing by a root,
a wedge or the output. At E3=0 it reduces to |Y|>=150. Directly, critical
exit also gives A3=Bg3=0 and |T3|>=3, so |Y|=d*|T3|>=150.

## 2. A critical second prism cannot hide behind the third

Write U=|u2| and e=E2. First suppose e<=1/20. The same root equation gives
t2<=U/3+e. The Euclidean triangle inequality then gives

    1 <= sqrt(10)*U/3 + e,
    U >= c*(1-e),                  c=237/250<3/sqrt(10).

Since nu^2-[c*(19/20)]^2<(25/16)^2, the third glass root has B3<25/16.
Also U>c*(19/20)>1/2 and |u3-u2|<=|m3|*C3<1/2, because C3<3/2.
Thus u3 has the same sign sigma as u2. Define T=sigma*T3>0.
The tangential identity gives

    sigma*u3 - t3/3 >= U-B3/3 >= L0-c*e,
    f(T):=(T-1/3)/sqrt(1+T^2) >= L0-c*e,
    L0=c-25/48.

Two exact scalar comparisons complete the direction bound:

    f(9/10)=17/(3sqrt(181)) < L0,
    f'(T)=(1+T/3)/(1+T^2)^(3/2) > 2/5 on[0,9/10].

The first follows by squaring two positive sides; the second follows from
(181/100)^3<25/4. If T>=9/10 the following bound is immediate; otherwise
integrate f' from T to9/10. In either case,

    T >= 9/10-(5c/2)e > 0.                                  (3)

The exact output can also be grouped as

    Y=A3*A2*L + A3*(gap*T2+3*u2/B3)+d*T3,
    L=A1*(source+6*beam)+3*Bg1+gap*T1+3*u1/B2.

The middle term has sign sigma or is zero. The remaining nuisance term has

    |L|<=8g+3g*(3/8)+15*(17/10)+3*(9/10)=13039/320.

Using D2/B2>=1-(1/3)(9/10)=7/10 and t2>=9/100 gives
A2<=(1000/63)e. Therefore

    |Y| >= sigma*Y
         >= 50*[9/10-(5c/2)e] - g*(1000/63)*(13039/320)*e
         = 45-C2*e.

For e>=1/20, C2/20>45 and the same inequality is trivial from |Y|>=0.
This proves the first inequality in (1) globally. It neither presumes a
known sign for an observed coordinate nor drops the opposite branch.

## 3. Quadratic implementation and exact implications

`output_transmission_margins_2026_09_27.py` introduces W>=0,W^2=Y^2 for
each selected output port, then adds the linear second-exit inequality and
the quadratic terminal inequality in (1). All original equations, guards,
coordinates and native priors remain. This is a necessary lift; projection
preserves every original real solution and retains critical branches when
the output permits them. Construction does not shrink any physical prior.

The source checker reconstructs the complete original graph, verifies every
original optical equation/guard and all original bounds/priors, and permits
constraint-preserving extensions with tighter original-coordinate bounds.
The output metadata must match exactly. Replay reconstructs the extension;
claimed counters or self-consistent forged hashes cannot certify a changed
row. Absolute-value auxiliary bounds are local to the complete supplied cell,
so attachment to a broader hull is refused.

This interface is for the logical polynomial graph. Its W=0 boundary is
allowed by the closed root guard. The inherited floating diagnostic witness
routine rejects zero square-root operands and is not claimed as an evaluator
for this extension; no such numerical diagnostic is used here.

The implication (2) has short exact certificates. With 0<=W<=R,

    C2*E2+R-45 = [C2*E2+W-45]+(R-W),
    (150+3R+4M)*E3+R-150
      = [(150+4M)*E3+3W*E3+W-150]+(R-W)*(1+3E3).

Thus the margins are actual algebraic consequences of the model-output
constraints, not assumed margins added to obtain convergence. For a whole
record with a justified common R<45 they apply to both axes at every sample.
They can support Lipschitz bounds on that data-compatible class; the full
solver must still retain larger-output records where this gate supplies no
second-exit margin. No full18 inverse, physical existence, parameter accuracy
or runtime guarantee follows merely from these cuts.
