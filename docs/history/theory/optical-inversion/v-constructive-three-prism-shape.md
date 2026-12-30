> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/V_constructive_three_prism_shape.md)

# V. Constructive three-prism shape separation with ordinary constants

2026-09-30. This composes the new whole-range order theorem U and
scale-invariant inverse T with the explicit angular/geometry formulas F.
It removes the generic algebraic-height estimate from the twelve-unknown
shape step on R5. All assertions concern the exact optical model and
deterministically bounded errors. The supporting rational computation
passes; this is not a Lean formalization.

Alternative algebraic shape inverse, 2026-09-30:
[Y_global_quartic_shape.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Y_global_quartic_shape.md) replaces the
interpolation cascade below by 30 coupled coefficients through order four
and two globally convergent three-variable inversions on the same R5
family. Its input is a finite jet, not the response-value design used here.
No improved 200-sample or raw-noise guarantee follows without a new readout
theorem. The quantitative value-noise result below retains its own scope.

The result concerns both truth AND competitor in the broad R5 product
family: unknown indices in [1.3,1.4], beam sines in [-.02,.02], beam
positions in [-1,1], g in [2,15], d in [50,200], and signed wedge angles
through 18 degrees. There is no nominal hardware or supplied local box.
The truth needs a stated nonzero wedge floor; competitors do not.

## 1. A concrete finite theorem

Write C_N(h)={h cos(k*pi/N): k=0,...,N}. Form a fixed normalized-state
design D by taking the union of:

1. For each of the three unordered rotor pairs, the tensor square
   C_64(1/100) x C_64(1/100), with the third tilt zero.
2. For each of the six ordered pairs (i,j), the rectangle
   u_i in C_32(1/200), u_j in C_112(1), with the remaining tilt zero.

There are at most

    3*65^2+6*33*113 = 35049                              (V1)

states before merging duplicates. The design is invariant under every
rotor-label permutation. Evaluate both normalized axis responses there.
These are exact mathematical tilt states, not independently commanded
timestamp samples; node uncertainty must be included in the value error.

**Theorem V1.** Suppose h,h' are two R5 shapes, a fixed matching of their
rotor labels is given, and the truth satisfies |A_i|>=.1 for all three
wedges. If the two normalized responses differ by at most 10^(-45) in
each axis at each state of D, after that matching, then their physical
orders agree and

    max error in (ax1_deg,ax2_deg,ax3_deg,n1,n2,n3,
                  d,g,beta_x_deg,beta_y_deg,p_x,p_y)
       < .000573 < .001.                                (V2)

The concrete wedge floor .1 means magnitudes from approximately 5.739
degrees through 18 degrees, with either sign; all other ranges above
remain independently broad. Section 6 gives the same constructive method
for every positive wedge floor, including arbitrarily smaller wedges, by
changing the finite degrees and allowance. No uniform positive allowance
is asserted as the wedge floor tends to zero.

The 10^(-45) condition is a sufficient normalized-response discrepancy,
NOT an instrumental-noise guarantee for the original moving scan. The
number 35049 is likewise a normalized design bound, NOT a raw sample
count. This is a quantitative replacement for the earlier generic
algebraic bound at the shape step, not a practical 200-sample conclusion.

Follow-up: W_two_window_record.md now supplies a complete explicit
moving-record assembly for R5 using two tapered windows and linear
speed/phase confinement. Its sufficient record and noise constants remain
impractical. X_short_record_obstruction.md proves that K=200 with allowance
1e-6 cannot yield .001 accuracy on that unchanged class, even for fast,
active, rationally independent rotors satisfying W's speed guard.

## 2. Exact finite coefficient budgets

Here is the interpolation estimate used throughout. For an analytic
function bounded by M on a Bernstein ellipse of parameter rho over
[-h,h], the difference of two such functions has Chebyshev coefficients
bounded by 4M rho^(-k). Define exact rational quantities

    M_j(rho)=sum_(k>=0) k^j rho^(-k),
    R_j(N,rho)=sum_(k>N) k^j rho^(-k).

Use k^0=1 even at k=0. For pairwise value error epsilon at C_N(h),
the pairwise error in the Taylor coefficient of degree j is bounded by

    B_j(N,rho,h,M,epsilon)
      = [2epsilon sum_(k=0)^N k^j
           +4M(R_j+N^j R_0)]/(j! h^j).                  (V3)

This is T14 with a general ellipse and scale. It follows by DCT bounds,
exact Chebyshev aliasing and |[x^j]T_k|<=k^j/j!. The sums are rational
when rho is integer, by differentiating the geometric series.

For a two-variable response bounded by M on a product of these ellipses,
the corresponding error for coefficient (j,k) is

    B_jk = {4epsilon [sum_(m=0)^N m^j][sum_(n=0)^N n^k]
       +8M[R_j M_k+(M_j-R_j)R_k
                   +N^(j+k)(2R_0 M_0-R_0^2)]}
                   /(j! k! h^(j+k)).                    (V4)

Indeed the bivariate Chebyshev coefficients of the difference are at most
8M rho^(-m-n). The first tail expression sums m^j n^k outside the degree
square. The second bounds the aliased coefficients with folded indices
at most N. This counts the union once, including its corner, and applies
also when j or k is zero. The DCT contribution has coefficient bound
4epsilon. All estimates are deterministic.

## 3. Physical order and the last prism

For order, S's Section 3 complex majorants imply a normalized polydisk
|u_i|<=1/20 with |X|<800 about the flat state. Its proof only uses a
sine-tilt perturbation bound 31/1900; our perturbations are <=.31/20,
strictly smaller. Thus V4 applies with N=64, rho=3, h=.01, M=800.
The ellipse semiaxis is 1/60<1/20. For the seven coefficients used by U,

    E_order <3.681*10^(-16)
       <65000(.1)^8/(48*50^5)=4.333...*10^(-14).          (V5)

U therefore fixes every pair's physical order and identifies the last
rotor. Its invariant separates all changed wrong-order hardware in R5,
including zero-wedge competitors; no prior candidate ordering is assumed.

Now hold either upstream rotor at u in C_32(1/200), and the other at
zero. Its last-prism slice has the 113 values C_112(1) in the design.
The next lemma verifies T's rectangle at every such upstream state.

**Lemma V2 (uniform entering state).** For either choice of active
upstream rotor and every real |u|<=.005, the state entering the last
prism satisfies T4 on all of R5, with

    |T_in|<.0207, |Q3|<1.896, |r3|<.061,
    .3<=F3<.401.                                        (V6)

Proof. The active sine tilt has modulus <=.00155 and its face tangent
has modulus <.001551. Use the same implicit sine equation as T13 on
|b|<=.021. Its square root exceeds .9997 and the glass term differs
from it by less than .401. Hence |b|<.02+.001551(.401)<.020623,
and |T_in|<.0207. The contraction derivative is less than
.001551(.021)/.9997<1, so the physical branch is selected. Flat plates
preserve direction. Internal tangents have modulus <.017 and the active
propagation factor has modulus <1.00006. Starting at |P0|<1.121, two
applications of

    P_next <=1.00006(P+.051)+15(.0207)

give |P2|+.051<1.896. This proves the Q3 and r3 bounds. The F3 bound
follows by squaring with n3<=1.4. The reproducer checks the numerical
inequalities exactly. QED.

T3 now supplies the last-slice ellipse rho=3 and bound M=150 at EVERY
upstream node. Set

    E_last=max_(j in {0,1,2,3,5}) B_j(112,3,1,150,10^(-45)),
    delta=23000 E_last/(.9*.1)^5.                        (V7)

The exact calculation gives

    E_last <5.631*10^(-36), delta<2.194*10^(-26).

T10's smallness condition holds. The two last-prism specifications have
the same nonzero wedge sign; their A3,n3,d, incident ray and Q3 differ
within T11/T12's bounds. In particular the errors in T_in, n3 and Q3
are each <=delta. This step applies pointwise at every upstream node,
without treating its entering direction or position as known.

Let P2=Q3-3tau3 be the last-entry position and h_out=arctan(T_in) its
entering angle in radians. The fixed-glass tangent formula gives

    |Delta h_out|<=delta, |Delta P2|<=4delta.              (V8)

For the second inequality, the sum of the absolute T and n derivatives
of tau=T/sqrt(n^2+(n^2-1)T^2) is less than one throughout the real
physical n,T rectangle; the rational majorants are checked in the script.

## 4. Read both upstream wedges and glasses

When the other upstream rotor is flat, h_out(u) is exactly the outgoing
angular response of the active upstream prism. Flat plates preserve
direction, irrespective of glass index, position or order. Thus the same
construction supplies the two single-prism angular responses.

**Lemma V3 (upstream analyticity).** For a single active upstream rotor,
both h_out(u) and P2(u) extend holomorphically to |u|<=1/20 and have
modulus <10 there, uniformly on R5.

Proof. Here |s|<=.0155 and |m|<.016. T13 maps |b|<=.04 strictly into
itself: its modulus is less than .02+.016(.4+.04^2/(1+.999))<.04,
and its derivative is less than .016(.04)/.999<1/2. Hence |t|<.041,
and flat-plate internal tangents after the active prism have modulus
<.031. The active propagation factor is bounded by 1.001; its incoming
direction is the unchanged real source direction. Starting at 1.121,
two iterations of

    P_next <=1.001(P+.093)+15(.041)

remain below 3. Also |arcsin b|<=.04/sqrt(1-.04^2)<1. All branches and
denominators retain strict margins, as in T3. Taking the common bound
10 is conservative. QED.

The ellipse of parameter 10 over [-.005,.005] has semiaxis .02525<.05.
Use Lemma V3, V8 and the interpolation formula (V3) with degree 32 to define

    e1=B_1(32,10,.005,10,delta),
    e3=B_3(32,10,.005,10,delta),
    eP0=B_0(32,10,.005,10,4delta),
    eP1=B_1(32,10,.005,10,4delta), eT=delta.               (V9)

Here e1,e3 bound the two first/third ANGULAR coefficients; eP0,eP1
bound the last-entry POSITION coefficients. These quantities have
different physical meanings and are not interchangeable.

F1--F3 give, for each upstream prism, with T the source tangent,

    H=1+3T^2, R=6c3/c1^3,
    F=[3H+sqrt(9H^2+4(R-H)(1+2H))]/[2(R-H)],
    A=c1/F, n=sqrt(1+F(F+2)/(1+T^2)).                    (V10)

This includes normal incidence. Since |c1_true|>=.3a0 and e1<=a0/20,
the competitor's c1 has the same sign and
|A'|>=a0(.3-.05)/.401>a0/2. This supplies the competitors' wedge
floors needed in F4; they were not assumed at the start.

For a fully explicit error calculation put

    Amin=a0/2, Amax=.31, Fmin=.3, Fmax=.401, Tmax=.021,
    nmin=1.3, nmax=1.4, cmin=Amin Fmin, C1=Amax Fmax,
    C3=Amax^3 Fmax[1+(Fmax+1)(Fmax+2)(1+3Tmax^2)]/6.

Then apply the already proved formulas F4:

    eR=6e3/cmin^3+18C3 e1/cmin^4,
    eH=6Tmax eT,
    eF=Fmax^2[eR+(1+3/Fmin+2/Fmin^2)eH]/3,
    eA=e1/Fmin+C1 eF/Fmin^2,
    en=(Fmax+1)eF/nmin+Tmax Fmax(Fmax+2)eT/nmin.            (V11)

These bounds hold for both upstream prisms on both axes. In degrees,
the wedge error is less than 64eA.

## 5. Geometry, source, and the resulting bounds

Use the middle rotor's slice, with the first rotor flat. After its exit,

    P2(u)=lambda2(u)Q2+g t2(u),
    Q2=p+(6+g)T+3tau1+3tau2.

If P0,P1 denote its constant and first coefficients, F3's positive
denominator is

    D2=(1+T^2)F2-T(tau2-T)>=.3,
    g=[P1/A2-P0(tau2-T)]/D2,
    p=P0-(6+2g)T-3tau1-3tau2.                            (V12)

Notice the TWO gaps in the final p formula. The single-upstream-prism
P=2 source formula cannot be copied unchanged into this P=3 geometry.
The common g recovered on each axis must agree for exact physical data.

For explicit errors, set tau_max=.017, P0_max=10 and P1_max=200.
The latter two follow from V3 and Cauchy's estimate at radius 1/20.
With gmax=15, use

    etau=(nmax^2/nmin^3)eT
             +[nmax Tmax(1+Tmax^2)/nmin^3]en,
    eD=(1+Tmax^2)eF+[2Tmax(Fmax+1)+tau_max]eT+Tmax etau,
    eU=eP1/Amin+P1_max eA/Amin^2
             +(tau_max+Tmax)eP0+P0_max(etau+eT),
    eg=(eU+gmax eD)/Fmin,
    ep=eP0+2Tmax eg+(6+2gmax)eT+6etau.                   (V13)

The last expression retains the errors of BOTH upstream plate tangents.
V11--V13 and T's last-prism bounds yield:

| Recovered quantity | Sufficient pairwise bound |
| --- | ---: |
| Each upstream wedge, degrees | 1.374e-7 |
| Each upstream glass index | 1.675e-9 |
| Common gap | .000573 |
| Each source position | .00002404 |
| Last-prism native coordinates and entering ray | 2.194e-26 |
| Each source beam angle, degrees | 60 delta |

Every displayed bound is rounded upward. The exact fractions, not the
displayed decimals, are compared with .001 in the reproducer. This proves
V1. The dominant loss in this particular bound is gap propagation through
the upstream angular readout; it is a sufficient bound, not an estimate
of typical errors or a lower limit on required precision.

## 6. Every positive wedge scale, and what remains

The construction extends to every 0<a0<=.31 and target t>0. Keep the
same state radii .01, .005 and 1. Increase the three interpolation degrees
as needed, and decrease the value allowance. The rational budget checks
are

    E_order <65000 a0^8/(48*50^5),
    E_last <=a0^3/1000,
    e1<=a0/20,
    max(delta,60delta,64eA,en,eg,ep)<t.                   (V14)

These checks give a terminating explicit search: take all degrees equal
to an increasing even N and epsilon=3^(-4N). The tails decay as 3^(-N)
or 10^(-N), whereas every differentiation noise gain grows only as a
fixed polynomial in N. With a0 fixed, V7--V13 are linear combinations
with finite coefficients depending on a0. Thus all four checks eventually
hold. Each trial is exact rational arithmetic; no generic polynomial
minimum, multivariate elimination bound or numerical optimizer is needed
to establish a sufficient design and allowance.

This is a global separation theorem between physical models. A complete
deterministic estimator can select any R5 model whose finite-design
residual fits the certified allowance. For example, if observations have
componentwise error <=epsilon/4, a candidate with residual <=epsilon/2
has pairwise discrepancy <=3epsilon/4 and the theorem applies. A dense
rational enumeration with certified forward evaluation terminates because
an arbitrarily close interior R5 approximation of the truth exists and
leaves strict residual slack. This establishes constructive existence,
not a useful runtime for exhaustive search. T8 and V10--V12 give more
structured inverse steps, but this note does not certify a particular
floating-point noisy implementation of their complete composition.

What this closes: a finite, quantitative inverse for all twelve normalized
shape coordinates and physical order across R5, with ordinary computable
error budgets and no nominal hardware. R's earlier theorem already gives
an enormous finite-record route; V greatly improves a specific internal
step when both truth and competitors lie in R5.

What this does not close: a useful bound on the original scan length,
speed/phase matching and its noise amplification, a practical 200-sample
guarantee, competitors outside R5, or a Lean formalization of these new
continuum proofs. Replacing R's entire C_b shape constant by V's without
also restricting competitors to R5 would be invalid. The 10^(-45)
normalized-value allowance must not be reported as original sensor noise.

## 7. Reproduction

    python experiments/p2_theory_2026_09_28/T_scale_invariant_inverse.py
    python experiments/p2_theory_2026_09_28/U_three_prism_order.py
    python experiments/p2_theory_2026_09_28/V_constructive_shape_budget.py

The last command writes
experiments/results/p3_broad_2026_09_29/constructive_shape_budget.json.
It checks the entering-state and analytic majorants, exact interpolation
sums, every propagated bound and the final target. The prerequisite
computer-assisted continuum proofs are T and U; the angular formulas
and their error proof are F. None of these commands invokes a physical
recovery optimizer or uses archived success counts as evidence of proof.
