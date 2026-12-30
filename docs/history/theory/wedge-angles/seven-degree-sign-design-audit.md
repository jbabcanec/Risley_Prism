> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_SIGN_DESIGN_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the seven-degree finite sign-design inverse

September 27, 2026. This audit concerns the new conditional theorem in
`SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md`, its analytic rotor families and
deterministic error bounds. No optical model is imported or evaluated by
the independent control. Its sign calculations use integer multiples of pi,
quadrant reductions and exact rational inequalities, with no numerical
trigonometric evaluation. Frozen v1–v10 remain unchanged.

## Endpoint theorem and its assumptions

The endpoint argument is sound for the actual seven-degree model. Fix the
three glasses, distance, gap, two beam angles and all six rotor coordinates,
in the same physical prism order. These thirteen coordinates are supplied.
The unknown inner coordinates are the three signed wedges and two independent
source positions. Uniform scalar constants hold for every retained outer
fiber, but two compared endpoints must belong to the **same** fiber.

Set A_j=sin(ax_j). The segment between two inner points is contained in the
convex native domain in(A,pX,pY). At each row its effective sines are
s_j=A_j*u_kj, with fixed rotor components. The source is allowed to vary
along the segment. The fundamental theorem of calculus therefore gives

    DeltaF_k/d=Gbar_k[Delta p/d+sum_j u_kj*Delta A_j*rbar_kj],

where Gbar is the positive integrated source gain and rbar is the ratio
F_sj/(dG) averaged using those same G weights. The v10 scalar proofs imply
Gbar>3/8 and rbar_j>1/50 without assuming the source stayed fixed during
the integration. Replacing G-weighted averages by independently unrelated
row factors would not be the same identity.

Choose one orthant matching every nonzero Delta A component. If Delta p>=0,
the corresponding row has every wedge contribution nonnegative; if Delta
p<=0, use the opposite orthant. Each chosen contribution has magnitude at
least tau*|Delta A_j|/50, giving

    ||DeltaF_axis||_infinity
      >=(3/8)[|Delta p_axis|+(d*tau/50)||Delta A||_1].

Zero Delta A components may be assigned either sign. Identical endpoints
are included by the nonstrict formulation. No upper response bound, small
ratio window, source clipping or regional residual premise is needed.

With m distinct witnessing rows in every orthant, that same argument applies
to all m rows in the chosen group. Averaging squared discrepancies over the
original N rows gives the multiplier sqrt(m/N). Selecting the larger X/Y
RMS or sup discrepancy then gives the joint source-infinity bound, since
the wedge term is common to both axis inequalities. The two source positions
are never identified with each other.

X sign coverage alone fixes all three wedges and pX when X records agree.
At those fixed wedges any Y row, whose source gain is positive, fixes pY.
Both-axis coverage gives the stated direct two-source stability inequality.
This is an injectivity and inverse-modulus theorem for the original full
record. It does not require that the old five compressed fitted features
are injective or have a positive Jacobian symmetric part. In particular,
the earlier generic compressed-covariance obstruction is not contradicted.

## Analytic rotor family

Source inspection confirms the original coordinate conventions: rotor
angle in degrees is360*N*t+ay, X uses cosine, Y uses sine, and the signed
effective face sine is sin(ax) times that rotor component. On the exact
mathematical grid t=k/20 the nominal speeds(5/8,5/4,5/2) give arguments
k*pi/16,2*k*pi/16,4*k*pi/16.

Independent quadrant arithmetic reconstructs the X table at odd k1..15 and
the Y table at k1,5,..29 exactly as stated in the author note. Each table
contains all eight strict sign vectors. Every selected argument is at least
pi/16 from a sine/cosine zero, hence every absolute component is at least
sin(pi/16). The half-angle proof of sin(pi/16)>3/16 is exact:

    5969^2-2*4096^2=2074529>0,
    sqrt(2)<5969/4096=4*(119/128)^2-2,
    cos(pi/8)<119/128,
    sin^2(pi/16)>9/256.

All quantities squared in this comparison are positive. No branch choice
or numerical approximation to a trigonometric value is used.

For the larger box, independent speed deviations<=1/250Hz and phase
deviations<=1degree produce argument error at most386/125degrees at the
largest selected time29/20. Its radian bound193*pi/11250 is<1/16 using
pi<22/7. Sine/cosine are1-Lipschitz in radians, so all signs survive and
their magnitudes are>1/8 throughout the closed box, including its boundary.
It lies strictly inside the native speed/phase priors and contains an open
six-dimensional neighborhood. No whole-prior rotor coverage is asserted.

For the smaller speed radius1/2000Hz, use all96 odd indices1..191. They are
six complete periods of the16 odd residues modulo32. In each axis every
orthant occurs twice per period, hence12 times overall. At191/20 the error
is2719/1000degrees, again<1/16radian. Thus tau=1/8 and m=12 simultaneously
hold in both axes; the RMS average remains over N=200, not only96 rows.
The extra104 rows need no sign premise and still count in the record norm.

Permuting the nominal frequencies preserves the design condition by
permuting its three sign columns. It does not make physical prism permutation
an optical symmetry. Every endpoint comparison keeps physical order fixed.

## Constants, data errors and execution scope

With tau=1/8, the wedge weight is d/400. For the repeated design,

    ||Delta p||_infinity+(d/400)||Delta A||_1
      <=(8/3)*sqrt(50/3)*R_RMS <=11*R_RMS.

The squared exact inverse coefficient is3200/27<121. Nonstrict bounds
include equal endpoints; strictness of the coefficient comparison does not
make0<0 valid when the discrepancy is zero. For two points compatible with
the same observed record, the per-axis RMS discrepancy is at most2*eta,
as is the sup discrepancy under per-coordinate allowances. The corresponding
squared RMS diameter multiplier is12800/27. This is not the older20*eta
bound for a difference between two sample times within one RMS error vector.

Native distance d>=50 gives a uniform wedge weight>=1/8. The inverse-sine
conversion is independently checked using cos(7deg)>127/128 and pi>3:
the degree L1 difference is at most(7680/127) times the sine L1 difference.
Thus the sup coefficient is163840/127 and the rational RMS coefficient
is675840/127. At eta=1e-5 the same-record compatible-pair bounds are below
.025802degrees and .106432degrees respectively. These scalar consequences
are not executed reconstruction errors. A candidate-to-compatible-point comparison
requires its actual certified residual rho and uses rho+eta. The theorem
does not establish that a candidate or exact fit exists.

The design premise is the exact k/20 grid. The floating-point time array in
the canonical implementation is not silently identified with that grid.
A time discrepancy must enter a separate angular/error allowance; native
|N|<=3.5 gives at most1260degrees of phase error per second of clock error.
The optional declared allowance1/10000second adds1260/10000degree.
Independently checking both total envelopes with pi<22/7 keeps them below
1/16radian, so the same sign margin and counts survive this allowance.
No timing discrepancy or physical record was evaluated in this audit.

The rowwise corner consequence is also valid: each row is monotone in its
source and in each A_j with fixed sign u_kj on an inner rectangle. Its
extrema occur at the two sign-selected corners, with zero rotor components
irrelevant. This applies only with outer hardware/rotors fixed. It is not
a corner theorem for all18 unknown parameters, and no corner oracle ran.

This is substantive conditional joint seven-degree inner uniqueness and
stability on a stronger finite sign-design class. It does not cover every
old separated design, recover the thirteen supplied coordinates, provide a
fast contraction iteration, or finish broad full18 recovery. The companion
independent script/report record these limits and source hashes explicitly.
