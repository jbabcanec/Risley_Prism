> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md)

# From the five-degree inverse to seven-degree branch safety

September 27, 2026. No optical state, record, numerical optical expression,
forward call or recovery campaign is evaluated. This is a separate follow-up
to the frozen certificates, not a revision of them.

The present inverse guarantee remains conditional: all three wedge angles
through +/-5 degrees and both source positions are localized when the seven
other hardware coordinates and six rotor coordinates are supplied. The
five-degree theorem allows every feasible inner start; it is not a five-degree
initialization radius. General seven-degree full18 recovery remains open.
The new result below proves uniform refraction/direction safety through
seven degrees, and identifies a stronger sufficient inverse criterion worth
checking next. It does not prove that criterion for the optical map.

## 1. The exact inequality missing at seven degrees

The frozen `BROAD_WEDGE_RELEASE_2026_09_22.md` covers signed wedge sines
|A_i|<=7/80, containing every physical |ax_i|<=5 degrees. It retains native
glass, geometry, both beam angles and sources. Its known candidate rotors
must satisfy the stated broad absolute-frequency/separation conditions;
the sampling proof uses gamma=18/25 and RMS(u_i)^2<=211/400. The final
637-leaf cover has worst certified contraction below0.994878 and no pending
region. These are whole-box inequalities, not observed success frequencies.

Let r_i bound the relative exact wedge-response slopes after the audited
atan response transform and own-glass/geometry normalization. Let rho=s0/c0
be the source-slope relative radius. The sufficient contraction test is

    (211/200)*sum_i r_i^2 + rho^2 < 18/25.                 (1)

It follows from q^2<=(211/200)*sum r_i^2/(18/25-rho^2). In particular the
fitted scalar source must have positive derivative, requiring rho^2<18/25.
The effective wedge-lever bracket in `EXACT_MONOTONE_WEDGE_2026_09_22.md`
must remain positive as well; transmission alone does not prove that.
For example, if rho=1/4 and all r_i=r, (1) requires r^2<263/1266.

No saved seven-degree exact response-window certificate establishes (1).
Nor does the five-degree bound establish its failure at seven degrees.
At the worst certified five-degree leaf, the displayed contraction has only
about0.00512 slack below one. That is a proof-bound limitation, not evidence
that the true derivative reaches one or that seven-degree inversion fails.
Recovering the supplied thirteen outer coordinates and verifying the full
record remain separate obligations even if a seven-degree inner bound passes.

## 2. A new rational proof of all-time seven-degree branch safety

Credit: the scalar prism identities and envelope strategy are already in
`EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md` and
`FIFTEEN_DEGREE_SCOPE_2026_09_23.md`. Those saved results establish the full
five-degree beam/glass cube and two restricted fifteen-degree families.
The particular full-beam seven-degree rational chain below is the new
specialization. It does not use an aligned numerical ray trajectory.

For either canonical axis, a is the incoming UNIT direction sine, not the
beam tangent. Let n be the glass index and

    s=sin(ax_i)*cos(psi_i) for X, or sin(ax_i)*sin(psi_i) for Y,
    c=sqrt(1-s^2), B=sqrt(n^2-a^2),
    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, v=q*s+R*c.

Here b and v are outgoing unit direction components. R is the NORMALIZED
exit radical; the reduced graph's unscaled exit normal is sqrt(Q^2+V^2)*R.
The claim concerns physical ax wedge magnitude, not the ay phase or an
angle-error neighborhood.

Using pi<22/7, sin(t)<t for positive t, and the native endpoints gives

    |a0|<55/126<7/16, |s_i|<11/90<1/8,
    13/10<n_i<29/16.

For any incoming |a|<=3/4, B^2>451/400>1 and c>7/8, hence
T>7/8-3/32=25/32>0. Also T<=n by Cauchy--Schwarz. Whenever |q|<1,
T^2-R^2=n^2-1>0, so T-R>0 and the exact identity

    b=a+s*(T-R)

implies |b|<=|a|+|s|*(n-R). This retains either sign of a or s. Induction gives

    |q1|<7/16+29/128=85/128<2/3,        R1>11/15,
    |b1|<7/16+(29/16-11/15)/8=1099/1920<7/12;
    |q2|<7/12+29/128=311/384<13/16,     R2>9/16,
    |b2|<7/12+(29/16-9/16)/8=71/96<3/4;
    |q3|<3/4+29/128=125/128.

Thus at EVERY prism, both axes and every time,

    1-q_i^2 > 759/16384 > 1/25,  R_i>1/5,
    v_i >= R_i*c_i-|q_i|*|s_i| > 7/40-1/8=1/20.       (2)

The native indices remain independent and continuous. Both beams range
independently through +/-25 degrees. Wedge signs, zero wedges, arbitrary
rotor speeds/phases and collisions are retained. This proves safety for all
continuous times, stronger than checking a fixed sample grid. Geometry and
source positions do not enter this direction proof and remain unrestricted
within their native boxes. Positive intersection denominators follow from
T/(c*B)>0 and R/(c*v)>0; no assertion about positive signed leg lengths,
apertures, hardware recovery, conditioning or noise accuracy is added.

## 3. A useful rational outer domain containing native seven degrees

The same proof applies to the transformed-coordinate rectangle

    |wedge_tangent_i|<=1/8, |beam_tangent_axis|<=15/32,

with native glass and the existing rational h/p rotor bounds. For wedge
tangent tau, |s|<=|tau|/sqrt(1+tau^2)<=1/sqrt65<1/8. For beam tangent b0,
the initial unit sine obeys a0^2<=225/1249<49/256.

This rectangle includes the requested native angles. At t=11/90,
tan(7 degrees)<t/(1-t^2/2)=1980/16079<1/8. At t=55/126, alternating
Taylor bounds give

    S=t-t^3/6+t^5/120, C=1-t^2/2+t^4/24-t^6/720>0,
    tan(25 degrees)<S/C=243611712687420/522186793672219<15/32.

The positive exact cross product is
15*C-32*S=12409033028615/192072198786048. The series bounds and their
monotonic directions are valid for0<=t<1/2. This supplies a convex rational
fourteen-coordinate box on which the original direction formulas avoid
critical roots; it still does not identify an unknown parameter point.

## 4. A stronger quantitative inverse criterion than unit-step contraction

Use a square FIVE-coordinate inner map to avoid assuming that source
elimination preserves monotonicity. For fixed seven hardware variables and
rotors, take x=(v1,v2,v3,zx,zy), v_i=c_i*A_i, z_axis=p_axis/d. The positive
c_i are fixed in this fiber. The domain is the convex rectangle
|v_i|<=c_i*sin(7 degrees), |z_axis|<=5/d. Let Phi(x) contain the three fitted
X linears, fitted X constant and fitted Y constant of the exact transformed
responses. Both independent beams and the shared physical wedges remain.

Choose one fixed nonsingular residual preconditioner C0 and fixed positive
diagonal metric M. Neither may secretly vary with the current inner x.
The precise next inequality is, throughout this complete rectangle,

    sym(M*C0*D Phi(x)) >= m*M,  m>0,
    (C0*D Phi(x))^T*M*(C0*D Phi(x)) <= L^2*M.           (3)

These matrix inequalities imply strong monotonicity and Lipschitz continuity
in the M norm by integrating along line segments. The projected update

    x_next=Proj_rectangle^M[x-alpha*C0*(Phi(x)-target)]

then has squared contraction factor at most1-2*alpha*m+alpha^2*L^2<1 for
0<alpha<2m/L^2. At alpha=m/L^2 the NORM factor is sqrt(1-m^2/L^2), not its
square. Diagonal M preserves simple coordinate clipping. If an exact feature
fit exists it is the unique fixed point. Otherwise the variational-inequality
fixed point need not fit the target; full-record acceptance remains mandatory.
For two exact fits, m*||x-x'||_M<=||C0*(target-target')||_M gives a quantitative
noise/stability bound without the previous1/(1-q_unit) estimate.

This can materially improve on a unit-step norm test: the abstract5x5 matrix
J=diag([[1,2],[-2,1]],I3) has ||I-J||_2=2, while sym(J)=I and ||J||_2^2=5.
Step1/5 gives squared contraction factor4/5. This is generic exact algebra,
not an assertion that optical Jacobians have this structure. Scalar positive
response slopes do not suffice: [[1,2],[2,1]] has positive diagonal but a
negative quadratic form in direction(1,-1).

If instead using the three-wedge source-profile map, its derivative contains
the actual Schur term P_L*D_v W-(P_L S)/(P_DC S)*(P_DC*D_v W).
Its symmetric part must be bounded jointly, and saturated-source branches
must be covered separately. Positive scalar source response does not prove
positivity of this Schur complement. The five-coordinate formulation avoids
that target-dependent saturation issue at the cost of two dimensions.

## 5. Primary research checked and what it actually supplies

**Ryu and Boyd**, *Primer on Monotone Operator Methods*, Applied and
Computational Mathematics15(1),3--43 (2016),
[author page](https://web.stanford.edu/~boyd/papers/monotone_primer.html) and
[full text](https://web.stanford.edu/~boyd/papers/pdf/monotone_primer.pdf).
The authored tutorial, Sections4 and5.1 (PDF pages7 and14), was read; the
forward-step page was rendered. It supplies the symmetric-Jacobian criterion
and the strong-monotonicity/Lipschitz inequality used in (3). The contraction
derivation above is included independently, with the norm/squared-norm
distinction explicit. This is established operator theory, not a new theorem.

**Arkadi Nemirovski**, *Prox-Method with Rate of Convergence O(1/t) for
Variational Inequalities with Lipschitz Continuous Monotone Operators and
Smooth Convex-Concave Saddle Point Problems*, SIAM J. Optimization15(1),
229--251 (2004), [DOI10.1137/S1052623403425629](https://doi.org/10.1137/S1052623403425629),
[author full text](https://www2.isye.gatech.edu/~nemirovs/SIOPT_042562-1.pdf).
Section2.1 explicitly requires a convex compact domain and a monotone
Lipschitz operator. Theorem3.2 bounds the ergodic VI gap after2N evaluations
and prox operations. This supports an extragradient/prox alternative if only
non-strict monotonicity can be verified; it does not imply a zero optical
residual, a norm-error bound without further regularity, or monotonicity of
the full18 map. Merely reformulating a nonconvex optical problem as a saddle
system does not satisfy its convex-concave hypotheses.

**Araya, Trombettoni and Neveu**, *A Contractor Based on Convex Interval
Taylor*, CPAIOR2012,
[author full text](https://www.lirmm.fr/~trombetton/publis/xnewton_cpaior_2012.pdf).
The retained primary full text, page5 and Algorithms1--2, was reinspected.
At a box corner c, choose lower derivative endpoints when x_j-c_j>=0 and
upper endpoints for negative displacements. Then the resulting affine
function is a valid lower bound for the nonlinear constraint. Their paper
explicitly requires verified LP postprocessing. On the rational box in
Section3, the new positive root margins make original-physics derivative
and Taylor enclosures legitimate; these cuts can tighten shared hardware
cells before testing (3). A valid relaxation alone does not prove (3), nor
does an LP success status prove physical acceptance.

Gale--Nikaido's classical global-univalence paper is relevant to a weaker
P-matrix test, but global injectivity alone would not provide the quantitative
iteration/stability constants in (3). The publisher metadata was verified at
[DOI10.1007/BF01360282](https://doi.org/10.1007/BF01360282), Math. Ann.159,
81--93 (1965); its subscription full text was not obtained in this pass.
No uninspected theorem numbering or claimed optical P-matrix property is
used here. Strong monotonicity is the concrete, self-contained next test.

## Evidence and scope

`experiments/seven_degree_research_control_2026_09_27.py` checks the exact
rational chain, tangent-box inclusions, the saved five-degree inequality and
the abstract matrix improvement. Its source-bound report is
`experiments/results/universal_attack_2026_09_27/seven_degree_research_control.json`.
Fetched PDFs, text and acquisition metadata are kept under
`tmp/pdfs/seven_degree_2026_09_27/`; the earlier interval-Taylor source stays
in its original retained directory. The independent branch audit is separate.

The justified headline is: conditional inverse through five degrees;
uniform all-time direction/refraction safety through seven degrees; no
general seven-degree or transmitted fifteen-degree full18 inverse yet.
