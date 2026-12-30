> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md)

# Original wedge responses and conditional inversion through fifteen degrees

September 27, 2026. New v15 work; v1-v14 remain unchanged. This note proves
two sufficient results for the original forward model. First, a final-wedge
output derivative is positive in an explicit output band on the entire
strictly transmitted fifteen-degree branch. Second, all three wedge
responses are uniformly positive on the declared common-margin class
`R_i^2>=1/2`. Ordered comparisons then extend the finite rotor sign-coverage
inverse theorem to that nonconvex class.

All native glass, geometry, beam and source ranges remain in the bounds.
The margin restriction is substantial and explicit: this is not a theorem
for every transmitted fifteen-degree system. The inverse comparison fixes
the same thirteen outer coordinates at its two endpoints. Those coordinates
can take any native values satisfying the stated design and margin premises;
their blind recovery is not proved. No optical numerical point, record,
expression, derivative box, contractor or inverse iteration is evaluated.

## 1. Scope, notation and prior results

For one axis of one prism use the original unit-direction coordinates

    a = incoming air sine, s = effective face sine,
    c=sqrt(1-s^2), B=sqrt(n^2-a^2),
    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, v=q*s+R*c, Delta=T-R.

Here `s=A*u`, `A=sin(ax)` and `u` is the actual cosine or sine rotor factor.
The physical wedge angles are in `[-15,15]` degrees. Their cap satisfies
`|s|<=sin(15)<13/50`, hence `c>24/25`. Native binary64 glass endpoints are
retained by the outward bounds `13/10<=n<29/16`. Native source coordinates
are in `[-5,5]`, distance `d` in `[50,200]`, shared gap `g` in `[2,15]`, and
both beam angles in `[-25,25]` degrees. The initial beam sine has magnitude
less than `7/16`, and its tangent has magnitude less than `15/32`.

The exact position recurrence is

    Q=P+3*a/B,  Pnext=M*Q+ell*b/v,  M=B*R/(v*T),
    P0=p+6*t0,  ell=(g,g,d),  F=P3.                         (1)

`Q` here is a position, not the homogeneous normal variable of the reduced
graph. Let `G_i=product_(r<=i) M_r`, so `F_p=G_3`.

The scalar branch proof and common-margin propagation are prior work in
`EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md` and
`QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md`. The exact transfer,
source/angular reciprocity, contacts and backward lever identities are
credited to `EXACT_PRISM_INVERSE_2026_09_23.md` and
`SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md`. Although the latter note proves
seven-degree bounds, its identities are exact on the whole forward branch:

    f_a=1/M,  f_s=v*Delta/(c*R)>0,  eta=M*f_s=B*Delta/(c*T),
    C=-M_s*v^3/f_s=(B/T)*(s+q*R*v/T),
    D=-M*M_a*v^3
      =s*Delta*(c/T+q^2*v*(T+R)/T^3),
    H=M^2*v^3=B^2*R^2*v/T^2<=1.                           (2)

Also `0<M<11/8` on the native forward branch, as proved in
`UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md`. The identity
`T^2-B^2*R^2=(n^2-1)*q^2+a^2*R^2>=0` proves the last inequality in (2).

We reuse two already proved global scalar inequalities, independent of
wedge size, whenever `n>=13/10` and `q^2+R^2=1`:

    |q|*R^2/T<11/32,             q^2*R/T<2/5.                (3)

They follow from the positive cubic Bernstein polynomials in the response
note. The new control replays the exact coefficients. The native lower
endpoint is not silently replaced by a larger value, nor the upper endpoint
by the inward decimal `9/5`.

## 2. An output-conditioned final-wedge inverse on the transmitted branch

For the final prism define

    K=s+q*R*v/T,                J=c+q*R*b/T.

Eliminating its contact position from `F=M*Q+d*b/v` gives the exact identity

    F_s3 = Delta*(d*J-F*K)/(c*R^2*v).                      (4)

Thus `d*J-F*K>0` is the exact sign criterion, without separately bounding
the adverse source position. In particular, using (3) and the fifteen-degree
face cap,

    J=c*(1+q^2*R/T)-s*q*R^2/T >1393/1600 = j0,
    |K| <= |s|*(1+q^2*R/T)+c*|q|*R^2/T <2831/4000 = k0.

Consequently

    |F|/d < j0/k0 = 6965/5662
       implies F_s3 > (3/10)*(d*j0-|F|*k0)>0.             (5)

Here `Delta>=n-1>=3/10`, and `c*R^2*v<=1`. A distance-independent native
sufficient band is `|F|<174125/2831`; this is in physical output-position
units, not an angle or initialization radius. The sharper distance-specific
bound in (5) should be used when available. The actual sign criterion (4)
can be sharper still. No lower bound on R beyond strict transmission is
needed for this result.

Hold upstream wedges, all outer coordinates and the source fixed. The
admissible last-wedge set, intersected over both axes and all retained times,
is an interval: each incoming direction is fixed, q is strictly monotone in
the last effective sine, and each rotor factor supplies an interval or no
restriction. This is the existing conditional-interval chart, now used for
an inverse conclusion. A chosen row with nonzero rotor factor determines at
most one last-wedge amplitude for any exact target y satisfying
`|y|<d*j0/k0`.

The output need not stay in that band over the whole admissible interval.
For a differentiable scalar function on an interval whose derivative is
positive whenever its value lies in an open band, its clipping to that band
is nondecreasing. This follows locally from the chain rule for a Lipschitz
clamp and integration on compact subintervals; at an in-band level the
derivative is strictly positive. Two distinct crossings of the same in-band
level are therefore impossible. A negative rotor factor reverses the
parameter orientation. A zero rotor factor gives no such readout.

There is also a deterministic conditional diameter bound. If two admissible
last-wedge candidates match one row within eta of y, and
`W=|y|+eta<d*j0/k0`, monotonicity of the clipped output keeps their whole
comparison interval in `[-W,W]`. With

    m_W=(3/10)*(d*j0-W*k0)>0,

their amplitude difference is at most `2*eta/(|u_3|*m_W)`. This is a
same-fiber last-wedge result. It neither constructs a root nor proves
compatibility or full18 uniqueness.

## 3. A common-margin class retaining the fifteen-degree cap

Let D_half impose `R_i^2>=1/2`, at all three prisms, both axes and every
retained time, with the original positive branch. The native initial beam
vertical-square margin is strictly larger than 1/2. The old identity

    b = [w/(w+Delta)]*a + [Delta/(w+Delta)]*q,
    w=(R+v)/(1+c)>0,

then gives `|a|,|b|<1/sqrt(2)` and `v^2>1/2` inductively. Thus on D_half

    |a|,|q|<5/7,  B,T>109/100,  v^3>7/20,  |b/v|<1.       (6)

The q bound is strict because `1/sqrt(2)<5/7`, even when its margin is
at equality. The glass bound uses `n^2-a^2,n^2-q^2>=119/100`.
All indices, signed sources, beams and geometry are still variable in this
coupled class. It does not assert feasibility of their entire Cartesian
product with the fifteen-degree wedge cube. For example, the class permits
an actual fifteen-degree wedge with flat remaining prisms and normal beams:
`n*sin(15)<(29/16)*(13/50)<1/sqrt(2)` proves the direction margin for every
rotor phase; the subsequent flat prisms preserve it. This is a symbolic
subfamily inclusion, not an evaluated optical state. It is only an example
showing that the cap has not been reduced to seven degrees.

Two sharper contact bounds now hold:

    |C|<13/16,                     |D|<23/100.              (7)

For C, put x=q^2 in `[0,1/2]`. The polynomial
`169/100-x-9*x^2*(1-x)` decreases there and has endpoint value `13/200>0`.
Thus `q^2*R/T<1/3`. Also

    B/T=c+q*s/T <1+(5/7)*(13/50)/(109/100)=893/763,
    |C|<(893/763)*[(13/50)*(4/3)+11/32]
         =1479701/1831200<13/16.

For D, an exact alternative identity retains a useful cancellation:

    D=s*{c*[1-n^2*(R/T)^3]+s*(n^2-1)*(q/T)^3}.             (8)

The ratio `n^2*(R/T)^3` decreases with both x=q^2 and y=n^2. Its square
at the outer corner x=1/2,y=841/256 is `32*841^2/713^3>36/625`.
It is also at most one because `T>=n*R`. Therefore its bracket in (8)
lies in `[0,19/25)`. Finally `(n^2-1)/T^3<5/4`, giving

    |D|<(13/50)*(19/25)+(13/50)^2*(5/4)*(5/7)^3
         =783393/3430000<23/100.

These are whole-domain scalar comparisons, not derivative boxes evaluated
on a physical parameter cell.

## 4. All three full output responses remain positive

The full signed-source position majorants are

    q1=285/32,
    q2(g)=(11/8)*q1+g+2,
    q3(g)=(11/8)*q2(g)+g+2,         |Q_i|<q_i.             (9)

The first uses `|P0|<=5+6*(15/32)=125/16` and `B1>6/5`.
The later plate increments obey `3|a|/B<1500/763<2`, and their air slopes
are less than one by (6). The shared gap remains the same g in both steps.

For the downstream map define
`Lambda_i=(partial F/partial a_i at fixed P_i)/(partial F/partial P_i)`.
The exact backward identities are

    Lambda_3=0,
    Lambda_(i-1)=3*n_i^2/B_i^3
           +[ell_i-Q_i*D_i+v_i^3*Lambda_i]/H_i,
    L_i=ell_i+v_i^3*Lambda_i-Q_i*C_i,
    F_si/F_p=eta_i*L_i/(G_(i-1)*H_i).                      (10)

Set `h=48/29`, `v0=7/20`, `D0=23/100`, `C0=13/16`, and

    A2=h+d-D0*q3,
    B2=g+v0*A2-D0*q2,       A1=h+B2,
    l1=g+v0*A1-C0*q1,
    l2=g+v0*A2-C0*q2,
    l3=d-C0*q3.

All these expressions are affine in d,g. Exact comparisons at all four
native geometry corners first prove `d-D0*q3>0` and `B2>0`. Thus using
`H_i<=1` in (10) is legitimate: `Lambda_2>A2`, `Lambda_1>A1`, and `L_i>l_i`.
Corner comparison after subtracting the stated multiple of d gives

    L1/d>1/160,             L2/d>9/100,       L3/d>7/100.   (11)

For transparency, the smallest positive remainders `l_i-d*floor_i` are
respectively `19828537/2375680000`, `25085063/118784000`, and `463/32768`.
The proof retains signed source adversity and the g/d dependence; using
independent worst positions and geometry before forming the levers would
lose the first positive remainder.

Since `c*T/B=c^2-a*s*c/B<893/763` and `Delta>=3/10`,

    eta>2289/8930.

Combining (10)-(11) with `G_(i-1)<=(11/8)^(i-1)` gives the three floors

    F_s1/(d*F_p)>2289/1428800,
    F_s2/(d*F_p)>20601/1227875,
    F_s3/(d*F_p)>128184/13506625.

In particular each exceeds `1/625`. Also
`T/B=c-a*s/B<893/763` and `R/v>7/10`, so

    M>5341/8930,
    G=F_p>(5341/8930)^3=152358866821/712121957000>1/5.      (12)

These are uniform response and source-gain bounds on D_half, not on the
entire transmitted fifteen-degree domain.

## 5. Ordered paths avoid a false global convexity premise

Fix one axis/time row and its outer coordinates. Its effective-sine domain
is order-convex: if two admissible effective-sine triples are ordered
componentwise and have the common margin, every intermediate componentwise
point has the same margin and its air directions lie between the endpoint
directions. The comparison also permits any native source position between
the endpoint sources.

Here is the induction, with the needed domain ordering explicit. On the
whole scalar rectangle `|a|<1, |s|<=sin(15)`, before imposing transmission,

    T=B*c-a*s > (4/5)*(24/25)-13/50=127/250>0,
    q_a=T/B>0,                 q_s=T/c>0.                 (13)

Given ordered endpoint pairs `(a-,s-)<=(a+,s+)`, q at every point of their
rectangle lies between its endpoint q values. Their common-margin endpoint
conditions therefore make R positive throughout the rectangle. Forward
positivity also follows without assuming it at intermediate points: when
`q*s>=0`, `v=q*s+R*c>0` directly. When `q*s<0`, `q=a*c+B*s` lies strictly
between `a*c` and zero, so `|q|<c` and
`(R*c)^2-(q*s)^2=c^2-q^2>0`; again v>0. Only now apply `b_a=1/M>0`,
`b_s=f_s>0` to order its output b.
Starting from the common initial beam and repeating this argument through
three prisms proves the claim. Reverse ordering follows by swapping the
endpoints. This proof works for any positive common margin below the initial
beam margin; the special half-margin is needed for (11)-(12).

The full two-axis, many-row amplitude domain can still be nonconvex. No
claim is made that an arbitrary connecting amplitude segment is physically
valid at every row. A witness row with consistently signed effective-sine
increments is enough for the next endpoint argument.

## 6. A conditional fifteen-degree inner inverse

Use the same finite sign-coverage hypothesis and supplied-thirteen scope as
`SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md`. An axis has coverage tau>0 when
each epsilon in `{+1,-1}^3` has a row with `epsilon_j*u_kj>=tau` for all j.
Its existing native nominal rotor family and open rotor neighborhoods apply
unchanged; coverage depends on the rotors and sample clock, not wedge size.

Compare two arbitrary inner points `(A,p_x,p_y)` in D_half, with identical
outer coordinates. If `Delta p_axis>=0`, choose the coverage row matching
`sign(Delta A)`; otherwise choose the opposite signs. At that row all
`Delta s_j=u_kj*Delta A_j` are respectively nonnegative or nonpositive.
The ordered-path lemma keeps the straight segment inside that row's
common-margin domain. Therefore the exact endpoint identity holds there:

    Delta F_k = Gbar_k*[Delta p_axis
                           +d*sum_j u_kj*Delta A_j*rbar_kj],
    Gbar_k>1/5,                rbar_kj>1/625,              (14)

where the barred responses are averages weighted by the same positive G.
Source variation is included inside those averages. No claim about other
rows' intermediate feasibility is needed. The chosen signs give

    ||Delta F_axis||_infinity
      >=(1/5)*[|Delta p_axis|+(d*tau/625)*||Delta A||_1].   (15)

If there are m distinct witnesses per sign, the axis RMS version has the
additional factor `sqrt(m/N)` on the right. With both axes covered, R_sup
the larger axis discrepancy gives

    ||Delta p||_infinity+(d*tau/625)*||Delta A||_1
          <=5*R_sup.                                     (16)

X coverage alone gives exact five-coordinate injectivity: X equality fixes
A,p_x by (15), and then any Y row, affine with positive source gain, fixes
p_y. The sign-design theorem's tau=1/8 family specializes (16) to
`||Delta p||_infinity+(d/5000)*||Delta A||_1<=5*R_sup`.
For two eta-compatible points use `R_sup<=2*eta`; noisy compatible sets
need not be singletons. The degree conversion obeys
`||Delta ax_degrees||_1<=(125/2)*||Delta A||_1`, since cos15>24/25 and pi>3.
At d>=50 the resulting very conservative wedge L1 diameter is at most
`62500*eta` degrees. These are error inequalities, not observed errors.

This strengthens the seven-degree sign-design theorem by enlarging the
physical cap to fifteen degrees under a declared margin. It neither extends
the old five-degree contraction to all separated designs nor recovers the
thirteen unknown outer parameters. No whole-cube feasibility, arbitrary
fifteen-degree branch positivity, universal data existence or practical
solver complexity is claimed. The last-wedge output-band theorem in section
2 covers a different, potentially near-critical class without the half-margin.

## 7. Reproducibility

`experiments/fifteen_degree_response_v15_2026_09_27.py` checks free rotation,
contact, output-elimination and lever identities; exact Bernstein inequalities;
native scalar caps; all affine geometry extrema; response constants; and
generic signed endpoint algebra. Its report is
`experiments/results/universal_attack_2026_09_27/fifteen_degree_response_v15.json`.
No optical evaluator, graph, derivative or contractor is imported. The
claims are mathematical results with rational controls, not executed optical
inversion or validation on an observed record.
