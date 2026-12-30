> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NORMALIZED_GEOMETRY_EDGE_V25_2026_09_27.md)

# Positive normalized geometry response and controlled finite-row rank

September 27, 2026. New v25 work, preserving frozen v1-v24. No optical
state, rotor point, observation, derivative or expression is numerically
evaluated. The companion checks use free identities, exact scalar prior
envelopes and unrelated rational matrices only.

The new result gives a physical sufficient condition for the nonparallel
edges left conditional in v24. A terminal-only effective-face change moves
the normalized distance feature strictly and leaves the normalized gap
feature fixed. A middle-face change at fixed first face moves the normalized
gap feature strictly, independently of the terminal state. These two types
of actual row pair certify four-affine rank at strictly transmitted
fifteen-degree candidates. The full seven-degree prior supplies an explicit
uniform edge and Gram floor, conditional on nonzero return increments.
All fourteen nonlinear coordinates remain unknown; this is not full18
identification or a claim that a required pair exists in every record.

## 1. Predecessors, original source and precise domain

`RAY_TRANSFER_ELIMINATION` already proves the exact four-affine source;
`HARDWARE_WEIGHTED_AFFINE_RANK_V24` proves its moving-source Schur and edge
identities. The universal gain theorem, full-native seven-degree branch
and source-gain refinements, monotone scalar admissible intervals, and
older normal-incidence/frozen-slice inverses are explicitly retained.
We do not supply unobserved upstream-frozen data. The contribution is a
uniform normalized-slope lower bound, exact finite-edge consequence and
original-affine rank criterion for declared ACTUAL matched rows.

For one canonical axis and prism use incoming sine a, effective face sine s,
glass index n, and positive branches

    B=sqrt(n²-a²), c=sqrt(1-s²), q=a*c+B*s,
    T=B*c-a*s, R=sqrt(1-q²),
    b=q*c-R*s, v=q*s+R*c, Delta=T-R,
    M=B*R/(v*T), tau=b/v.                            (1)

The physical beam, indices, geometry and source retain their full native
ranges. Native glass uses its stored-binary endpoints; safe outward
inequalities are n>=13/10 and n<29/16. In the fifteen-degree statement
the physical wedge magnitudes obey |ax_j|<=15 degrees, hence
|s|<13/50,c>24/25. This is not a proof over the wider native18-degree
wedge range. The incoming ray is forward, |a|<1. Strict transmission
means |q|<1,R>0 and the original forward branch v>0. Critical R=0 is
retained outside this differentiable theorem, not silently accepted.

The original affine coefficients are

    F=beta+D*d+J*g+K*p_axis,
    D=tau3, J=M3*(M2*tau1+tau2), K=M1*M2*M3>0.

Set normalized geometry features

    u=D/K=tau3/(M1*M2*M3),
    z=J/K=tau1/M1+tau2/(M1*M2).                      (2)

These are coefficient functions of the same unknown candidate, not observed
ray directions or a glass-independent projection. The letter z here denotes
the normalized gap feature, not the four-affine parameter vector.

## 2. Correct reciprocal-gain response and its lower bounds

At fixed incoming a and n define

    W(s)=tau/M=b*T/(B*R).                            (3)

The B factor is essential. Replacing it by c is a different expression and
does not represent the source-normalized slope. No result here uses that
incorrect normalization.

Put theta=arcsin(s). Differentiating only free original identities gives

    q_theta=T, T_theta=-q, R_theta=-q*T/R,
    b_theta=Delta*v/R.

Thus, since B is fixed,

    W_theta=Delta*[v*T*R+b*q*(T+R)]/(B*R³)
           =Delta*(c*T+b*q*R)/(B*R³),
    W_s=Delta*(T/B)*(Jc/c)/R³,
    Jc=c+b*q*R/T.                                   (4)

The numerator equality follows from q²+R²=1 and the inverse rotation in
(1); no evaluated derivative or independent interval factors are used.

For every strict transmitted fifteen-degree state,

    |a|/B<5/4, T/B=c-a*s/B>127/200>0.

The first inequality follows by squaring n²-a²>69/100 and |a|<1.
T²=R²+n²-1>=n²R², so T>=nR; also |q|R<=1/2. Consequently

    |q|R²/T <=1/(2n)<=5/13,
    Jc/c=1+q²R/T-(s/c)*qR²/T
          >1-(13/48)*(5/13)=43/48.

Finally T<=n,R<=1 imply
Delta=(n²-1)/(T+R)>=n-1>=3/10. Every denominator is positive before
reciprocation. Equation(4) proves

    W_s > (3/10)*(127/200)*(43/48)
        =16383/96000 >1/6.                          (5)

This requires no half-margin hypothesis and no calibrated incoming ray.
It is a lower bound; derivatives can still grow near critical transmission.

On the established full-native seven-degree effective-sine cube, the frozen
branch proof gives |a|<3/4,B>1,c>7/8,|s|<1/8 at every stage. Therefore
T/B>25/32 and Jc/c>1-(1/7)*(5/13)=86/91, yielding

    W_s >645/2912 >1/5.                             (6)

No extra margin is imposed in (6). Both signs, zero wedges, collided speeds,
both native beams, all indices and all times are covered by the predecessor.

## 3. The scalar connecting interval is valid

Fix a,n and two native face values s_-<s_+ with strict transmitted forward
endpoints. On the entire native face range, T/B>127/200, independently of
whether transmission has yet been shown. Hence q_theta=T>0 there. The
intermediate q values lie between the two endpoint values in(-1,1), so
R>0 throughout the scalar interval.

Define omega=arcsin(q)-theta. The original inverse rotation gives
b=sin(omega),v=cos(omega), and

    omega_theta=T/R-1=Delta/R>0.

Because |theta|<=pi/12 and arcsin(q) lies in(-pi/2,pi/2), omega lies in
(-7pi/12,7pi/12). Positive v at both endpoints therefore places both in
the same forward interval(-pi/2,pi/2). Monotonicity keeps the whole interval
there. This proves the needed scalar connection without assuming a convex
three-face transmitted set. An equivalent sign proof uses qs>=0 directly;
if qs<0, |q|<|a|c<c gives Rc>|qs| and again v>0.

With half-qualified endpoints the same monotone q argument retains that
half margin, but (5) needs only strict endpoints. The virtual scalar
interval need not be a segment of a physical rotor trajectory. It is used
only to compare two actual values of the same scalar coefficient function.

## 4. Two controlled row pairs give nonparallel geometry features

Take two row pairs of the SAME unknown candidate. Each pair uses a single
transverse axis; the two pairs may use different axes. Each selected
endpoint obeys all three original strict branch conditions. Let e=(i,j)
be a terminal-return pair satisfying

    s1_i=s1_j, s2_i=s2_j, alpha=|s3_j-s3_i|>0.

Its first two gains/slopes are identical. By (2), delta_e z=0 exactly,
while delta_e u is W3's change divided by M1*M2. The frozen universal
bound 0<M<11/8 gives

    |delta_e u| > c_t*alpha,
    c_t=32/363 for transmitted15, c_t=64/605 for full7. (7)

The difference has the same sign as the third-face increment. Let f=(l,m)
be a middle-return pair with

    s1_l=s1_m, beta=|s2_m-s2_l|>0.

The third face may differ arbitrarily. Normalized z in (2) depends only
on the first two stages, so

    |delta_f z| > c_m*beta,
    c_m=4/33 for transmitted15, c_m=8/55 for full7.  (8)

This difference has the second-face increment's sign. In proving (8),
only the common first stage and the scalar second-stage interval are
used. No transmission of an interpolated third stage is needed. Actual
endpoints still have all three strict margins for their gains and columns.
The first feature delta_f u is unrestricted and drops out of the determinant.
Equations(7),(8) are interpreted non-strictly at a zero increment, where
the corresponding controlled feature change vanishes. A rank claim requires
both increments positive.

For the unnormalized source-weighted edge from v24 write

    v_ij=K_i*(D_j,J_j)-K_j*(D_i,J_i)
         =K_i*K_j*(delta u,delta z).

Therefore the two actual edges satisfy

    |det(v_e,v_f)|
       > K_i*K_j*K_l*K_m*c_t*c_m*alpha*beta >0.       (9)

If an endpoint is shared, its gain occurs twice; the formula is unchanged.
This proves pointwise nonparallelism on the strict fifteen-degree class.
If the selected collection contains at least one row on EACH axis and
both fixed axis weights are positive, the two source masses are positive.
The v24 edge-Schur identity then proves full four-affine rank. Extra rows
only add positive-semidefinite Gram contributions.

These are conditional statements about candidate row equalities. No
physical rotor or phase is evaluated; no exact upstream return, amplitude
lower bound or frequency separation is presumed available from data. Zero
wedges, stationary designs, missing returns and zero differences remain
unresolved by this criterion. The one-active-prism null branch from v24
cannot meet both nonzero return increments, consistently with (9).

## 5. Explicit whole-native-seven-degree minor and Gram floor

The all-time branch theorem proves normalized R²>759/16384, so R>27/128.
As a separate fallback, B/T>sqrt(n²-1)/n>3/5 and v<=1 imply M>81/640.
That bound is valid but unnecessarily weak: the already frozen
`SEVEN_DEGREE_GAIN_REFINEMENT` proves on the SAME domain

    k:=3/8 <K< Kbar:=1331/512.                       (10)

No additional half-margin is hidden in (10). Using (6) and (10), (9) gives

    |det(v_e,v_f)| > (81/266200)*alpha*beta.          (11)

Using only (5) would give the weaker9/42592 coefficient. Both are scalar
consequences; neither substitutes evaluated optical values for an envelope.

For a uniform regional certificate suppose the SAME declared return pairs
satisfy alpha>=alpha0>0,beta>=beta0>0 throughout the candidate set. Let n_x,n_y
be the selected row counts, both positive, and let lambda_x,lambda_y>0 sum
to one. Denote the edge axes by a_e,a_f and put

    Omega=(81/266200)*alpha0*beta0,
    V2=(145/64)²+(12265/4032)²=116939225/8128512,
    tbar=(lambda_x*n_x+lambda_y*n_y)*V2,
    h=[lambda_(a_e)*lambda_(a_f)*Omega²]
       /[n_(a_e)*n_(a_f)*Kbar^4*tbar],
    s0=min(lambda_x*n_x,lambda_y*n_y)*(3/8)².        (12)

The frozen slope caps give |D|<145/64 and
|J|<(11/8)*[(11/8)*(7/9)+8/7]=12265/4032. Thus tr H<=tbar. The edge
weights rho_e=lambda_(a_e)²/S_(a_e) are at least
lambda_(a_e)/(n_(a_e)*Kbar²), and similarly for f. Cauchy-Binet applied
before bounding gives H>=h I and source masses at least s0.

For the source-elimination lift E with rows m_a^T/S_a, the pointwise gain
lower bound yields entry bounds |E_(a,1)|<=Dbar/k, |E_(a,2)|<=Jbar/k.
Therefore ||E||²<=||E||_F²<=2V2/k²<225. The v24 block-congruence argument
proves the explicit raw four-affine Gram bound

    G>=gamma I, gamma=min(h,s0)/256>0.              (13)

The parameters in G are the original length coordinates(d,g,p_x,p_y).
The standard full-native normalization has column radii(75,13/2,5,5),
so its normalized Gram is at least25*gamma I. If a local affine interval
has zero width, that last full-rank scaled claim is not used; fixed/rank
branches remain handled by the previous methods.

Formula(13) is conservative and can be very small. It proves a conditional
curvature floor, not useful conditioning or a practical cover size. Its
row counts refer only to the selected coefficient rows. In every RMS
application the noise budget remains the original
N*(lambda_x eta_x²+lambda_y eta_y²); sparse selection does NOT replace N.
Two affine candidates at the same q fitting that budget have distance
at most2*sqrt(B/gamma), capped further by the native box diameter if desired.
At zero error the affine fit is unique. No analogous conclusion across
different nonlinear q is asserted.

## 6. Source application and remaining obligations

Every use must bind the actual source clock, prism order, per-axis row
identities, native or admitted angular domain, original branch conditions,
candidate return equalities and increment bounds. Hardware remains shared
and unknown throughout. This note supplies no true rotor setting or target.
An exact-return stratum may be lower-dimensional in the nonlinear prior;
near-return perturbation and finite-clock coverage are separate tasks.

The derivative and all lower bounds concern ORIGINAL unclipped physics.
For seven-degree symbolic work the frozen original coefficient compiler
already reconstructs those coefficients with complete root/domain bindings.
A clipped extension cannot replace that agreement obligation by its mere
existence. No coefficient evaluator or optical observation interface is
called here. The source-bound two-edge compiler is a separate integration
task, not silently claimed implemented by these theorem controls.

The companion exact script verifies free derivative/cancellation identities,
all rational constants, the native binary index containment, the old
seven-degree root/gain chain and distinct generic Gram examples, including
zero increments and missing-axis cases. The mathematical scalar connection
is an analytic proof, not a sampled path test. No optical rank instance,
physical exclusion, full18 recovery or blind angular initialization
tolerance has been evaluated or proved by this work.
