> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md)

# A source-covariance reduction for the seven-degree inner inverse

September 27, 2026. This is a new follow-up; all v1-v8 files are unchanged.
Only free symbolic identities, rational envelope arithmetic and explicitly
nonoptical examples are used. No optical point, record, expression, derivative
box, contractor or inverse iteration is evaluated.

The result advances a conditional inner problem: seven hardware coordinates
(three glasses, distance, gap and two beam angles) and all six rotor coordinates
are supplied. The three signed physical wedges and two independent source
positions remain unknown. The rotor class is the existing separated absolute
frequency class in `BROAD_WEDGE_RELEASE_2026_09_22.md`; arbitrary colliding
rotors are not silently included in an inverse statement. Physical order,
native glass endpoints and all native geometry, source and beam ranges remain.

The new conclusions are (i) an explicit positive seven-degree source-readout
margin for a different, raw-mean readout; (ii) an exact weighted-covariance
formula for its source-eliminated wedge Jacobian; and (iii) a counterexample
to deriving joint monotonicity from positive pointwise response slopes alone.
The actual canonical-prism covariance inequality remains unproved. This is
not a seven-degree inversion theorem or a replacement for the full18 goal.

## 1. Actual response and the five-coordinate Jacobian

Fix the supplied outer hardware and rotors. In each axis let

    s_j=A_j u_j(k), A_j=sin(ax_j), v_j=c_j A_j, c_j>0,
    z=p/d, F(s,p)=B_phys(s)+p G(s),
    beta(s)=(B_phys(s)-Bflat)/d,
    W(s,z)=atan(beta(s)+z G(s)).                         (1)

Here `u_j` is the cosine rotor for X and sine rotor for Y; `Bflat` is the
fixed flat upstream offset used by the existing atan transform. Each `c_j`
is fixed at the actual supplied hardware fiber, never at the changing inner
point. `G=F_p` is the product of the three positive affine position gains.
Source affinity is an exact property of the original model, before atan.
Explicitly `Bflat=(6+2g)*t0+3 sum_j a0/sqrt(n_j^2-a0^2)`, where
`a0=sin(beam angle)` and `t0=tan(beam angle)`; it excludes the final `d*t0`.

Write `S=W_z`. On the strict physical branch, the exact identities are

    S=G/[1+(beta+zG)^2]>0,
    W_{v_j}=S u_j kappa_j,
    kappa_j=(beta_{s_j}+z G_{s_j})/(c_j G)
           =F_{s_j}/(d c_j F_p),
    partial_z kappa_j=G_{s_j}/(c_j G).                  (2)

Thus the source-relative wedge columns contain no atan denominator at all.
Their dependence on source position is affine, although S itself is not.
This is the response ratio to enclose next, rather than two independent
windows for W_{s_j} and W_z. Positivity of kappa still requires the exact
effective-lever bracket; the seven-degree branch margins alone do not give it.

Let `<f>` denote the average over the 200 sample times. For one axis define
the row vector `d_k=(u_1,u_2,u_3,1)`, its fixed Gram matrix
`Q=<d_k^T d_k>`, and the four raw fitted coefficients
`P W=Q^{-1}<d_k^T W>`, ordered as three linears and DC. The sampling theorem
makes Q positive definite. Its normalized-column Gram floor is gamma=18/25;
therefore the raw Q is at least (gamma/2)I.

For the ORIGINAL five-coordinate map, four X coefficients followed by Y DC,

    D Phi = [ J_X   0 ],     J_X=Q_X^{-1} B_X,
            [ r_Y sigma_Y ]

    B_X=< S_X d_X^T (kappa_1 u_1,kappa_2 u_2,kappa_3 u_3,1) >,
    r_Y=(P_DC,Y W_{v_1},P_DC,Y W_{v_2},P_DC,Y W_{v_3},0),
    sigma_Y=P_DC,Y S_Y.                                 (3)

The zeros are exact independent-axis/source structure. In particular Y wedge
cross-terms do not feed back into the four X equations. A fitted DC extractor
is not a positive averaging functional in general, so S_Y>0 alone does not
prove sigma_Y>0. The old fitted-DC readout requires its original margin.

If `sym(B_X)>=m_X I`, `sigma_Y>=s_Y>0`, and `||r_Y||<=K`, choose the fixed
preconditioner `C0=diag(Q_X,1)` and diagonal metric `M=diag(I4,epsilon)`.
For K>0, any `0<epsilon<=m_X s_Y/K^2` gives

    sym(M C0 D Phi) >= (min(m_X,s_Y)/2) M.              (4)

This follows by completing the cross-term square; if K=0 any positive
epsilon suffices. Thus the old five-dimensional test reduces to a four-X
test and a scalar Y source margin, with Y coupling handled by one fixed
weight. There is no necessity to certify a balanced five-dimensional norm.
Formula (4) is conditional: neither its X bound nor old Y fitted-DC margin
is asserted here at seven degrees.

## 2. A raw-mean source readout with a proved seven-degree margin

Premultiplying the four X fitted features by the FIXED Q_X replaces them by
the four moments `<u_1 W>,<u_2 W>,<u_3 W>,<W>`. Exact matching of the four
X equations is unchanged. In particular, replacing the source equation by
the raw mean `<W>` is a fixed linear recombination, not a new observation.
Its source derivative is `<S>`, a positive average without signed weights.

For Y we propose using `<W_Y>` directly from the full observed record. This
REPLACES the original fifth fitted-DC feature; it cannot generally be computed
from Y DC alone. It requires no additional scan or hardware information.
Two full-record-compatible points necessarily match this new fifth feature.

The seven-degree branch proof gives at every stage `B>1`, `R>1/5`, `v>1/20`
and `T<n<29/16`. The existing all-prism gain theorem gives `M<11/8`; its
strict lower counterpart here is

    M=BR/(vT)>16/145,  (16/145)^3<G<(11/8)^3<3.         (5)

The upper gain theorem is credited to the frozen
`UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md`; it is not new.
The source/angular derivative reciprocity behind G is also old, in
`OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md`, Section 4. No new symplectic
identity is claimed.

Here is a deliberately conservative all-domain bound for the atan argument.
Normalize positions by d. Native priors give an initial position cap 5/32,
glass-traversal increments at most9/200, and following air-shift caps6,6,20.
The latter use gap/d<=3/10 and |outgoing tangent|<20. Iterate the scalar caps

    P0=5/32, P1=(11/8)(P0+9/200)+6=40171/6400,
    P2=(11/8)(P1+9/200)+6=752249/51200,
    P3=(11/8)(P2+9/200)+20=16492083/409600.

The known flat upstream offset obeys

    |Bflat|/d <= (36/50)(15/32)+(9/50)(7/16)=333/800.

Consequently `|F/d-Bflat/d|<16662579/409600<41`. Combining this with (5),

    S>2048/2563893625>2^(-21),  S<3.                   (6)

Every inequality holds throughout the native seven-degree cube and the
rational wedge-tangent/beam-tangent box in the previous seven-degree note,
at every rotor time, both axes and every retained source/geometry setting.
No optical state was inserted into these recurrences; they are scalar
all-domain upper bounds. Incoming sine <=3/4 and glass B>1 are exactly the
previous induction's hypotheses. No positive signed path-length assumption
is added.

For fixed wedges, the clipped inverse of `<W(v,z)>=b_0` is therefore unique
and globally Lipschitz in b_0 with constant at most2^21. Native source width
is10/d<=1/5. After J resolved bisection comparisons its bracket width is at
most(10/d)/2^J; an unresolved value enclosure of width e gives normalized
source error at most2^21 e. These are finite-execution guarantees conditional
on validated evaluations, not a report of executed bisection. Endpoint
clipping does not imply an out-of-range mean was fitted.

## 3. Exact weighted covariance after source elimination

Let z(v) be the clipped X mean-source inverse above. Define the three wedge
moments `Psi_i(v)=<u_i W(v,z(v))>`. For nonsaturated source values,

    z_{v_j}=-<S kappa_j u_j>/<S>,
    D_j Psi_i=<S u_i kappa_j u_j>
                  -<S u_i><S kappa_j u_j>/<S>
             =<S> Cov_S(u_i,kappa_j u_j).             (7)

`Cov_S` uses probability weights S_k/sum S_k. At a saturated source endpoint,
the subtraction in (7) is absent. More uniformly put lambda=1 in the interior,
lambda=0 on a saturated piece, and define

    mu=<S>, a=<S u>, b=<S e>, e_j=(kappa_j-1)u_j,
    G_lambda=<S u u^T>-lambda*a*a^T/mu,
    E_lambda=<S u e^T>-lambda*a*b^T/mu,
    D Psi=G_lambda+E_lambda.                           (8)

For kappa_j=1, `E_lambda=0` and the matrix is positive definite for ANY
positive source-slope variation: it is a weighted covariance, or a weighted
uncentered Gram at saturation. In particular,

    G_lambda >= S_min*(gamma/2) I.                    (9)

For lambda=1, (9) follows by minimizing `<S(c+h.u)^2>` in c, then replacing
S by S_min and applying the fixed design Gram floor. Saturation only adds a
positive semidefinite term. The same argument covers convex combinations
0<=lambda<=1 at nondifferentiable clipping transitions.

The PRECISE new wedge obligation is a whole-domain positive lower bound

    G_lambda + sym(E_lambda) >= m I, m>0,             (10)

together with a finite operator upper bound `||G_lambda+E_lambda||<=L`, for
the actual canonical response ratios, both source pieces, and the supplied
rotor class. Only the adverse symmetric part of the correlated error matters;
skew terms need not be bounded as a near-identity error. Atan's common
denominator and source-wedge covariance have been retained before bounding.
The state-dependent G_lambda is used in the proof, not inverted as a hidden
state-dependent preconditioner in the proposed update.

The clipped source map is Lipschitz by (6). Its almost-everywhere derivatives
are the two pieces above; integrating on line segments in the wedge rectangle
proves strong monotonicity from (10). The damped projected moment iteration

    v_next=Proj_V[v-alpha*(Psi(v)-b_u)]

contracts with squared factor at most1-2 alpha m+alpha^2 L^2 for
0<alpha<2m/L^2. Compatible feature fits are unique in the fiber. A projected
fixed point for inconsistent features need not fit them; full original
record acceptance, arithmetic allowances and outer-coordinate selection
remain separate. The general operator principle is the previously cited
Ryu/Boyd result; the new content is the source-specific reduction (7)-(10).

## 4. What independent ratio windows can and cannot establish

Suppose `|kappa_j-1|<=r_j` on the actual whole domain and `0<S_min<=S<=S_max`.
Set h=211/400, the existing per-rotor second-moment cap. Centering and
Cauchy-Schwarz give, for every direction x,

    x^T G_lambda x >= S_min*(gamma/2)||x||^2,
    error_variance <= S_max*h*sum_j(r_j^2)||x||^2,
    |x^T E_lambda x| <= sqrt(x^T G_lambda x * error_variance).

Therefore a sufficient test is

    eta^2=(S_max/S_min)*(211/(200 gamma))*sum_j r_j^2<1,
    m=(1-eta)*S_min*gamma/2.                           (11)

A finite upper bound is `L<=S_max*h*(3+sqrt(3 sum_j r_j^2))`.
The proof applies to both covariance and uncentered pieces. It is an exact
sufficient test, not the recommended loss of correlation for computation.

Using only the crude source execution constants (6), (11) requires
`sum r_j^2<48/(211*2^21)`, approximately1.085e-7. This is far too stringent
to advertise as a practical seven-degree certificate. The next implementation
must retain sharper source-weighted moment correlations or a common ratio
structure; merely replacing the old radii by separate global ratio bounds
and (6) would not rescue the proof.

In contrast, if kappa is exactly1, arbitrary source spread causes no problem
in (10). An abstract eight-row example has u_j=+/-7/10 independently, S=9
at the all-positive row and1 elsewhere, and kappa=1. Its centered matrix is
`(49/100)I+(49/200)11^T`, strictly positive. The old independent response
windows have relative radii4/5 and source radius4/5; using the admitted
gamma=18/25 and h=211/400 gives q^2=633/25>1. This exhibits an actual gain
from preserving shared response/source dependence. It is an abstract exact
control, not an optical response or an inference about actual seven-degree
condition numbers.

## 5. Positive scalar responses do not settle (10)

There is also an exact smooth nonoptical countermodel satisfying source
affinity, atan response, positive source derivative and positive effective
wedge derivatives throughout a small box. It shows that these structures
alone cannot prove any fixed-preconditioner strong-monotonicity theorem.

Use all eight rows `u=(7/10)*epsilon`, epsilon in{-1,1}^3. Put L=1/100 and
let I_kj be1 when epsilon equals either sign of the following column-j vector,
and0 otherwise:

    d1=(1,1,1), d2=(1,1,-1), d3=(1,-1,1).

Define the generic response by

    s_j=u_j v_j,
    beta_k(v)=sum_j [s_j+7 I_kj*s_j/(1+(s_j/L)^2)],
    G_k=1, W_k=atan(z+beta_k(v)).                      (12)

The ratio derivative is `kappa_j=1+7 I_kj*(1-t^2)/(1+t^2)^2`, t=s_j/L.
Since `(1-t^2)/(1+t^2)^2>=-1/8`, every kappa is at least1/8 globally.
Opposite rows have opposite beta and equal S, so the target mean0 has the
exact unsaturated source solution z=0 throughout the wedge box.

At v=0, the covariance matrix equals

    (49/100)[I+(7/4)A],
    A=[[1,1,1],[1,1,-1],[1,-1,1]].

A has eigenvalues2,2,-1, so the determinant is negative. At
`v=(L/(7/10),L/(7/10),L/(7/10))`, every t is+/-1 and every kappa is1;
the covariance matrix is a positive weighted Gram. The parameter box has
width only1/70 in each positive direction; all its formulas and endpoint
Jacobians use exact rational arithmetic.

These two determinant signs rule out ANY single nonsingular residual
preconditioner and fixed positive definite metric making this entire
generic map strongly monotone. A matrix with positive definite symmetric
part has positive determinant, while multiplication by the same fixed
preconditioner/metric cannot remove a sign change. The same obstruction
persists for the four-X moment map, and after adding an independent positive
Y source coordinate. A singular Jacobian necessarily occurs between the
two endpoints.

This is NOT a realizable native-prism counterexample. It is an explicit
counterexample to a proposed proof that uses only pointwise slope signs,
source affinity, atan monotonicity and the design Gram floor. The actual
canonical-prism relations might still enforce (10); no optical obstruction
has been proved. Conversely one must prove those additional relations,
rather than cite scalar Snell monotonicity as joint injectivity.
The eight-row cube also is not claimed to be a native 200-time sinusoidal
rotor sequence; it satisfies the abstract Gram and moment inequalities only.

## Evidence and next action

`experiments/seven_degree_source_covariance_2026_09_27.py` checks the free
derivative/block/Schur identities, exact seven-degree source envelope,
covariance lower-bound algebra and both generic examples. Its source-bound
report is under `experiments/results/universal_attack_2026_09_27/`.

The useful next kernel would enclose the ACTUAL ratios in (2), retaining
their affine z dependence and the same shared sample weights in (8), then
verify (10) for both clipped-source pieces. The old five-degree cover cannot
be relabeled as that certificate. Source positivity through seven degrees
is now proved for the new raw-mean readout; wedge covariance positivity,
general seven-degree inversion and the full18 goal remain open.
