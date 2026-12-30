# Clock-free geometric inversion of exact Snell curve germs

Research draft · 22 December 2026

[Graph evaluator and polynomial compiler](jets.py) · [Rate inverse](jets_rates.py) · [Rank certificates](jets_rank.py) · [Tests](test_jets.py) · [Optional uniform bounds](#optional-uniform-bounds)

## What the result says

Suppose we have an exact smooth piece of a scan. Near a point with nonvertical tangent write its observed shape as \(Y=g(X)\). The position, slope, curvature and higher **spatial** derivatives are available in principle from that shape. They need no clock. A jet of order \(m\) here means the value and the first \(m\) derivatives at one abscissa. A vertical tangent calls for exchanging the two coordinates.

For the [December coupled Snell model](../window_inverse_2026_12_22/README.md), with one free camera translation, the following results hold.

1. **Generic minimum count.** The value and the first 15 spatial derivatives at one regular point distinguish the minimum active count, on an open dense set of physical parameters for each fixed placement. For two versus one, order 11 already suffices. These numbers are sufficient orders. They are not claimed optimal.
2. **Generic local recovery.** With all three slots active, order 17 gives a locally unique inverse for the static hardware, anchor phase vectors, relative signed rates and registration. A generic such jet has only finitely many solutions after choosing the point as phase reference and fixing the common speed scale and reversal. For one and two active slots there are genuine geometric freedoms, detailed below. The corresponding reduced inverse is generically locally unique for each placement.
3. **Given the static configuration and phase vectors at the point**, the tangent generically recovers the rate ratios for two active wedges. For three, the tangent leaves a line of normalized rates, curvature generically leaves at most two points, and the third spatial derivative generically singles out the correct one. These are exact vector Snell statements.
4. **All regular local germs.** There is some finite derivative order that tests equality of any two admissible regular Snell germs. The Noetherian argument below does not require the generic rank tests. An [optional explicit bound](#optional-uniform-bounds) is enormous.

A germ means a sufficiently small piece through a chosen point. The count result assumes a positive-length analytic branch and exact shape information. A pixel cloud does not supply 15 exact derivatives. The proof does not infer unobserved endpoints, the number of times a path was traced or the duration. Even a full-rank inverse can be catastrophically ill-conditioned. The separate practical searches and their whole-window distance checks are needed for real pictures.

## 1. Algebraic graph equations for all three counts

At the anchor let \(A_i=(a_i,b_i)\) be the instantaneous two-component face tangent in physical slot \(i\). Use signed relative angular rates \(w_i\). The infinitesimal rotation operator is
\[
 D=\sum_i w_i(-b_i\partial_{a_i}+a_i\partial_{b_i}).
\]
Its output on any optical quantity is independent of an exposure schedule. On a regular \(X\)-chart, spatial differentiation along the trace is exactly
\[
                     \mathcal L=(DX)^{-1}D.
\]
A common nonzero rescaling of all \(w_i\), including reversal, leaves \(\mathcal L\) invariant. Choose its representative by \(DX=1\) at the anchor only. Physical speeds in turns per second are obtained by multiplying \(w_i/(2\pi)\) by any sufficiently small common positive factor. Zero rates on active faces are allowed.

The optical equation in each of the three slots uses incoming position \(P\), transverse optical momentum \(q\), glass index \(n\), face \(A\) and following distance \(G\). Start with \(P=B+6t\), \(q=t/\sqrt{1+\|t\|^2}\) for source offset \(B\) and launch slopes \(t\). Then
\[
\begin{aligned}
 H&=\sqrt{n^2-\|q\|^2}, & I&=H-A\cdot q,\\
 S&=\sqrt{I^2-(1+\|A\|^2)(n^2-1)},&
 K&=(n^2-1)/(I+S),\\
 E&=P+q(3+A\cdot P)/I,&
 q^+&=q+KA,\\
 P^+&=E+(G-A\cdot E)q^+/(H-K).
\end{aligned}
\]
Require \(H,I,S,H-K,3+A\cdot P,G-A\cdot E>0\) at the anchor. These strict guards persist on a neighborhood. Use the common gap for the first two distances and the screen for the last. The final \(P^+\) gives the registered output after adding a constant shift. Inactive index-one faces can be flattened because the two flight segments then combine into straight travel. Inactive flat glass of arbitrary allowed index is retained. Positive face magnitude and index above one define an active wedge.

Let \(c_j=g^{(j)}(X_0)/j!\) for \(j\ge1\). Set \(X_j=D^jX/j!\), \(Y_j=D^jY/j!\) and \(U=\sum_{j=1}^m X_j z^j\), using a **formal** indeterminate \(z\). The system is
\[
 X_1=1,\qquad
 \sum_{j=1}^m Y_j z^j \equiv \sum_{j=1}^m c_j U^j
                         \pmod {z^{m+1}}.
\]
The anchor fixes the camera shift directly. There is no fitted traversal, even spacing, latent time per point, integer frequency grid or winding cutoff. Taylor algebra is simply a way to evaluate repeated directional differentiation. For instance \(a_{i,j+1}=-w_i b_{i,j}/(j+1)\), \(b_{i,j+1}=w_i a_{i,j}/(j+1)\). Products are convolutions, and square roots and quotients have triangular coefficient recurrences with positive anchors. The composition identity is necessary and sufficient for the prescribed finite regular jet by the analytic inverse function theorem.

[The compiler](jets.py) introduces real variables for these operations, enforcing positive roots and nonzero division. It enforces the exact December bounds. On \(0\le r^2<1\), \(5(1-r^2)^2\ge4\) is the wedge cap. On \(|t|\le 1/25\), \(\mathop{\rm Re}(1+it)^{45}\ge0\) is the two-degree launch cap, since \(45|\arctan t|<\pi\). It counts active faces in one formula without assuming their placement. Real algebraic decision and solution-set decomposition apply to finite algebraic coefficient inputs. The command accepts rational Taylor coefficients as decimal numbers or fraction strings and emits SMT-LIB. Actual elimination with free hardware can be very expensive. Even a raw fixed-input query reached its short process deadline during development. An underdetermined jet match alone does not verify an entire trace.

## 2. Constructive rate elimination

Fix all nonrate data at the anchor. Let \(J\) be the screen Jacobian with respect to active phase angles in radians. The first two constraints are linear,
\[
                   Jw=(1,c_1)^{\mathsf T}.
\]
An inconsistent system rules out this anchor. A consistent system has rank at least one. Hence for one through three active slots its solution space is \(w=w_0+Nu\) with at most two free scalar coordinates \(u\). In particular a rank-two two-active map gives one normalized rate vector.

The coefficient equation at order \(j\) has total degree at most \(j\) in the remaining coordinates. Indeed \(D^j\) is homogeneous of degree \(j\) in the rates and the degrees in every composition term sum to \(j\). For three active phases of rank two, curvature yields a polynomial of degree at most two on a line. The third order yields one of degree at most three. Division of the cubic by the quadratic gives a linear remainder generically. At consistent data its unique zero is the missing parameter. A nonzero leading quadratic coefficient and nonconstant remainder are open dense conditions on the physical chart since both hold at the exact witness checked below. The coefficients are analytic away from chart pivots, and clearing denominators gives the same analytic nonvanishing argument as in Section 4.

[The implementation](jets_rates.py) accepts a rational anchor with rational positive radical values. It discards supplied rates, checks the static prior, evaluates the linear system and constructs residual polynomials for all supplied derivative orders. In one free dimension the gcd and Sturm count characterize all real roots including multiplicities counted once. For a rank-one three-active anchor it can return a bivariate polynomial system convertible to a real-algebraic query. The same mathematical method applies over real algebraic fields. The implementation raises on irrational rational-chart radicals, so those inputs require the more general algebraic formulation.

| Result | Meaning at the chosen anchor |
|---|---|
| EMPTY | No normalized rates fit the supplied coefficients. |
| POINT | The vector in origin is the unique normalized rate. |
| AFFINE | All vectors origin plus linear combinations of the basis work. |
| ROOTS | Use each real root of the ascending coefficient polynomial as the multiplier of the one basis vector. |
| BIVARIATE | Two residual coordinates remain. Only those satisfying all returned polynomial equations work. Use **decide_bivariate** for exact existence and one algebraic vector. |

The optional SymPy backend also decides the two-dimensional residual. Take the rational square-free part of the sum of squared residuals, which preserves the real zero set. Shear the first variable by an integer multiple of the second until the highest power of the second has constant nonzero coefficient. At most the total degree many integers can annihilate the highest homogeneous part after substitution. The projection of the zero set onto the first variable is then closed by local uniform root bounds. Test the fiber at zero. If it is empty and any solution exists, a nearest boundary value of the projection exists. The second-variable derivative must vanish there by the implicit function theorem. The resultant against that derivative is a nonzero polynomial in the first variable by square-freeness and the constant leading coefficient. Isolating its real roots and testing those fibers by real algebraic root isolation completes the decision. The backend was exercised with SymPy 1.14. A symbolic exception or resource stop gives no exclusion.

## 3. Upper bounds on geometric dimension

Fix a physical placement of \(k\) active slots. Before normalization there are \(3k+11\) parameters. These comprise two face components and one rate for each active slot, all three indices, two distances, two source position coordinates, two launch slopes and two camera shifts. Setting the reference position at the observed abscissa eliminates one shift. Normalizing \(DX\) eliminates one common rate multiplier. This leaves \(3k+9\) dimensions before any further geometric freedom.

A flat plate before the first active slot affects only the two-component position incident on that slot. The incoming transverse momentum depends only on the launch. Each such upstream index can therefore be absorbed in the unknown incident position. This reduces dimension even when physical bounds restrict which incident positions occur. With a single active slot, all air distances following the active exit contribute only through their sum, because the air slope between flat plates is unchanged. Its total nominal distance is \(d+(3-i)g\) for active slot \(i\). The gap's upstream effect is already included in incident position. This removes one more dimension. Each downstream glass index is retained. Two downstream flat plates may be exchangeable as a discrete ambiguity.

## 4. Exact lower bounds and what they imply

Allow an arbitrary infinitesimal change of settings \(p\). At a fixed abscissa the variation in the graph is
\[
 \delta g=\delta Y-\frac{DY}{DX}\delta X .
\]
Multiplying by \(DX\) and changing from spatial displacement to formal Lie series both give invertible triangular operations on Taylor coefficients because \(DX\ne0\). Thus the rank of rows zero through \(r-1\) of
\[
        W_j=(DX)\,\partial_{p_j}Y-(DY)\,\partial_{p_j}X
\]
is exactly the rank of the graph jet map at that abscissa. This permits use of the full redundant parameter list. Variations at fixed abscissa of a redundantly anchored curve correspond locally to the normalized chart by shifting phase reference along the orbit and rescaling all rates. Conversely, every normalized chart variation is a variation of the original settings.

[The rank script](jets_rank.py) gives one rational construction for every nonempty active subset of the three physical slots. All radial roots at the anchor are rational by construction. Pick rational unit air vectors by stereographic projection and let \(n+H\) be a rational positive scalar, with \(n-H=\|q\|^2/(n+H)\). Choose the face as \((q^+-q)/(H-Z)\), where \(Z\) is the desired outgoing air axial component. The script checks the positive optical roots, travel and prior inequalities with fractions. The source slopes are below 0.03 and wedge tangents below 0.3, strictly inside the physical caps. The rates are signed radians in one common unit.

The resulting Taylor and first parameter derivatives are rational by the product, inverse and positive-root recurrences. Reduction modulo the prime 1000003 commutes with every operation because denominators are checked invertible. The script also checks primality by trial division. A nonzero reduced determinant proves a nonzero real determinant. The following table uses the first \(r\) normal-variation rows, with columns chosen by the deterministic pivot order in the script. The determinant refers to this normal matrix before conversion back to spatial derivatives.

| Active physical slots | Upper dimension | Certified rank \(r\) | Order \(r-1\) | Determinant mod 1000003 |
|---|---:|---:|---:|---:|
| 1 | 11 | 11 | 10 | 234844 |
| 2 | 10 | 10 | 9 | 783419 |
| 3 | 9 | 9 | 8 | 936061 |
| 1, 2 | 15 | 15 | 14 | 910747 |
| 1, 3 | 15 | 15 | 14 | 24866 |
| 2, 3 | 14 | 14 | 13 | 141206 |
| 1, 2, 3 | 18 | 18 | 17 | 146991 |

**Why one nonzero minor per placement suffices.** The analytic continuation across the sign of travel has uniform positive angular margins throughout the December box by the [optical bounds](../realizability_2026_12_22/check_transfer.py). The face-vector punctured disks, static interior ranges and unrestricted signed rate coordinates form a connected ambient domain even before we restrict to the strictly valid anchor. The displayed minor is analytic there. Its nonzero set is dense by analytic continuation. The condition \(DX\ne0\) follows on an open dense set by the same argument. Restriction to any open admissible region preserves density. These functions of the anchor chart are also semialgebraic. Boundary strata, exceptional alignments, co-rotation and collisions are not covered by a generic assertion.

**Local and finite recovery.** Use the reduced parameters from Section 3, eliminating upstream redundancy, one shift and one rate scale. For the fixed abscissa this gives a semialgebraic domain of dimension at most \(r\), covered by finitely many coordinate charts. The rank certificates saturate the bound. At full rank the inverse function theorem gives local uniqueness in the reduced coordinates. By semialgebraic dimension of fibers, the subset of the \(r\)-dimensional jet image with positive-dimensional reduced fibers has dimension below \(r\). Outside this subset each fiber is finite, since a zero-dimensional semialgebraic set is finite. Thus for a generic scanner in each fixed placement the reduced candidates for that placement form a finite set. For all three active there is only one placement, and the only continuous freedoms removed are the reference point on the path and common rate scale. No global uniqueness of these finite branches is asserted.

**Generic minimum count.** Compare geometric jets at one abscissa across all placements. Every one-active image has dimension at most 11, even after taking semialgebraic closure. Every two-active placement has full row rank through order 11, giving dimension 12 at that order. Hence generic two-active data miss the entire closure of the one-active jet image. Similarly the combined one- and two-active image has dimension at most 15, while three-active jets have dimension 16 through order 15. Preimages of the lower-dimensional closed exceptions under a full-row-rank map have empty interior and lower dimension. Thus testing the smallest positive count compatible through order 15 is sufficient for a generic exact scanner in any placement. A three-active germ has an order-17 local inverse, even though distinguishing it from lower counts requires only the order-15 argument.

A stall in a competing lower-count scan does not invalidate this exclusion. Translate nearby graph points horizontally to the common abscissa in the jet comparison, which is allowed by free registration. If a continuous analytic competing trace covered the observed graph piece, it would yield regular points matching a subarc arbitrarily near the anchor. Indeed the analytic scalar \(Y-g(X)\) on a local chart vanishes identically on a branch whenever there are infinitely many distinct coincidences accumulating there. Compactness of the competing interval gives such an accumulation, and a nonconstant analytic abscissa has isolated stationary points. The target jet would then lie in the closure of lower-count regular jets, already excluded. The argument concerns coverage of a genuine analytic arc, not a finite list of points.

## 5. Finite regular-germ equality, including exceptional parameters

Take two scanners in a common regular chart. Lift each into a polynomial ring by adjoining optical radicals, reciprocals of every denominator, and the reciprocal of \(DX\). The infinitesimal rotation \(D\) acts polynomially in the lifted coordinates. For a square root \(h^2=f\), differentiation uses \((Df)/(2h)\), and \(D(h^{-1})=-h^{-2}Dh\). The direct triangular optical construction thus closes under differentiation with finitely many variables. Repeat for the reciprocal of \(DX\). This gives a polynomial derivation representing spatial differentiation along each valid lift.

On their product let \(V=\mathcal L_1+\mathcal L_2\), \(h=Y^{(1)}-Y^{(2)}\), matching the independent coordinate at the anchor. The polynomial ideals
\[
              (h)\subseteq(h,Vh)\subseteq(h,Vh,V^2h)\subseteq\cdots
\]
stabilize. One membership \(V^{M+1}h\in(h,\ldots,V^Mh)\) is sufficient since the ideal is then invariant under \(V\). Polynomial ideal membership gives a terminating way to obtain some such \(M\), and one can include static parameters as constant variables. Equality through order \(M\) implies equality of every higher derivative and thus of analytic germs. An explicit independent bound and the singular one-sided argument are in [the appendix](#optional-uniform-bounds). This is a theorem about comparing two Snell germs or recovering one under a model promise. A general analytic input can agree to any prescribed finite order and then depart.

## Reproduction

~~~powershell
python -B -S -m research.full18.geometric_inverse_2026_12_22.jets_rank
python -B -m unittest research.full18.geometric_inverse_2026_12_22.test_jets -v
python -B -S -m research.full18.geometric_inverse_2026_12_22.jets coefficients.json --count 3
~~~

The coefficient file is a JSON array of rational spatial Taylor coefficients starting at degree one. For example, a tangent with slope zero and second derivative −1/2 starts with [0,"-1/4"]. Order 17 asks for 17 entries. The rank and rate kernels use Python's standard library except for the optional bivariate decision. The tests also compare directly against the existing floating coupled Snell forward evaluator when its dependencies are available.

An exact reconstruction check can be run entirely with rational arithmetic.

~~~python
from research.full18.geometric_inverse_2026_12_22 import jets, jets_rates, jets_rank

settings, _, _ = jets_rank.witness((1, 2, 3))
anchor, dx, coefficients = jets.graph(settings, 3)
static = {k:v for k,v in settings.items() if not k.startswith("w")}
for order in (1,2,3):
    result = jets_rates.rates(static, coefficients[:order])
    print(order, result["status"], result.get("real_count"))
assert result["origin"] == tuple(settings[k]/dx for k in result["slots"])
~~~

The three outcomes are an affine family, two real roots and one exact normalized rate vector. The procedure assumes static data for this constructive step. The broader jet-rank theorem and full polynomial compiler allow the static data to be unknown.

## Optional uniform bounds

These mathematical bounds are separate from the rank and rate proofs. They concern a local branch at a strictly valid anchor. There is no assertion of a feasible numerical order, or of consistency across distant visits to the same point.

### A polynomial lift in eight dimensions

Fix real hardware, registration, anchor face vectors and rates as constants. Use three relative half-angle variables \(t_i\), initially zero, with \(D t_i=w_i(1+t_i^2)/2\). Write \(d_i=1+t_i^2\). The rotating face is \(A_i/d_i\), where now \(A_i\) denotes the polynomial numerator obtained by applying the matrix with rows \((1-t_i^2,-2t_i)\), \((2t_i,1-t_i^2)\) to the anchor face.

Adjoin \(K_1,H_2,K_2,H_3,K_3\), with \(H_1\) constant. Entering slot \(i\), the transverse momentum is \(N/D_i\) with
\[
 D_i=\prod_{j<i}d_j,\qquad
 N=q_0D_i+\sum_{j<i}K_j A_j D_i/d_j .
\]
The respective degree bounds on \(D_i,N\) are \(2i-2,2i-1\). Put \(U_i=H_i d_iD_i-A_i\cdot N\). The equations are
\[
 (H_i^2-n_i^2)D_i^2+N\cdot N=0\quad(i>1),\qquad
 d_iD_i[(1+r_i^2)K_i^2+n_i^2-1]-2U_i K_i=0
\]
where \(r_i\) is the fixed face magnitude. In triangular order the degrees are bounded by \(4,6,6,10,8\). The five-by-five Jacobian in the adjoined variables is triangular with nonzero diagonal \(2H_iD_i^2\) at glass equations and \(-2d_iD_i S_i\) at kick equations. Thus the chosen branch is locally complex analytic.

Writing these equations as \(C(t,u)=0\), the polynomial field
\[
 V_t=(\det C_u)Dt,\qquad V_u=-\operatorname{adj}(C_u)C_tDt
\]
preserves all equations and follows the original trajectory up to a nonvanishing analytic change of parameter. Its degree is at most \(2+\sum(\deg C_i-1)=31\).

Position has numerator and common denominator degrees at most 36. Indeed an entering position \(M/R\) with both degrees at most \(p\) gives exit point
\[
 E=M/R+(3d_iR+A_i\cdot M)N/(R U_i)
\]
of degrees at most \(p+2i+1\). The next entrance adds
\[
            (Gd_i-A_i\cdot E)N_{\rm next}/[d_i(H_i-K_i)D_{i+1}] .
\]
Here \(\deg N_{\rm next}\le2i+1\). Using the denominator of \(E\) in common yields degrees at most \(p+4i+4\). Starting at zero gives \(8+12+16=36\). Registration preserves the bound. All denominators are nonzero locally.

### A bound for every regular graph comparison

On two copies of this lift write \(X_i=B_i/Q_i,\ Y_i=C_i/Q_i\). Then \(L_i=Q_i V_i B_i-B_i V_iQ_i\) has degree at most \(36+35+31=102\). The product field
\[
 W=(Q_1^2 L_2 V_1,\ Q_2^2 L_1 V_2)
\]
has degree at most \(72+102+31=205\). Both abscissae have the same derivative \(L_1L_2\), nonzero at regular anchors in this chart. The polynomial \(C_1Q_2-C_2Q_1\) has degree at most 72. Its vanishing order along the product trajectory equals the order of contact of the two graphs at their common abscissa.

[Gal Binyamini, *Multiplicity Estimates: a Morse-theoretic approach*, Corollary 1, page 4](https://arxiv.org/pdf/1406.1858#page=4) bounds finite multiplicity along a nonsingular polynomial field of degree at most \(\delta\) in complex dimension \(n\) by \(2^{n+1}(d+(n-1)(\delta-1))^n\) for polynomial degree bound \(d\ge n-1\). Taking \(n=16,\delta=205,d=72\), agreement through order
\[
                       2^{17}(72+15\cdot204)^{16}
\]
forces graph germ equality. This worst-case theoretical bound of about \(1.12\times10^{61}\) is independent of windings. The low-order rank theorem is a different, generic local statement.

### One-sided germs at a stall or cusp

At a singular visit, either coordinate germ can be tested for constancy through order \(C_*=2^9(36+7\cdot30)^8\), by the same corollary applied to a single lifted field and the numerator of the coordinate minus its value. A stationary lifted field gives a constant path directly. A point germ is immediate. Otherwise choose a nonconstant projection \(X\). A competitor constant in that projection cannot match the branch.

For each side with projection order \(m\le C_*\), write \(X-X_0=\sigma s^m\) with \(\sigma=\pm1\) and \(s\ge0\). From any oriented local parameter \(t\ge0\) pointing into that side, take \(s=t[\sigma(X(t)-X_0)/t^m]^{1/m}\) with positive root at zero. This is a locally invertible analytic change. The ordinary expansion of \(Y-Y_0\) in \(s\) describes the one-sided shape. Each finite list is algebraic in a finite optical jet after the sign and root choices. Equality requires common position and sign.

Compare two such branches with orders \(m_1,m_2\) and common sign. Set \(l=\operatorname{lcm}(m_1,m_2)\) and substitute \(s_i=z^{l/m_i}\). On a complex bidisk with independent parameters of the two lifted flows, their sixteen coordinates constitute a Noetherian chain of degree at most 31. Each block differentiates by its own polynomial field in one variable and by zero in the other. The numerator differences
\[
       F=B_1Q_2-B_2Q_1,\qquad G=C_1Q_2-C_2Q_1
\]
have degrees at most 72. The locus \(F=0\) is locally \(s_1^{m_1}=s_2^{m_2}\). The chosen branch \(s_i=z^{l/m_i}\) is injective away from zero because its exponents are coprime. Other complex branches meet it only at the origin.

If the first differing dependent-coordinate coefficient is at order \(b\) in \(z\), then \(G\) has order \(b\) on this branch by nonvanishing of the denominator product. Consequently \(F=0,\ G=y\) has \(b\) isolated solutions on this branch converging to zero for generic small nonzero \(y\), counting multiplicity. This follows by taking a local analytic \(b\)-th root of the unit multiplying \(z^b\). Other branches on which \(G\) vanishes identically are harmless.

[Gal Binyamini and Dmitry Novikov, *Multiplicities of Noetherian deformations*, Definition 4 and Theorem 1, pages 4–5](https://arxiv.org/pdf/1406.5959#page=5) bound the number of isolated intersections converging in precisely this deformation. Their chain length is 16, base dimension 2, chain degree at most 31, equation and deformation degrees at most 72. Hence
\[
 b\le M(16,2,31,72)\le (72\cdot18)^{16\cdot18^{43}} .
\]
Under an exact one-sided Snell model promise one may use the coordinate \(|X-X_0|^{1/L}\), \(L=\operatorname{lcm}(1,\dots,C_*)\). Agreement through \(L\) times the displayed bound suffices since \(l\) divides \(L\). Matching the finite expansions by triangular series arithmetic and positive roots gives a finite real algebraic test for algebraic coefficients. Compare two-sided local images by matching each one-sided branch in both directions. A branch covered by a finite union of such graphs must agree with one of them, since otherwise first nonzero differences preclude equality sufficiently near the anchor.

These singular and worst-case expansions are mathematical reductions using the cited external results. They have no implementation here. The executable compiler uses regular graph charts.
