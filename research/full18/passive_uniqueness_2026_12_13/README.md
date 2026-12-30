# How many passive positions identify an ordered three-prism scanner?

December 13, 2026. Research proof for the coupled vector Snell model. The argument below addresses the [dominant-collision question left open in October, §5](../theory/physical_domain_contraction.md). The proof is new work in this repository and should be checked independently. The arithmetic certificates check determinants and the fold calculation. The mathematical argument is written out below and in the linked notes.

## Result

**Theorem 1.** Observe the two coordinates of one screen at \(k/20\) seconds, \(k=0,\ldots,16\). For a generic physical three-prism scanner, those seventeen exact positions uniquely determine all eighteen native parameters among **all** physical scanners in the prior. This includes the physical order of the prisms. It follows in particular for the original 200-position protocol. The theorem holds separately for

- the [October prior](../REPORT.md), including signed wedge angles and the narrow phase interval, and
- the [December prior](../proof_search_2026_12_03/TARGET.md), including indices down to one, nonnegative wedges, and phases modulo a full turn.

The optical assumptions are the given flat entrances, 3-unit axial vertex thicknesses, common gap, 6-unit source distance, positive forward transmission and sequential traversal **at the sampled orientations**. No motor readings, calibration box, second plane, assumed spectral separation or continuous-time observations enter the theorem.

**Generic** means off a closed lower-dimensional exceptional set in the exact record image, or off a lower-dimensional set of generating parameters. In algebraic charts each exception can be taken semialgebraic of dimension at most 17, versus dimension 18 of the model. The alternative explanation is unrestricted, including singular points and prior faces. The proof does not classify a particular record as generic.

**Stronger algebraic statement.** There are rational functions of the observed coordinates alone for the three squared indices, the three initial face-slope vectors, the three sampled rotation matrices, the gap, the screen distance, the transverse entry point and the two-component ray slope just inside prism 1. These are functions on the model image. The native conversion below uses positive roots and angular readout. A [construction by polynomial identities](construction.md) shows that the first nine paired positions plus **one linear combination** of the remaining coordinates suffice if the combination is chosen generically in advance. This is a compression of the seventeen exposures.

**Other clocks.** For [any seventeen distinct real times](clocks.md), the ordered sampled face vectors and the same nonrotating quantities are generically determined. The only remaining speed/phase choices are exact clock aliases. The rational reconstruction applies to schedules on a common clock. The general real-time argument uses definability with restricted analytic functions.

**Theorem 2. Ten is the minimum number of exposures for generic global identification when the times can be designed in advance.** This statement is for one ordered three-prism scanner, one two-coordinate detector and fixed times independent of the unknown scanner.

| Exposures | Exact conclusion |
|---|---|
| Eight or fewer | Fewer than 18 scalar measurements. A generic fiber has positive dimension. |
| Any nine distinct times | The Jacobian generically has rank 18, yet [an open set of records has at least two regular physical explanations](fold.md). No nine-time schedule gives generic global uniqueness. |
| Any nine distinct times and a freely timed tenth | In a bounded interval, [all but finitely many choices of the tenth time](extra_exposure.md) give generic global uniqueness. A generic fixed scalar projection of the tenth position suffices as well. |
| Seventeen distinct times | The only generic ambiguities are exact clock aliases. There are none on the original consecutive 20 Hz clock. |

This leaves open whether ten **consecutive** readings on the original clock suffice. The seventeen-position result needs no generic choice of schedule. A double explanation on an open set for nine exposures does not mean that every nine-position record has two explanations.

The lower and upper bounds have different mechanisms. With nine positions, the map from eighteen parameters to eighteen coordinates folds back on itself. On one side of the fold two regular scanners give exactly the same data, even with all wedges active and all speeds distinct. For the upper bound, the seventeen-position theorem supplies a way to separate any two remaining generic candidates as functions of time. Algebraic continuation and a dimension argument then show that one extra time can be fixed in advance for generic scanners. The additional time need never be chosen by comparing example scans.

| Question | Conclusion |
|---|---|
| Can a different regular scanner produce exactly the same passive data on a full-dimensional family? | No. This is the new step beyond generic finite fibers. |
| Can two scanners agree on special strata? | Yes. An air element has invisible rotation. At axial incidence through the first vertex the first glass and wedge can have exactly the same net deflection. |
| Does a small bounded position error imply small hardware error? | At each generic exact record, asymptotically, with a record-dependent constant. No useful uniform noise floor follows. |
| Can the inverse now be evaluated quickly on noisy workpieces? | No runtime claim. The polynomial construction has a very large degree bound. The general practical two-sided feasibility problem remains open. |

## 1. Why the clock matters

Let \(F\) be the finite record, \(J\) its Jacobian, \(D\) the diagonal operator multiplying each pair by its row number, and \(W=\operatorname{im}J\). In radians write \(\phi_j\) for starting phase and \(\omega_j\) for advance per row. The simple identity
\[
             J_{\omega_j}=D J_{\phi_j}
\]
has an unexpectedly strong converse. The [rank proof](rank_bridge.md) gives
\[
       \dim W=18,\qquad \dim(W+DW)=33,\qquad
       \{w\in W:Dw\in W\}=\operatorname{span}\{J_{\phi_j}\}_{j=1}^3 .
\]
The clock thus singles out the three phase variations **from the tangent space of the image**. The proof uses the exact model. A small-wedge limit proves nonvanishing of one minor and imposes no small-wedge restriction on the theorem.

Suppose an alternative explanation persists as the scanner varies over an open set. The two tangent images coincide. Therefore the change of scanner coordinates takes phase variations to phase variations, and by the same clock identity takes speed variations to speed variations with the very same matrix. In local angles it has the form
\[
          h'=G(h),\qquad \phi'=C\phi+\delta(h),\qquad
          \omega'=C\omega+\sigma(h),
\]
where \(h\) consists of the twelve other parameters. Algebraicity in circle coordinates forces \(C\) to be a constant invertible rational matrix. At each observed row, varying the three phases in the hypothetical family now gives a functional identity in the three instantaneous angles. This step applies to a family of putative duplicates. An isolated equality of seventeen positions is never extrapolated to unmeasured times.

## 2. Why the optics fix the order

The [optical rigidity proof](optical_rigidity.md) shows that such a functional identity fixes the actual ordered faces and all the nonrotating quantities listed above. Its crucial step uses a position identity at the last tilted face. Write \(p,q\) for the entrance point and incident transverse direction cosine, \(H=\sqrt{n^2-q^2}\), \(r=q/H\), \(u\) for face slope and \(Z\) for outgoing axial direction cosine. Then the screen point is
\[
   c+\frac{d-u\cdot c}{1-u\cdot r}\,(H/Z-1)(r+u),
                  \qquad c=p+(3+d)r .
\]
As the last rotor moves with the earlier ones fixed, this point lies on a line with rational coefficients in that rotor. If a competing change of coordinates made this motion involve an earlier rotor, two successive independent square roots would force both \(q\) and \(u\) parallel to the same direction. That is impossible generically. The last axis is therefore intrinsic.

The line directions and the four branch points of the remaining quadratic function identify the last glass and face up to algebraic signs. The recovered incoming direction then identifies the second and first angular stages. Actual surface intersections and the common gap remove the spatial signs. This proof uses the full coupled finite-angle equations. It applies over complex algebraic germs and permits different root choices across exposures.

## 3. Passing from persistent duplicates to rational identities

Here are the details making the generic conclusion global. Use circle variables for phases and advances, signed tangent slopes, and algebraic coordinates for the beam. Keep the internal ray quantities in the graph, with the same entrance data and first internal momentum at every row. Take the complex Zariski closure \(\Gamma\) of the connected strict physical graph and let \(Y\) be its record image closure. The two prior interiors can be included in a common connected signed-angle domain with \(n_j>1\), positive distances and arbitrary phases. The reverse-order wedge contraction in [the rank proof, §4](rank_bridge.md) supplies connectedness. Irreducibility follows by the analytic identity principle. Algebraicity over the 18 parameters and rank 18 give
\[
        \dim \Gamma=\dim Y=18,\qquad
        \mathbb C(Y)\ \subset\ \mathbb C(\Gamma)
             \quad\text{finite and separable}.
\]
Equivalently, away from a proper algebraic subset the map is a finite union of local holomorphic sheets. These statements use the component containing the physical graph. No arbitrary extra component introduced by clearing a denominator is needed.

Take any two such sheets. The [complex rank bridge, §6](rank_bridge.md) produces the functional identity in §1 at **each** observed row, since both points avoid the rank and coordinate defects generically. Both sides are generic separately. The optical lemma applies to that identity on each row. Consequently any two points of a generic complex fiber agree in
\[
     G_j=n_j^2,\quad p_0,\quad r_1=q_0/H_1,\quad g,d,\quad
                           u_j(k)\quad\text{for each }j,k .       \tag{1}
\]
The root signs used in deriving (1) need not be shared between different rows. The conclusion concerns actual face vectors and ratios unchanged by those signs.

For each scalar \(f\) in (1), all its conjugates over \(\mathbb C(Y)\) coincide. Indeed each field embedding into an algebraic closure is realized on the generic fiber, or equivalently on a local sheet over a small regular open set. In characteristic zero a separable minimal polynomial with only one distinct root has degree one. Hence \(f\in\mathbb C(Y)\). Real rational formulas follow by taking the real part after clearing a denominator with its complex conjugate. [The construction](construction.md) also gives rational-number coefficients.

**Why singular competitors are covered.** Write each formula as \(f=P_f(y)/Q_f(y)\) with \(Q_f\) nonzero on a dense open of \(Y\). The identity \(Q_f(y)f=P_f(y)\) holds on the entire physical graph by polynomial continuation. In coordinates with \(r_1\) retained it is a polynomial identity there. Strict prior faces, including \(n_j=1\) when allowed, follow by continuity from the enlarged strict chart. Thus if the denominators are nonzero at a record, *every* compatible scanner has the listed values. No regularity of an alternative is needed. The same identities hold at limits of physical solutions with bounded ray coordinates.

Discard the common exceptional locus where any required denominator vanishes or any recovered face vanishes. The finite product of these tests is generically nonzero. Its zero set, relative to the model image, is closed of dimension at most 17. Its pullback to the physical parameters has dimension at most 17 by the same nonvanishing and connectedness, adding prior faces if necessary. All assertions on dimension here refer to algebraic charts. Their smooth conversion to native units preserves dimension.

## 4. Physical readout

For \(j=1,2,3\) return \(n_j=\sqrt{G_j}\) and the oriented initial slope \(u_j(0)\). The angle magnitude is \(\arctan\|u_j(0)\|\). In the October phase sector the sign is fixed by the sign of the horizontal component. Read the phase of the resulting positive unit direction after dividing by the signed tangent. In the December convention take the nonnegative wedge and the argument of the actual vector modulo one turn. The step is obtained rationally as
\[
  (\cos\omega_j,\sin\omega_j)=
  \frac{\big(u_j(0)\cdot u_j(1),\ [u_j(0),u_j(1)]\big)}
       {u_j(0)\cdot u_j(0)} .
\]
The prior \(|N_j|\le3.5\) Hz on a 20 Hz clock makes the principal argument unambiguous, with \(N_j=20\omega_j/(2\pi)\). No sorting is performed. For the source use
\[
  s=\frac{\sqrt{G_1}\,r_1}{\sqrt{1-(G_1-1)\|r_1\|^2}},\qquad
  \beta_i=\arctan s_i,\qquad b=p_0-6s .
\]
Indeed \(H_1^2=G_1/(1+\|r_1\|^2)\), \(q_0=H_1r_1\), and \(s=q_0/\sqrt{1-\|q_0\|^2}\) on the forward branch. Thus no rationality of the native source offsets, angles, or glass indices themselves is presumed. Together with \(d,g\), this proves Theorem 1.

For a schedule \(t_i=t_1+\Delta k_i\) with 17 distinct integer ticks or more, use the [Taylor determinant](clocks.md) in place of the consecutive-grid determinant. At 35 times or more [§3a of the rank proof](rank_bridge.md) also gives a proof without modular arithmetic. Equations (1) still recover every sampled face. Write \(m=\gcd_i |k_i-k_1|\). Two nonzero rotating faces can agree precisely when their full slope vectors match at \(t_1\) and \(\Delta m (N'_j-N_j)\in\mathbb Z\). This follows from Bézout's integer identity applied to the tick differences. Keep all such choices consistent with the prior. The equally spaced original clock admits only the zero difference.

## 5. What this gives at positive error

Let \(y_*=F(\theta_*)\) be a generic exact record with an interior physical scanner. Use native coordinates, locally unwrapping phase, and write \(J_*=D_\theta F(\theta_*)\) in those units. Let \(\Delta_j(\epsilon)\) denote the **full-prior** width of parameter \(j\) among all systems satisfying \(\|F(\theta)-y_*\|_\infty\le\epsilon\). Then
\[
 \begin{split}
 \kappa_j&=\max_{\|J_* h\|_\infty\le1}|h_j|
        =\min_{J_*^T\lambda=e_j}\|\lambda\|_1,\\
 \Delta_j(\epsilon)&=2\kappa_j\epsilon+O_{\theta_*}(\epsilon^2).
 \end{split}                                                     \tag{2}
\]
The sharp unrestricted minimax radius in native maximum norm is \(\epsilon\max_j\kappa_j+O_{\theta_*}(\epsilon^2)\).

The new point relative to the [earlier local sensitivity result, §8](../theory/parametric_noise_inverse.md) is global exclusion. The rational identities and smooth readout give one smooth inverse on a neighborhood of \(y_*\) restricted to model records. Every compatible scanner is consequently \(O(\epsilon)\) from \(\theta_*\), even when the physical domain is not closed. Taylor's formula puts its scaled displacement in \((1+O(\epsilon))\{h:\|J_*h\|_\infty\le1\}\). Conversely shrinking this bounded polytope by a factor \(1-C\epsilon\) makes all its displacements feasible by the same quadratic remainder and interior margins. Linear programming duality and central symmetry now give (2).

For a record already displaced from \(y_*\) by at most \(\epsilon\), any fitting scanner lies in the \(2\epsilon\) band about \(y_*\). The full diameter can also be bounded by \(2\kappa_j\epsilon+O_{\theta_*}(\epsilon^2)\) by subtracting the expansions of any two fits. The matching lower bound in (2) assumes exact centering. No statistical model is used. None of these asymptotics provides an evaluated threshold for the bench scatter or for a particular record.

## How to check this work

The [December 22 Lean checks](lean/README.md) prove generic local identification for the actual three-prism scanner at 20 Hz. On an open dense subset of the strict 17-exposure domain with indices above one, the native Jacobian has rank 18, the clock-augmented matrix has rank 33, and the first nine exact positions identify all 18 parameters within a neighborhood. The proof also establishes a prime ideal of complex polynomial relations for the encoded physical graph. **The global conclusion of Theorem 1 remains open in Lean.** The remaining steps include the function-field comparison of competing scanners, the optical hypotheses on their rotor slices, and specialization to all allowed competitors.

1. [Rank bridge](rank_bridge.md) gives the minor and a second analytic proof for 35 samples. Run the exact coefficient check from the repository root with
   ~~~sh
   python -B research/full18/passive_uniqueness_2026_12_13/check_rank_bridge.py
   python -B research/full18/passive_uniqueness_2026_12_13/check_jet_rank.py
   python -B research/full18/passive_uniqueness_2026_12_13/check_fold.py
   ~~~
2. [Optical rigidity](optical_rigidity.md) proves the moving-slice radical, line, angular and spatial arguments.
3. [Polynomial construction](construction.md) gives a finite way to obtain the rational functions. Their size remains a computational question.
4. [Arbitrary clocks](clocks.md), [one extra exposure](extra_exposure.md) and [independence of the sampled roots](independent_roots.md) give the upper bounds on exposure counts.
5. [The nine-exposure fold](fold.md) proves the lower bound.

The December one-screen measured feasibility target, the earlier independent-axis numerical model and the controlled two-screen protocol are distinct questions. No measured scan, synthetic workpiece, or recovery campaign was used here. For a separate deterministic approximation and exclusion result at finite error see [the uniform spectral and cancellation bounds](../positive_majorant_2026_12_13/README.md).

The background results about definable dimension are standard in o-minimal geometry, as in Lou van den Dries, *Tame Topology and o-minimal Structures* (1998). The curve argument uses the basic fact that a nonconstant meromorphic function on a compact Riemann surface is a finite branched cover, as in Rick Miranda, *Algebraic Curves and Riemann Surfaces* (1995). For the field argument, the only conjugacy property required is that embeddings of a finite separable extension into an algebraic closure distinguish every element outside the base field.
