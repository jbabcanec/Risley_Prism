# Any seventeen distinct exposure times

December 13, 2026 · Extension of the [rank bridge](rank_bridge.md) to irregular clocks

**Statement.** Fix a finite schedule \(t_1,\ldots,t_m\) containing at least seventeen distinct real numbers. Assume the physical model and either bounded prior of the [main theorem](README.md). Write the screen record as
\[
 F(h,\phi,\Omega)_i=f_h(\phi+t_i\Omega),
 \qquad \Omega=2\pi N,
\]
where \(N\) is in turns per unit time. Use \(J=DF\) and let \(D\) multiply both coordinates of row \(i\) by \(t_i\). Generically,
\[
 \operatorname{rank}J=18,\qquad
 \operatorname{rank}[J,DJ]=33.
\]
The exact record generically determines the three ordered face vectors **at every sampled time**, all indices, both distances, the incoming beam and its source offset. The remaining freedom is exactly the clock aliases in Section 4. In particular, if two nonzero time differences from the same sample have irrational ratio, there are no speed aliases.

Generic here means outside a relatively closed set of dimension at most 17 in the 18-dimensional record image, or outside a lower-dimensional set of generating parameters. For arbitrary real times these sets can be taken definable in the real field with restricted analytic functions. When the differences are integer multiples of one step, algebraic charts using that step and phases at the first sample also give the rational reconstruction result of the main theorem for the sampled quantities. Arbitrary real clocks require a separate real argument. No lower bound on time separation enters the proof, and no uniform conditioning follows.

## 1. A single determinant for all choices of times

The small-wedge limit in [rank_bridge.md, §1](rank_bridge.md) uses the clock only through \(J_{\Omega_j}=D J_{\phi_j}\) and the rotations evaluated at the sample times. Use its \(U,P,\xi\), with \(U\) the fifteen limiting non-speed columns and \(P\) the three limiting phase columns. Keep the same physical parameters as in its §2, but use
\[
 b=(1,0),\quad q=0,\quad
 (n_1,n_2,n_3)=(4/3,7/5,3/2),\quad g=6,\quad d=100,\quad
 A_j=(1,j/10),\quad \Omega=s(1,5,25).
\]
All starting phases \(\arctan(j/10)\) are interior to the October phase sector and allowed by the December convention. For each small positive \(s\) the speeds are interior to both priors. Take the small-wedge limit at that fixed \(s\).

Write \(\lambda=(1,5,25)\), \(a_j(z)=R(\lambda_j z) A_j\), and let \(U(z),P(z)\) denote the two coordinate rows of the limit at \(z=st\). In particular \(P_j(z)=(-a_{j,y}(z),a_{j,x}(z))\). Define two rows of 33 entries
\[
 B(z)=[U(z),\,z U(z),\,z^2 P(z)] .
\]
Let \(L\) have the seventeen coefficient rows \([z^r]B_x\) for \(r=0,\ldots,16\), followed by the sixteen rows \([z^r]B_y\) for \(r=0,\ldots,15\). Use Taylor coefficients, including division of derivatives by \(r!\). Then
\[
                      \det L = 23 \pmod {1009}.                   \tag{1}
\]

[check_jet_rank.py](check_jet_rank.py) constructs these rational entries and applies the modular determinant routine of [check_rank_bridge.py](check_rank_bridge.py). Every denominator is invertible modulo 1009. To see the coefficient construction, the cosine and sine coefficients obey \(c_r=-\lambda_j s_{r-1}/r,\ s_r=\lambda_j c_{r-1}/r\), starting at \(1,0\). The quadratic hardware columns are the convolutions of \(a_i\) with the scalar \(a_{j,x}\), multiplied by \(-\partial_{\xi_\ell} c_{ij}\) from the rank bridge. The last eighteen columns are shifts by one and two Taylor degrees. Run from the repository root with

~~~powershell
python -S -B research/full18/passive_uniqueness_2026_12_13/check_jet_rank.py
~~~

Choose any seventeen distinct times, relabeling them \(t_1,\ldots,t_{17}\). Form the square matrix with rows \(B_x(st_i)\) for \(1\le i\le17\), then \(B_y(st_i)\) for \(1\le i\le16\). In the determinant expansion, repeated Taylor degrees within either coordinate group give identical rows and vanish. The first possible total degree is
\[
                  0+\cdots+16+0+\cdots+15=256.
\]
Summing the permutations of these degrees in each group gives
\[
 \det B_{\rm sampled}(s)=c s^{256}+O(s^{257}),\qquad
 c=\det L\prod_{1\le i<j\le17}(t_j-t_i)
          \prod_{1\le i<j\le16}(t_j-t_i)\ne0 .                   \tag{2}
\]
This uses only distinctness of the times and (1). Relative to the rows of \([U,DU,D^2P]\), the middle fifteen columns have been multiplied by \(s\), the last three by \(s^2\). Dividing (2) by \(s^{21}\), the original limiting minor is \(c s^{235}+O(s^{236})\). By analyticity its derivative is \(235c s^{234}+O(s^{235})\). Hence the minor has fixed nonzero sign and strictly increasing magnitude for all sufficiently small positive \(s\), with the neighborhood depending on the times. This monotonicity is local in the auxiliary scale \(s\).

Fix such an \(s\). The scaled physical columns tend to these limit columns as the wedge scale tends to zero, so their minor stays nonzero for sufficiently small positive wedge scale. The physical guards persist from the flat, axial setting. This proves existence of both ranks for **every** schedule under consideration, without choosing hardware from any observed record. The clock identity bounds the augmented rank by 33. Connectedness and real analyticity give the generic result as in [rank_bridge.md, §4](rank_bridge.md).

### Nine exposures give generic finite fibers

For nine arbitrary distinct times, the same coefficient argument proves rank 18 of the ordinary Jacobian alone. Replace \(B(z)\) by \([U(z),zP(z)]\). Use Taylor degrees 0 through 8 for each of the two coordinates, all \(x\) rows before all \(y\) rows. The resulting \(18\times18\) determinant is \(32\bmod1009\) by the same checker. The phase columns are read from the preceding matrix using \([z^r]\, (zP)=[z^{r+1}]\, (z^2P)\).

The first nonzero power of \(s\) in the sample determinant is now \(s^{72}\), with coefficient the product of the Taylor determinant and the square of the nine-time Vandermonde. Dividing the three speed columns by \(s\) gives the limiting minor of \([U,DP]\), of order \(s^{69}\) with nonzero leading coefficient. The same continuity and connectedness argument gives generic full Jacobian rank.

By the definability facts in Section 3, after discarding the lower-dimensional images of the rank defects and prior faces, each fiber is discrete and definable, hence finite. The preimage of any discarded image of dimension at most 17 still has dimension at most 17 on the regular locus by local invertibility. This conclusion supplies the first step in the [additional exposure argument](extra_exposure.md). The nine-time determinant alone does not show uniqueness.

## 2. Schedules on a common clock

If \(t_i=t_1+\Delta k_i\) with integer \(k_i\) and \(\Delta>0\), take the phases at \(t_1\) and the advances \(\Delta\Omega\) as local angular coordinates. Replacing \(D\) by \((D-t_1 I)/\Delta\) leaves the rank of the combined matrix unchanged. All optical functions are algebraic in circle coordinates for these new angles, since only integral powers occur. Thus [rank_bridge.md, §§5–6](rank_bridge.md) and [optical rigidity](optical_rigidity.md) apply with (2) in place of a consecutive-grid minor. The [main theorem's field argument](README.md) gives rational functions of the record for the ordered sampled faces, the squared indices, the first entry point and internal slope, and the two distances.

In particular any seventeen distinct rational times suffice. If the absolute time origin is incommensurate with the step, the change to phases at the first sample is a real analytic coordinate change. The rational conclusion concerns the sampled quantities in these clock coordinates. It does not assert rationality of phases extrapolated back to an unrelated origin.

## 3. Arbitrary fixed real times

The trigonometric arguments \(\phi_j+t_i\Omega_j\) are bounded for a fixed finite schedule and bounded hardware priors. Sines and cosines on each such bounded interval are restricted analytic functions after affine rescaling. Hence the parameter set, strict physical graph, record image, derivative ranks and sets of pairs of explanations are definable with real parameters in the o-minimal structure \(\mathbb R_{\rm an}\). We use the standard o-minimal dimension facts that definable sets have finite smooth stratifications, images under definable maps cannot increase dimension, and the frontier \(\overline S\setminus S\) has smaller dimension than \(S\). A definable subset of an open Euclidean set has full dimension exactly when it has interior. The connected analytic extension by signed wedges in the rank bridge remains valid for any finite list of real times. Thus the rank-deficient locus has dimension at most 17, as do the prior faces and their record images.

Call a pair bad if it agrees on the record but differs in any of the ordered sampled face vectors, indices, distances, launch or source offset. This is a definable condition. Remove the lower-dimensional images just described. If the remaining bad-pair record image has dimension 18, some smooth stratum of bad pairs has dimension at least 18. Each tangent pair \((v,v')\) satisfies \(Jv=J'v'\), so each parameter projection is injective on tangent spaces. Both have rank 18 there. The stratum thus gives a local correspondence \(T\) on an open set, analytic by inverting eighteen independent record coordinates at the alternate point.

The tangent-space argument of [rank_bridge.md, §5](rank_bridge.md) now gives
\[
 T(h,\phi,\Omega)=
 (G(h), C(h)\phi+\delta(h), C(h)\Omega+\sigma(h)).
\]
It uses only differentiation and the two ranks. The rationality of \(C(h)\) needs a small additional step for real times.

**Freeze \(h\) and \(\Omega\)** and vary only the three phases. The displayed block form freezes both \(h'\) and \(\Omega'\) on the other side as well. The two phase-only maps to the record are semialgebraic in circle charts, with the finitely many sines and cosines of \(t_i\Omega_j,t_i\Omega'_j\) now merely real constants. At the alternate point the three phase columns are independent. Select three real output coordinates giving an invertible three-by-three phase minor. The alternate map to those coordinates has a local semialgebraic inverse by restricting to a sufficiently small chart box on which it is one-to-one. Composing with the true map shows that the phase correspondence alone is semialgebraic in circle charts.

As in the rank bridge, each one-variable slice of this correspondence has a component \(a z^{C_{ji}(h)}\) algebraic over \(\mathbb C(z)\), where \(z=\exp(i\phi_i)\) and \(a\ne0\). Substituting in a polynomial relation forces two distinct exponents indexed by different integer pairs to agree, since different powers are linearly independent on a germ. Thus \(C_{ji}(h)\) is rational. Continuity on a connected open set gives a constant \(C\in{\rm GL}_3(\mathbb Q)\).

At each sample vary the phases on this hypothetical family. The two instantaneous orientations are related by \(\gamma'=C\gamma+\delta(h)+t_i\sigma(h)\). Each side separately has generic optical parameters and instantaneous phases on a dense set of this correspondence. Indeed the map from an open scanner chart to the nonrotating parameters and the three instantaneous phases is a submersion on each side, since the alternate scanner chart is also open. One may avoid all countably many proper algebraic exceptional sets on both sides and at every one of the finitely many samples by the Baire category theorem. The [optical rigidity argument](optical_rigidity.md) therefore applies and forces all claimed quantities to coincide, using positive roots for physical readout. This contradicts the definition of the stratum.

Consequently the bad-pair image has dimension at most 17. Add the images of the discarded parameters and take relative closure, preserving this dimension bound. On the remaining record image **every** physical explanation has the asserted quantities. Pullback to generating parameters also has dimension at most 17, since away from the rank defect the record map is locally an embedding. This real argument proves generic determination without algebraicity in the unknown speeds.

For the alias-free case the local sensitivity conclusion of the main theorem extends as well. Also discard the projection of the frontier of the physical graph, of dimension at most 17 by definability. Use compact parameter coordinates with circle phases at the wrap. If a sequence of physical records converges to a remaining generic record, any sequence of generating parameters has a convergent subsequence, and its limiting pair belongs to the graph by the frontier exclusion. Uniqueness forces every such limit to be the same scanner. The inverse function theorem applied to a full-rank output minor now confines all nearby solutions to the same smooth inverse chart. The Taylor and linear-program argument of [the main theorem, §5](README.md) then applies. The allowed error scale still depends on the record and schedule.

## 4. Exactly which aliases are left

For a nonzero face let \(v_j\) be its actual oriented slope vector at time zero, with any wedge sign already included. Equality at all samples holds precisely when
\[
 (N'_j-N_j)(t_i-t_1)\in\mathbb Z\quad\text{for all }i,\qquad
 v'_j=R\!\left(-2\pi(N'_j-N_j)t_1\right)v_j .
\]
Necessity follows by comparing the two rotations at \(t_1\) and then taking ratios. Sufficiency follows by substitution. Keep exactly the choices admitted by the speed and orientation priors, including the signed-wedge convention where applicable. These choices preserve all sampled traversal tests. A zero face has no speed information through its rotation and is excluded from the generic statement. An air element also lies on an exceptional prior face.

On a common clock as in Section 2 the condition on speeds is
\[
          (N'_j-N_j)\Delta\gcd_i |k_i-k_1|\in\mathbb Z
\]
by Bézout's identity. On a clock with two incommensurate differences it forces the speed difference to vanish, since a nonzero difference would make their ratio a ratio of nonzero integers. In particular the original 20 Hz clock with consecutive rows and speeds in \([-3.5,3.5]\) is alias-free within the prior.
