# What synchronized prisms leave in a workpiece record

These statements use the exact coupled-vector Snell equations, physical prism order and tilted-plane intersections from section 2 of the full18 report. The record consists of timed positions on the ideal \(k/20\) clock. No paraxial expansion enters the argument.

## An exact three-term trace

Identify each transverse vector with a complex number and write \(R_\psi z=e^{i\psi}z\). Fix an axial beam direction \(\beta_x=\beta_y=0\). The source offset \(b\) can be anywhere in the prior. For an arbitrary base optical configuration \(U=(m_1,m_2,m_3)\) of the three oriented wedges, the exact screen map at fixed indices and lengths is real affine in the source,

\[
P(U,b)=A b+c,\qquad A b=\alpha b+\nu\bar b.
\]

This follows from the paired position transfer, equation (2) of the report. Direction equations do not involve \(b\). A simultaneous rotation of the wedges and incoming ray rotates the screen point by the same angle. Dot products, the forward root choices and the plane intersections commute with the rotation. Consequently

\[
P(R_\psi U,b)
=R_\psi P(U,R_{-\psi}b)
=\alpha b+c e^{i\psi}+\nu\bar b\, e^{2i\psi}. \tag{1}
\]

The affine expression extends algebraically to offsets at which traversal would fail, provided the directions are transmitted. Physical conclusions refer only to actual traversals. Each single-stage linear source map is
\(I+(v-w)m^T/(1-m^T v)\), with determinant
\((1-m^T w)/(1-m^T v)>0\) on the strict branch. Thus the product \(A\) satisfies \(|\alpha|^2-|\nu|^2=\det A>0\). For \(b\ne0\), the modulus of the constant coefficient in (1) strictly exceeds the modulus of the second harmonic.

With \(N_1=N_2=N_3=N\), equation (1) holds at every time with \(\psi=2\pi Nt\); initial wedge phases need not agree. A circle results for \(b=0\). A displaced axial source can produce a genuine second harmonic. At fixed common \(N\), thirteen free coordinates remain (nine wedge, phase and index coordinates, two lengths and two offsets). They enter the whole trace through six real coefficients. On any open strictly physical domain of those coordinates, at points of locally maximal rank of the coefficient map, the constant-rank theorem gives exact local fibers of dimension at least seven. The six coefficients need not be freely realizable. This dimension statement uses the fixed-\(N\) subclass inside the original full prior.

## A six-position exclusion over modular speed relations

Fix a positive integer stride \(h\) and a starting sample \(k\). If

\[
h(N_2-N_1)/20,\quad h(N_3-N_1)/20\quad\hbox{are integers}, \tag{2}
\]

then for \(j=0,\ldots,5\) the wedges at \(k+jh\) are the wedges at \(k\) simultaneously rotated by \(j\psi\), where \(\psi=2\pi hN_1/20\). With an axial incident beam the six screen positions obey
\(Y_j=B_0+B_1\lambda^j+B_2\lambda^{2j}\), \(\lambda=e^{i\psi}\).
Writing \(d_j=Y_{j+1}-Y_j\), the matrix

\[
H_{pq}=d_{p+q},\qquad 0\le p,q\le2, \tag{3}
\]

is a sum of at most two complex rank-one matrices. Hence \(\det H=0\), including when either harmonic vanishes or the nodes coincide. A nonzero determinant excludes *all* axial systems satisfying (2), over the full original ranges of glass, wedges, source position and geometry. A zero determinant alone gives no existence conclusion.

For noisy observations, enclose each real and imaginary coordinate of each \(Y_j\) in the observed component plus or minus the hard error. Interval evaluation of (3) certifies exclusion whenever either component of the determinant enclosure omits zero. A single minor suffices. No estimated frequencies, exact observations, lower wedge cutoff or supplied answer box are required. The file linked below implements this check for rational inputs and uniform error. Its finite-precision interval operations round outward.

For the archived synthetic coupled-vector workpiece, use indices \(0,39,78,117,156,195\). At component allowance \(1/6000\) the certified real part lies between \(-0.001136\) and \(-0.0000303\) (rounded outward). This one minor excludes axial illumination with speeds congruent modulo \(20/39\) Hz, including triple synchronization. The native phases and the three wedge angles are unrestricted. The allowance exceeds the saved fixture's whole-box validation allowance. It is the allowance of this exclusion, not a validated hardware noise specification. The verifier uses only the times, screen positions and the stated allowance for the exclusion. [Synthetic record](../certificate_engine/spotcheck/synthetic_fullvector_record.json)

The exclusion extends qualitatively to a neighborhood in parameters at any smaller error allowance. On the compact weak physical closure the screen map is continuous. At critical transmission equation (1) still holds by the equivariance and affine formulas, whose propagation denominators remain positive on that closure. A sequence of error-compatible physical points approaching the axial modular stratum would have a convergent weak subsequence on that stratum; its limiting observations would violate the verified minor. This proves positive separation in parameter space for this record. The argument gives no useful numerical angular or speed thickness. [Compactification and denominator bounds](../theory/full_prior_spectral_cover.md)

## An exact physical ambiguity with an off-axis source

Set the three base phases equal to \(\phi\), the three speeds equal to any nonzero \(N\) in the original prior, and the source direction axial. Each meridional direction then lies in the plane of the common wedge axis at each instant. In that body frame let \(q\) be the incoming signed transverse direction cosine, \(m=\tan a\) the signed wedge slope, \(H=\sqrt{n^2-q^2}\), and \(v=q/H\). The outgoing direction \((q',z')\) and slope \(w\) are

\[
K=q+mH,\quad z'=\frac{mK+\sqrt{1+m^2-K^2}}{1+m^2},
\quad q'=K-mz',\quad w=q'/z' .
\]

The positive square root gives \(z'-m q'>0\). The meridional position update is

\[
p_{\rm next}=T_i(p+3v)+\ell w,\qquad T_i=\frac{1-mw}{1-mv}.
\]

The perpendicular position is constant, since all ray directions are meridional. Compose three such maps, starting from \(p=b_\parallel\), with \(\ell=g,g,d\). The final meridional coordinate is \(T b_\parallel+L+Cg+Dd\), where \(T=\prod T_i\), \(D=w_3\) and \(C=T_3(T_2 w_1+w_2)\). In laboratory coordinates this gives the exact all-time trace

\[
Y(t)=\tfrac12(T+1)b+
(L+Cg+Dd)e^{i\gamma(t)}+
\tfrac12(T-1)\bar b\,e^{2i\gamma(t)},\qquad
\gamma(t)=2\pi Nt+\phi. \tag{4}
\]

For fixed optics the data therefore depend on \(g,d\) only through \(Cg+Dd\). In particular a source displacement, however precisely measured, cannot separate these two lengths on this stratum.

For a fully verified size, choose wedge slopes \(1/20,1/16,1/24\), indices \(7/5,3/2,8/5\), and either component of \(b\) anywhere in \([-1,1]\). All wedges are positive; choose \(b\ne0\) to obtain an offset beam. Direct outward rational interval evaluation proves

\[
4/5<C/D<6/5,\quad D>0,\quad T<1,\quad L+8C+100D>1 .
\]

The verifier bounds \(b_\parallel\) by \([-2,2]\), checks incidence, transmission, axial and traversal signs at each face and encloses \(3\le g\le13,\ 90\le d\le110\) at every rotation. Thus the whole line segment

\[
3\le g\le13,\qquad d=100+(8-g)C/D
\]

is in the strict physical prior. All points give **exactly the same record at every time**. That record is nonconstant and has a genuine second harmonic for every nonzero offset in the specified box. The distinct nodes \(1,\lambda,\lambda^2\) on the ideal clock make the nonzero fundamental visible in the exact 200-sample record. For each such record every estimator has worst-case gap error at least \(5\) native units and worst-case distance error strictly greater than \(4\). This is an attained ambiguity of physical systems, independent of sampling duration, precision or fitting method. Both geometry widths also remain valid lower bounds within the unrestricted full-prior compatible set.

All parameters in this family are used to construct indistinguishable physical witnesses. The inverse is never given them. For any positive observation allowance and fixed finite sampling window, continuity at the two strictly physical endpoint systems also gives overlapping observation boxes for sufficiently small perturbations, including pairwise distinct speeds and nonzero beam tilt at both endpoints. Their gap and distance separations can be retained unchanged. This last assertion is existential over nearby noisy records, separate from the exact family in (4).

## Replay

From the repository root, run

~~~powershell
python -B research/full18/global_2026_11_18/corotation.py
~~~

For another record, pass `--record FILE --eta FRACTION --stride H` with `observations` and exact `timestamps` arrays on the \(k/20\) clock. The default replay checks the physical family, verifies the determinant identity on an exact three-term sequence and prints the interval exclusion for the archived synthetic workpiece. It reuses the imported rational interval arithmetic. [Verifier](corotation.py)

The workpiece test and the physical family address different records. Neither result certifies recovery of all eighteen parameters for an accepted positive instance. The centered first-prism glass/wedge ambiguity already appears in report section 8; the geometry ambiguity here persists with nonzero source offset. [Full18 report](../REPORT.md)
