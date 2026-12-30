> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALIAS_ENERGY_QUOTIENT_INDEPENDENT_AUDIT_V15_2026_09_27.md)

# Independent audit of the v15 alias-energy quotient

The exact coefficient-relaxation argument and its implementation are sound
under the stated source and data premises. This review found no mathematical
or code defect. It does not establish those optical premises or evaluate
optical data, characters, states, expressions or derivatives.

## Projection and its quantifiers

For positive weights \(Q_\ell\), class sums \(h_C\), and
\(H_C=\sum_{\ell\in C\cap T}Q_\ell^{-1}\), the proposed coefficient lift
\(z^*_\ell=h_C/(H_CQ_\ell)\) has the required sums. For any other lift
\(z_\ell=z^*_\ell+t_\ell\) with \(\sum_{\ell\in C}t_\ell=0\), direct
expansion gives

\[
 \sum_{\ell\in C}Q_\ell|z_\ell|^2
 =\frac{|h_C|^2}{H_C}+\sum_{\ell\in C}Q_\ell|t_\ell|^2.
\]

The cross term vanishes exactly. Summing over the disjoint classes proves
both necessity and sharpness of the projected single-budget ellipsoid.
An empty nuisance class requires its residual sum to vanish. Sharpness is
only for the relaxed ellipsoid, not for optical realizability or simultaneous
saturation of the three original derivative budgets.

The symbolic key is the rational constant frequency offset modulo one
together with the entire rational free-frequency coefficient vector.
Equal keys imply equal sampled characters throughout that chart. The
partition need not find further equalities at particular chart points.
Even if two different classes later share a character, the projection is
still valid because their coefficient sets remain disjoint. It does not
make their separate sums observable or supply a class-statistic enclosure.

## Direct finite-grid inequality

The implementation computes \(\mu_C=w^*v_C\) by exact powers and Horner
summation. Its single coefficient radius squares above

\[
 B\sum_C H_C|\mu_C|^2
 =B\sum_{\ell\in T}\frac{|\mu_{C(\ell)}|^2}{Q_\ell}.
\]

This is weighted Cauchy--Schwarz on the original nuisance coefficients.
It needs neither distinct columns nor a matrix inverse. The separate
finite-record error contributes \(\|w\|_2E\). Here `energy_upper` is the
upper bound \(B\) on a *weighted squared coefficient norm*; the argument
`error_norm_upper` is a norm bound. These quantities must not be exchanged.
The total radius is rounded outward before its square is compared to the
rectangle's squared distance from zero. Only strict contradiction excludes.

The generic unit-character check verifies the declared within-class
equalities, not an optical frequency assignment or a whole frequency cell.
All those provenance flags correctly remain false. Unknown uncanceled DC
returns unresolved. Additional aliases, zero wedges and signed generators
remain possible. Omitted Fourier terms belong in the independently proved
finite-record remainder; the coefficient-energy theorem alone does not
bound their values at the 200 sample sites.

## Phase sectors and the sum cap

The actual independent phase prior is \(ay_j\in[-18,18]\) degrees, from
`risley_lattice/model.py`; it is distinct from the seven-degree wedge range.
The canonical source uses a positive additive phase with the rotor angle.
The rational estimates \(|\sin\phi|\le11/35\) and
\(\cos\phi\ge2329/2450>19/20\) justify the eight closed sign rectangles.
Each contains a zero wedge. Subtracting rectangles only enlarges the
possible nuisance class sum, so the sum of minimum class energies is a
valid lower bound. The loop retains all unexcluded sectors in physical
generator order.

If every generator within a class has the same sign, the signed real
parts add and yield the magnitude-sum cap. A mixed-sign class must retain
cancellation; the code refuses that cap. The conversion
\(d\sum|A_j|\le(400/3)\sum g_j\) uses the established actual generator
lower bound with a common positive distance. It does not infer an
individual generator frequency from a merged line. Source-bound magnitude
intervals, DC-adjusted class bounds and the common energy budget are still
caller obligations.

## Independent controls

The audit uses a different symbolic chart,
\(N/20=(\xi,\xi,2\xi)\), derivative weights \((1,3,5)\), and exact
complex class-sum perturbations. It independently verifies the full
Pythagorean identity above, rather than merely replaying the author code.
All eight generic sign assignments with a rational phase inside the native
sector survive when their explicitly constructed coefficient tuple is
compatible.

A separate direct-power implementation reconstructs all 200 functional
terms using the unrelated rational unit character \((3+4i)/5\), its
square, and a nonsymmetric complex functional. This character is not a
short root of unity. The resulting class kernel is also recomputed by
summing over the original labels. Exact boundary retention, strict
contradiction, unknown DC, incompatible aliases, caps, truncated grids,
nonunit characters, zero weights and typed certificate mutations are
checked independently. No optical numerical API is imported.

The accompanying report binds the author module, proof, control and report,
the original native phase and forward-source files, and this independent
audit. The checks establish the generic necessary-constraint kernel. They
do not prove useful optical exclusions, exhaustive alias-stratum coverage,
or the full eighteen-parameter inverse.
