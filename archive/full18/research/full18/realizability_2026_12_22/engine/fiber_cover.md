# Rejecting assigned scans with shared geometry

[Implementation](fiber_cover.py) · [Tests](test_fiber_cover.py) · [Clock analysis](../complexity/Clock_Complexity.pdf)

For the December ranges, the rejection routine can give NO or UNKNOWN. The routine accepts supplied times and ordered integer ticks with the existing normalization. A NO requires exclusion of every scanner in the prior. An unresolved box never counts as a rejection. Both whole-scan bounds below use physical traversal only at the assigned exposures.

## Four shared geometry variables

Fix a box of rates, initial phases, wedge tangents, glass indices and launch slopes. Let the geometry variables be the two source offsets, common gap and screen distance. Use five coefficients in the basis \(1,b_x,b_y,g,d\) for each transverse position. At entry the constant term is six times the launch slope and the offset columns give the identity. Propagate each row using the exact three-stage directions of the [coupled model](../complexity/Clock_Complexity.pdf). At one stage, with transverse momentum \(q\), tilted-face slope \(u\), glass axial momentum \(H\), outgoing air slope \(w\), and \(G=g,g,d\) respectively, use

\[
h=3+u^\top p,\qquad
e=p+hq/(H-u^\top q),\qquad
a=G-u^\top e,\qquad p'=e+aw .
\]

The two travel inequalities are \(h>0,a>0\). Directions are independent of all four geometry variables. The angular signs are covered by the [uniform kick bounds](exclusion.md). The code encloses the coefficients with dyadic interval arithmetic, retaining dependence on all four common geometry variables exactly until forming the linear relaxation.

For a necessary condition \(f\ge0\), bound the constant from above and take the upper ends of the gap and distance coefficients since both lengths are nonnegative. For each signed source coefficient in \([l,h]\), use its midpoint times the offset plus \(5(h-l)/2\). The original strict travel inequalities can safely be weakened to closed inequalities when excluding a box. Both signed coordinate bands are treated this way. If every phase range covers at least a half-turn the chosen enclosure gives the full circle at each reading. In that case it suffices to impose the most demanding lower and upper target bounds per axis with that same coefficient enclosure.

The resulting LP uses nonnegative variables
\((2b_x+10,2b_y+10,2g-1,2d-40)\) with upper bounds \((20,20,29,360)\). A dual simplex dictionary starts with the constraint slacks as basic variables and zero objective. A negative basic value whose row has no negative coefficient in the form \(s=(r-Ax)/D\), \(D>0\), is inconsistent with nonnegativity. Otherwise pivot on a negative coefficient using integer updates with checked exact divisions. A pivot cap only retains an unresolved box. The routine bisects the fourteen directional variables and never splits geometry. The phase origin can be moved to the temporal midpoint because initial phases are unrestricted. A replay reconstructs the entire tree to the reported node count and rejects altered certificates.

## A disk shared by all exposures

Use the prior bounds from the [transfer check](../check_transfer.py). Let \(q_j,z_j\) denote outgoing transverse and axial momentum, including the launch (\(j=0\)). Write

\[
 Q=(.05,.238,.445,.6935),\quad Z=(.998,.971,.895,.720).
\]

We have \(|q_j|\le Q_j\), \(z_j\ge Z_j\), and \(|q_j-q_0|\le M_j=Q_j-Q_0\). The last assertion follows by summing the bounds on individual kicks. The three blocks each have a positive glass segment and a positive air segment with combined axial length \(L_j\), equal respectively to \(3+g,3+g,3+d\).

Every displacement divided by its block length lies in a disk centered at \(c_j q_0\) of radius \(r_j\).

| Stage | \(c_j\) | \(r_j\) |
|---|---:|---:|
| 1 | 1.0571 | 0.1922 |
| 2 | 1.29345 | 0.43225 |
| 3 | 2.25165 | 0.85001 |

To prove this, the glass slope has distance at most \(Q_{j-1}/Z_{j-1}+c_j Q_0<r_j\) from the center. For the air slope write \(M=M_j,c=c_j\), \(w=|q_0|\), \(s=|q_j|\), \(v=1/\sqrt{1-s^2}\) and \(F(x)=x/\sqrt{1-x^2}\). For \(s<M-w\) the distance is at most \(F(M-w)+cw\). Otherwise \(M-w\le s\le M+w\) and the squared distance is at most

\[
 v^2-1-cv(1+w^2-M^2)+c/v+c^2w^2 .
\]

This follows by expanding the square and using \(2q_0^\top q_j\ge s^2+w^2-M^2\). The expression is convex in \(v>0\), hence maximized at one endpoint. At the two endpoints the resulting distance bounds are \(F(M-w)+cw\) and \(F(M+w)-cw\), the latter positive since \(M>cQ_0\). Both are convex in \(w\in[0,Q_0]\). The function check_disks verifies their endpoint inequalities with rational squaring. The convex combination of the two slopes remains in the same disk.

Consequently all hits have the same possible center \(b+6\ell+q_0\sum L_jc_j\), of norm below 33 mm, and common radius at most

\[
 18r_1+18r_2+203r_3=183.79213\ \mathrm{mm}.
\]

In particular two hits are at most 367.58426 mm apart. To retain the geometry, use four variables \(C_x,C_y,g,d\), where \(C\) denotes the common center above. Both launch-slope components and both components of \(q_0\) have magnitude at most \(0.035\). Thus

\[
 |C_i| \le 5+6(0.035)+0.035\sum_j L_j c_j\le22.68881975.
\]

Every hit has both coordinate magnitudes at most 206.48094975 mm. For each of sixteen signed directions \(a\), require \(a\cdot C+|a|\sum L_jr_j\) to reach the minimum of \(a\cdot y\) over every reading's entire error box. The implementation uses \(C/8\) in the offset columns of the same simplex as above. This can exclude some triples whose pairwise distances are all admissible. Direction sampling only weakens the test.

## A bound for closely spaced readings

For a pair separated by \(\Delta<1/7\) seconds, put \(D=\max(1,2\sin(3.5\pi\Delta))\). A kick of magnitude between zero and \(B\) at either time changes by at most \(BD\). In fact the difference norm is convex in each magnitude, so the maximum occurs when both magnitudes are chosen from \(\{0,B\}\). The orientation change is bounded by \(7\pi\Delta\).

Compare any glass or air slope in block \(j\) at the first time with either slope at the second time. After multiplying each slope by \(Z_j\) it is a transverse momentum times a factor in \([Z_j/1.55,1]\). The common input momentum contributes at most \(Q_0(1-Z_j/1.55)\) to the difference. Each kick contributes at most its bound times \(D\), counting an absent kick as zero. Summing and averaging over the positive segment fractions gives

\[
 |F(t+\Delta)-F(t)|
 \le \sum_{j=1}^3 L_j\frac{M_jD+Q_0(1-Z_j/1.55)}{Z_j}.
\]

At 20 Hz this is below 209.859 mm. The implementation tests adjacent observations in temporal order, using the minimum separation between their error boxes. No assumption is made about unobserved traversal.

## Checks and scope

Run the following from the repository root.

~~~powershell
python -B -S -m unittest research.full18.realizability_2026_12_22.engine.test_fiber_cover -v
~~~

At 0.01 mm tolerance the disk proof excludes the singleton \((209,0)\), the pair \((197,0),(-197,0)\) and the triple \((185,0),(-95,163),(-95,-163)\) at one-second intervals. The short-clock proof excludes \((120,0),(-120,0)\) at 20 Hz. Each requires one outer node. These are synthetic rejection examples. The shared geometry test also verifies that two readings possible separately for a fixed directional box can be impossible together. Enclosing an affine row can be more expensive than a direct interval trace. This algorithm by itself has no guarantee of rapidly resolving all records, especially at exact contact.
