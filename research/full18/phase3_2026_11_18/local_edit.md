# A single altered reading on the ordinary clock

Increasing \(x_{97}\) by \(3\times10^{-5}\) in the six-decimal 200-spot record and asking for an error of at most \(5\times10^{-7}\) still leaves a full-prior decision open. Two new necessary conditions rule out explicit subsets of the original eighteen-dimensional prior. A scanner found from the edited observations gives a global upper bound. [Edited input reconstruction and checks](local_checks.py) · [Exact partial-coverage receipt](local_edit_result.json)

| Scope of the optimum | Verified lower bound, rounded down | Verified upper bound, rounded up |
| --- | ---: | ---: |
| Full scanner prior | \(0\) | \(1.314756557\times10^{-5}\) |
| Optical cell around the fitted scanner and full geometry | \(1.04668109\times10^{-5}\) | \(1.314756557\times10^{-5}\) |
| Optical cell with all radii reduced by \(10^3\), full geometry | \(1.314363705\times10^{-5}\) | \(1.314756557\times10^{-5}\) |

The larger cell has radii \(4\times10^{-7}\) on each of the three rational velocity chart coordinates \(v_j=\tan(\pi N_j/20)\) and \(10^{-5}\) on the other eleven optical chart coordinates. Both include **every** permitted source position, common gap and screen distance. Their shared center was fitted using only the edited workpiece, first at the relaxed tolerance \(2.5\times10^{-5}\) and then by minimizing the largest residual. Interval replay checked all 400 observed coordinates. Discovery and scanner verification took 4.65 s in the saved run. Other optical settings could yield a smaller error. [Scanner and full physical verification](local_upper.json)

## Simultaneously eliminating optics and geometry in a measured projection

Write \(z\in[-1,1]^{14}\) for normalized optical offsets in a cell and \(u\in[-1,1]^4\) for the full normalized geometry. The coupled ray equations give exactly

\[
 F_i(z,u)=a_{i0}(z)+\sum_{j=1}^4u_j a_{ij}(z).
\]

The coefficients include the tilted-plane intersections. The rational evaluator encloses each coefficient by \(c_{ij}+g_{ij}\cdot z+[-e_{ij},e_{ij}]\). It propagates center, linear part and remainder through the three prisms with outward integer arithmetic. For a product \(ab\), the retained part is \(c_ac_b+(c_ag_b+c_bg_a)\cdot z\). The discarded terms have total absolute size at most \(|c_a|e_b+|c_b|e_a+(\|g_a\|_1+e_a)(\|g_b\|_1+e_b)\), before charging all arithmetic rounding. Square roots and reciprocals use a second-derivative bound over the entire argument interval. A possible singularity leaves the requested cell open. Rotor slopes use the exact grid-center rotation and the derivative of \(2\arctan p+2k\arctan v\), together with second-order remainders for the angle and unit circle. The direction expressions must exist over the whole box. Geometry traversal can be relaxed since the screen expression at each fixed optical point is affine and agrees with the physical trace wherever traversal holds.

In the search LP all 400 readings use the same linear variables \(u_j,z_l,u_jz_l\). Relaxing each product to a bounded independent variable and charging the coefficient remainders yields a cheap necessary minimax program. Its numerical dual supplies a candidate signed projection \(w\). The checker rounds its entries to rationals, evaluates the shared Taylor forms of \(\sum_i w_i F_i\), then takes the maximum over all sixteen geometry vertices. This step retains cancellation across rows *before* widening the optical linear terms. If its upper bound is \(H\), then every scanner in the cell satisfies

\[
  \|F-y\|_\infty \ \ge\ \frac{\sum_i w_i y_i-H}{\|w\|_1}.
\]

The larger cell used 33 nonzero scalar readings and took 0.89 s to discover its projection and 0.11 s to evaluate it. The smaller cell used 18 readings. Its certified optimum bracket has width below \(3.93\times10^{-9}\). Substituting the unedited workpiece or reversing the projection fails the larger-cell exclusion test. Three independent physical traces at interior and boundary optical points agree with the Taylor bounds. The cross-check uses full-dimensional geometry settings. A direct attempt to apply the same normal on one optical box covering the native prior encounters a root interval containing zero. [Integer Taylor propagation and verifier](local_projection.py)

## A separate cut over every speed, phase, glass and launch

For wedges bounded in magnitude by \(r_j\), compare the true workpiece to the constant spot of the same hardware with flat wedges. Write \(q_0\) for the launch transverse momentum with \(|q_0|\le5/9\), from \(\tan25^\circ<47/100\). Suppose \(|q-q_0|\le E\) before a prism, let \(Q=5/9+E\), and write \(n_-=13/10,n_+=9/5\). The transmitted kick coefficient is \(c=(n^2-1)/(P+R)\), where

\[
  P\ge\sqrt{n_-^2-Q^2}-rQ,\qquad
  R^2\ge1-Q^2-2n_+rQ-r^2(n_+^2-1).
\]

The second inequality follows by expanding \(P^2-(1+r^2)(n^2-1)\) using \(H^2=n^2-|q|^2\). A positive lower bound on this denominator bounds \(E'=E+r\,c_{\max}\). When \(Q'=5/9+E'<1\), the deviations of glass and air slopes from their corresponding flat-stack slopes are at most \(n_-^2 E/(n_-^2-Q^2)^{3/2}\) and \(E'/(1-Q'^2)^{3/2}\). These are Jacobian norm bounds on balls containing both momenta.

For a block of total axial thickness \(T\), the actual glass thickness \(h\) and the air thickness \(T-h\) are nonnegative. The block’s displacement error is bounded by \(T\) times the larger slope error, plus \(|h-3|\) times the difference of the flat glass and air slopes. The tilted-plane equation gives \(|h-3|\le r |p_{\rm exit}|\). Summing the three blocks gives a uniform displacement from the common flat-stack spot; twice this bound controls the distance between *any* two actual readings of that scanner. The implementation tracks the transverse radii needed to evaluate the bound. [Exact diameter computation](local_diameter.py)

Rows 0 and 199 force a true endpoint separation exceeding 36.10785. Searching a regular partition of absolute wedge bounds and screen distance excluded \(117/262144\), about \(0.0446\%\), of the reference volume \([0,13/40]^3\times[50,200]\). For instance, all scanners with three absolute wedge slopes at most \(1/100\) have diameter below 29.813 even at screen distance 200. Each pruned cell permits the full remaining hardware prior. The fraction is measured in wedge-slope and distance coordinates of the stated rectangular envelope. The diameter search also excludes these low-amplitude configurations for the unedited record. The remainder of this explicit partition stays open. [Partition and exact residual set](local_edit_result.json)

~~~powershell
python -B research/full18/phase3_2026_11_18/local_checks.py
python -S -B research/full18/phase3_2026_11_18/local_checks.py --replay research/full18/phase3_2026_11_18/local_edit_result.json
~~~
