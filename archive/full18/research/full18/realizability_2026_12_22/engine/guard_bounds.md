# Keeping the physical guards when reducing a timed record

Use the December prior, the ordered coupled optical stack and its true exposure clock. A check at a subset of times could miss a negative travel distance at an omitted time. [The repair](guard_bounds.py) changes at most two hardware coordinates, once for the entire scan.

## Statement

Let \(0<h^2\le1/3200\) in seconds squared. Keep enough rows that every omitted time is either a retained time or lies between two retained times at most \(h\) apart. One can keep the first and last row of each occupied time bin of width \(h\). No assumption is made about the gaps between bins.

Suppose the scanner lies in the December prior and has at least weak traversal at the retained times. There is an explicit scanner in the same prior, with **strict traversal at all input times**, whose spot differs from the original analytic continuation by less than \(145000h^2\) mm in Euclidean norm at every time. Thus a separate coordinate-error bound on the original continuation costs at most this extra amount after enforcing traversal. The formula also applies to \(h=0\) without a change if every distinct time is retained and the original traversal is strict.

For an allowance \(\eta>0\), setting \(h^2=\min(1/3200,\eta/290000)\) reserves half the allowance for other reductions. The number of guard rows in a window of duration \(T\) is at most \(2(1+\lfloor T/h\rfloor)\). Only the bracketing intervals need protection. The result does not require all phases between the first and last exposure to be physically valid.

## Guard equations

At each stage let \(p,q\) be the incoming transverse position and momentum, \(H=\sqrt{n^2-|q|^2}\), \(u\) the rotating tangent vector and \(G\) the gap \(g\) in stages 1 and 2 or screen distance \(d\) in stage 3. Use the two functions

\[
 A=1+u\cdot p/3,\qquad
 B=G-u\cdot p-(3+G)u\cdot q/H.
\]

The axial glass and air distances equal \(3A/(1-u\cdot q/H)\) and \(B/(1-u\cdot q/H)\). In particular \(B\) here is in millimetres. The [December angular bounds](../check_transfer.py) imply positive denominators and the forward transmitted branch for every phase independent of travel. Analytic continuation means simply using the same intersections without testing the signs of the distances. The continuation agrees with the physical ray wherever both distances at each stage are positive.

Write \(U=.325\) and \(b_0=.05/.998,\ b_1=.238/.971,\ b_2=.445/.895\). The slope in glass at stage \(j\) is bounded in norm by \(b_{j-1}\). The outgoing slope is bounded by \(b_j\) for \(j=1,2\). The first entry has radius below \(7.4\) mm. Once both earlier stages have nonnegative travel the third entry has radius at most \(7.4+18b_1+18b_2\), since the two axial distances in each earlier stage sum to \(3+g\).

It follows that \(A_1>0\) always and \(B_3>0\) once stages 1 and 2 are physical. Indeed \(3>7.4U\) and \(20>U(7.4+18b_1+18b_2+23b_2)\), with positive slope \(1-u_3\cdot q/H\) as \(d\) increases. Two other simplifications hold.

* For \(g\le4\), after stage 1 is physical, \(A_2>0\) because \(3>U(7.4+7b_1)\).
* For \(g\ge15/4\), \(B_1>0\), and \(B_2>0\) after stage 1 is physical. Their lower bounds are \(g-U(7.4+(3+g)b_0)\) and \(g-U(7.4+2(3+g)b_1)\), both positive and increasing on this range.

Even for the analytic continuation, the derivatives of \(B_1,B_2\) with respect to the **common** gap exceed \(0.84\). The first entry is independent of the gap. The second entry changes at the outgoing slope of stage 1, of norm at most \(b_1\), since the first exit and all directions are independent of this distance. Thus the derivative lower bounds are \(1-Ub_0\) and \(1-2Ub_1\).

## Derivative bounds

Let \(s_i\in[0,1]\) multiply the original tangent vector of wedge \(i\). Derivatives in \(s_i\) concern these multipliers, not the native tangent coordinates. All bounds hold simultaneously over the indicated parameter ranges and every real time. Absolute value applies to scalar derivatives and Euclidean norm to the spot derivatives.

| Function | Variable or order | \(g\le4\) | \(g\le15\) |
|---|---|---:|---:|
| \(B_1\) | second in time | 1343 | |
| \(B_2\) | second in time | 5120 | |
| \(A_2\) | second in time | | 1184 |
| \(A_3\) | second in time | 1567 | 3191 |
| \(A_3\) | first in \(g\) | 0.085 | |
| \(A_3\) | first in \(s_2\) | | 0.941 |
| Spot \(F\) | first in \(g\) | 1.04 | |
| Spot \(F\) | first in \(s_2\) | | 196 |
| Spot \(F\) | first in \(s_3\) | | 213 |
| Spot \(F\) | first and second in time | | 7747 and 269017 |

Here is the justification for the numerical checker. Follow the [positive majorant construction, sections 1–3](../../positive_majorant_2026_12_13/README.md) before collecting powers of the three rotor phase variables. It represents transverse vectors by their two complex components, which are conjugates on real inputs. In the absolute series use both initial momentum components \(0.05\), both initial position components \(7.08+6(0.05)/\sqrt{1-0.05^2}\), index \(1.55\) for the kick, and the air reciprocal \((1-q^+q^-)^{-1/2}\) to majorize \(1/H\). Keep the factors \(s_i\) explicitly. The majorizing face components are \(U s_i Z_i^{\pm1}\), so the squared slope in the kick is \(U^2s_i^2\). Use the same gap variable in both occurrences and the maximum final distance 200.

The coefficientwise proof by a nonnegative kick series and geometric and binomial expansions still applies before grouping by \(g\) and \(s_i\), because these variables enter the majorizing expansion with nonnegative powers and coefficients. For the nonconstant guard terms use the majorants of \(u\cdot p/3\) and \(u\cdot p+(G+3)u\cdot q/H\), respectively. The constant terms of the guards make no contribution to time derivatives. The \(g,s_2\) derivatives used in the table concern only \(A_3\) and the spot. For positive evaluations at \(Z_i=1,\ s_i=1,\ g=4\) or 15 the checker verifies strictly positive radicals, denominators and outgoing axial factors. These inequalities persist in a neighborhood. The convergence argument for the positive series then gives locally convergent absolute sums, also for the derivatives. Differentiating in a radial or gap variable preserves coefficientwise domination, and evaluating the resulting positive series at its upper bounds gives the stated first derivative estimates.

For time derivatives, a positive Laurent coefficient with index \(m\in\mathbb Z^3\) contributes at most that coefficient times \(22^2(m\cdot v)^2\) to the second derivative, where \(v\) is the vector of motor rates divided by \(3.5\). Indeed \(2\pi\,3.5<22\). The sum of these quadratic forms is convex in \(v\), so it is bounded by the largest corner value on \([-1,1]^3\). These eight moments are computed by substituting \(Z_i=\exp(\sigma_i t)\) and differentiating twice at zero for all signs \(\sigma_i\). The first derivative of the spot is bounded by Cauchy–Schwarz using the zeroth and second moments. The [checker](guard_bounds.py) propagates the value and the actual first and second derivatives with 128-bit outward-rounded integer intervals. These are derivatives, without any Taylor factorial normalization.

## The common repair

For a guard whose second time derivative is bounded by \(M\), the linear interpolation error over any bracket of width \(h\) is at most \(Mh^2/8\). We create strictly greater slack **at the retained endpoints** of the modified scanner. The interpolation step applies to its analytic continuation. It does not assume physical validity at any omitted row.

**Small gap, \(g<15/4\).** Increase the common gap by \(800h^2\), so the result is at most 4. Multiply the third tangent by \(1-264h^2\). At retained rows both \(B_1,B_2\) gain at least \(0.84\cdot800h^2>5120h^2/8\). The gap change costs at most \(0.085\cdot800h^2\) in \(A_3\). Since \(A_3\) is affine in its own tangent and equals 1 at a flat third wedge, its final lower bound at the retained rows is

\[
   (264-0.085\cdot800)h^2=196h^2>1567h^2/8.
\]

Hence all three guarded quantities are positive at the omitted times. The structural inequalities give the remaining guards in physical order. The spot change is bounded by \((800\cdot1.04+264\cdot213)h^2\).

**Large gap, \(g\ge15/4\).** Keep the gap. Multiply the second and third tangents by \(1-149h^2\) and \(1-540h^2\), respectively. The retained \(A_2\) is at least \(149h^2>1184h^2/8\). The change of the second wedge costs at most \(0.941\cdot149h^2\) in \(A_3\). After contracting the third wedge the retained \(A_3\) is at least

\[
   (540-0.941\cdot149)h^2>3191h^2/8.
\]

Interpolation and the structural bounds again give all guards. The spot change is bounded by \((149\cdot196+540\cdot213)h^2\).

Both repairs leave the hardware within the original prior, and each spot bound is strictly less than \(145000h^2\). The proof uses the same gap and wedge factors for every row. No preexisting positive clearance or prescribed tolerance size enters the bounds.
