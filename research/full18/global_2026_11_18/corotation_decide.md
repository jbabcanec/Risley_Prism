# A workpiece-only certificate of impossible .001 recovery

Given 200 workpiece positions on the ideal \(k/20\) clock and a hard component error \(\epsilon\), the detector searches for two compatible physical systems separated by 10 native units of gap. Acceptance proves that no point estimate can guarantee .001 in all eighteen coordinates over the original prior. The proof also gives the entire continuous segment connecting the witnesses. An unsuccessful search returns `undecided`. The method targets records explained by a specific ambiguity family. [Detector](corotation_decide.py)

## The witness and the verification rule

Let \(T,L,C,D\) be the fixed optical constants in equation (4) of the [co-rotation derivation](corotation.md). They use wedge slopes \(1/20,1/16,1/24\) and indices \(7/5,3/2,8/5\) in physical order. Define \(\alpha=(1+T)/2\), \(\nu=(T-1)/2\). Every proposed witness consists of five rationals \((v,p,b_x,b_y,d_8)\). The signed spin and phase are given by \(N=(20/\pi)\arctan v\) Hz and \(\phi=2\arctan p\) radians. With \(r(t)=(1+it)/(1-it)\), put

\[
b=b_x+i b_y,\quad z_k=r(p)r(v)^k,\qquad
Y_k=\alpha b+(L+8C+Dd_8)z_k+\nu\bar b z_k^2 .
\]

The verifier applies the original speed and phase bounds, the offset box \([-1,1]^2\) used in the physical proof and the original distance range to both ends of the segment

\[
3\le g\le13,\qquad d=d_8+(8-g)C/D .
\]

The meridional formula verifies all traversal and transmission conditions with outward-rounded interval arithmetic through the actual tilted planes. Interval rotor products and the screen expression enclose all 400 real outputs. Acceptance requires every enclosure to lie inside its corresponding reported measurement interval. The endpoint distances above are exact real algebraic expressions; the printed intervals enclose them. Full-prior inclusion follows because both systems are admissible competitors in the original inverse. The sufficient search may use any subset of the physical prior to find a counterexample to a universal accuracy bound.

The gap width is exactly 10 and the distance width exceeds 8 on this segment. Thus the minimax gap error for the input record is at least 5 and the minimax distance error exceeds 4. Other disconnected compatible systems can increase these widths. If the largest verified residual upper bound is \(M\), the same witnesses certify **every** observed record within componentwise distance \(\epsilon-M\) of this one at the same allowance. This gives a full-dimensional region of observed records whenever \(M<\epsilon\).

## Finding the five numbers from the workpiece

The proposer finds a signed frequency peak in the complex planar positions. It estimates the constant and fundamental coefficients at that frequency, then refines the common spin, phase, source offsets and reference distance against the full expression above. The verifier receives exact rational versions of the five proposed numbers and recomputes the outputs. The acceptance decision uses neither the residuals reported by the numerical fit nor any parameters of the generating system. The search can miss a valid witness, including a stationary or poorly resolved scan. An unchecked or poorly fitting proposal cannot give a negative verdict.

## Demonstrated record and replay

The saved synthetic input contains the coupled-vector model name, 200 rational coordinate pairs, their timestamps and the declared error \(1/100000\). A separate generator traces three-dimensional vector Snell refraction and ray/plane intersections using the archived independent forward implementation. It adds deterministic coordinate perturbations, rounds to a rational grid and checks its rounding and perturbation budget. The detector reads no fixture-generation code or calibration fields. [Workpiece input](corotation_scan.json) · [Generator](corotation_make_record.py) · [Accepted witness](corotation_witness.json)

The fitted witnesses have gaps 3 and 13, and workpiece distances approximately 112.63432 and 103.34019 respectively. The maximum verified residual is below \(3.054\times10^{-6}\) per component. Every record in the closed componentwise ball of radius \(6.946\times10^{-6}\) about these 200 observations inherits the same global impossibility certificate at the declared \(10^{-5}\) allowance.

From the repository root, the first command finds and verifies a witness (NumPy and SciPy). The second independently rechecks the stored proposal and all physical and measurement inequalities using standard-library rational arithmetic with outward intervals.

~~~powershell
python -B research/full18/global_2026_11_18/corotation_decide.py research/full18/global_2026_11_18/corotation_scan.json
python -B research/full18/global_2026_11_18/corotation_decide.py research/full18/global_2026_11_18/corotation_scan.json --witness research/full18/global_2026_11_18/corotation_witness.json
~~~

The archived October coupled-vector fixture gives `undecided` for this detector at \(10^{-5}\). Additional checks rejected the saved proposal after a single coordinate at sample 137 was increased by .01, after the error allowance was set to zero and after replacing the signed-speed chart by an out-of-prior value. Moving all 400 observations to opposite boundaries of the certified perturbation ball retained acceptance.
