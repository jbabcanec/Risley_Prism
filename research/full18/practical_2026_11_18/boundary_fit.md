# An eighteen-coordinate witness near a hard error boundary

A proposal may use any physical subfamily. Success yields a positive existence certificate as soon as the returned chart passes a full-prior membership check, strict optical guards, and every one of the 400 closed error bands. This removes any obligation to pick the correct physical ordering in advance or distinguish equivalent scanners. [Search implementation](boundary_fit.py)

## Structure used in the search

At fixed scanner settings the phase of each wedge is affine in time. A first approximation to the complex trace \(x(t)+i\,y(t)\) has a constant term and signed rotating components. The search uses a family of matrix pencils on a uniform clock. Additional signed Fourier fits on the actual timestamps handle irregular and reversed schedules. All nonlinear refinements evaluate the coupled three-dimensional model at the supplied times. An initial 41-row screen and an 83-row refinement reduce the cost of testing physical orderings. Their scores always use the entire record.

The search also tries the strata on which two rotor speeds agree. Its fit shares one frequency variable; the derivative of that variable is the sum of the two individual speed columns. Wedge amplitudes, signs, phases, glass, physical order and geometry stay free. Splitting an observed phasor into two differently signed or phased contributions helps when the individual wedges nearly cancel. For two proposed speeds, Fourier terms on their integer frequency lattice give another trial prediction, including refraction-induced sums and differences. The spectral representations and their truncations provide numerical initializers. An unexplained spectral peak supplies no global exclusion.

Many coordinates can become active at the optimal hard tolerance. Suppose the residuals on a proposed group of rows have signs \(s_i\in\{-1,1\}\) and a common magnitude \(\rho\). For the observed residual vector \(r=F(\theta)-y\), the least-squares optimum in the extra radius variable is exactly

\[
 \widehat\rho=\frac{s^\top r}{s^\top s},
 \qquad
 r-s\widehat\rho=\left(I-\frac{ss^\top}{s^\top s}\right)r .
\]

The Jacobian has the same projection. When many residual magnitudes are near one another the fitter uses this expression to refine the scanner, updates the trial signs from the new ray trace and accepts improvements in the actual maximum error. A robust loss reduces the influence of initially misassigned signs. The code uses all coordinate rows in this trial. Temporal polynomial and two-frequency lattice approximations can supply additional signs where many observed error bands are nearly saturated. Typical noisy records need not exhibit this structure.

The general minimax step computes the thin singular value decomposition of the range-scaled Jacobian. It solves the linearized maximum-error problem in approximately orthonormal output directions with native bound and trust constraints. Starting with the worst rows, it adds violated rows until the numerical linear program agrees with the other rows or reaches its iteration allowance. Every step is tested on the nonlinear trace over every row. The fitted linearized radius is local and numerical. It is never used to prove a full-prior NO.

## Stress protocol

Each test starts from a seeded rational chart with three signed speeds, signed wedges, independently chosen phases and glass settings, source position and tilt, and broad geometry. Standard-clock targets come from the repository's interval optical engine. For every coordinate the midpoint of its rigorous enclosure is rounded to \(10^{-14}\), then independently moved in a random sign direction by \(10^{-5}-10^{-10}\). Exact comparisons against both enclosure endpoints verify that the generating chart fits at \(\epsilon=10^{-5}\). Its identity and optical settings are withheld from the fitter. The statement about \(10^{-10}\) refers to that generating scanner's slack. A different scanner may have a different optimal slack.

The four regimes use an ordinary random scanner, two speed charts separated by \(1/300\), identical first and second speed charts, and three speed charts scaled down by 80. Cases 0 through 3 were used while developing the algorithm. Cases 4 through 7 use new seeds and the same four regimes after freezing it. An additional run moves the original generic case onto distinct, reverse-ordered, jittered rational timestamps including negative times. Its generator and its final independent-from-search replay use the arbitrary-time dyadic tracer. Each successful result saves all eighteen rational chart values. A failed search on these fixtures is a known-feasible miss. [Battery and exact fixture construction](boundary_fit_battery.py)

| Regime | Development result and elapsed seconds | Frozen holdout result and elapsed seconds |
| --- | --- | --- |
| Ordinary random scanner | YES, 3.479 | YES, 3.597 |
| Nearby rotor speeds | YES, 5.340 | YES, 4.134 |
| Equal rotor speeds | YES, 21.943 | YES, 10.542 |
| Slow subrevolution record | Known-feasible miss, 62.041 | Known-feasible miss, 37.561 |

Elapsed times include search and full verification on this machine under concurrent load. Fixture generation is excluded. The irregular-clock control returned YES in 1.116 seconds. On separate archived checks, the six-decimal coupled record passed at \(4.9\times10^{-7}\), the noisy synchronous record passed at \(10^{-5}\), and the new fitter alone missed the archived small-radius record at \(10^{-5}\) in its initial test. The earlier small-radius scanner and checker remain available. [Development evidence](boundary_fit_development.json) · [Holdout evidence](boundary_fit_holdout.json) · [Irregular-clock evidence](boundary_fit_irregular.json)

The previous bounded pipeline, including its direct, general spectral, profiled and synchronous proposals, solved one of the same four frozen holdouts. Its elapsed times in table order were 2.744, 9.009, 8.656 and 16.187 seconds. The new fitter found the two additional near/equal-speed witnesses. Both methods missed the slow holdout. This comparison uses the full prescribed observations in every successful replay. [Previous pipeline holdout evidence](boundary_fit_previous_holdout.json)

## Follow-up on the subrevolution failures

The two slow records above were examined after the first holdout was scored. Their nearly saturated errors alternate rapidly while the true scan varies smoothly. Projecting a proposed error-sign column off a nested temporal polynomial basis gives its common amplitude by one linear least-squares division. Updating the predicted signs as the degree increases recovers a candidate band center. Its numerical agreement with the smooth basis gates the additional work. Search always returns to the original observations for the final all-row test. [Shared wall demodulator and affine geometry fit](geometry_fiber_slow.py)

Three signed rotor frequencies on a short arc can be poorly separated by the FFT. The follow-up projects the complex signal onto trial subrevolution frequency triples, estimating all three complex amplitudes and the constant linearly. An alternative uses the derivatives of a smooth time polynomial. For a three-tone signal the derivatives, divided by successive powers of \(i\), obey an order-three recurrence whose characteristic roots are real frequencies after time scaling. Both procedures supply candidate initializations for the exact finite-angle model.

The nonlinear refinement uses the scanner's smooth dependence on phase. Let \(c(x)\) denote the errors of its screen trace in a Chebyshev time basis and \(J\) their Jacobian in range-normalized scanner coordinates. A bounded least-squares step \(\delta\) predicts \(c(x)+J\delta\). A long step in a weak parameter direction can realize a very different change in the strongest moments through curvature alone. At \(x+\delta\), a second bounded correction restores the first twelve scalar temporal coefficients to their *predicted* values. The whole move is accepted only if the weighted nonlinear error decreases. On these records the four profiled geometry coordinates furnish a complementary class of initializations for the same correction. Fitting reduced moments is numerical. The certificate traces the actual scanner at every one of the 200 original timestamps and checks all 400 errors. [Moment predictor and corrector](boundary_fit_slow.py)

The default fitter now includes this gated method. After development on the two failures it found a verified scanner for case 3 in 14.154 seconds and case 7 in 7.380 seconds, including full-record verification. Fresh processes replayed both saved charts. These are retrospective repairs to the original misses. The battery's default reproduces the earlier frozen search. Pass **--followup** to reproduce the subsequent method on cases 3 and 7. [Retrospective slow-case evidence](boundary_fit_slow_followup.json)

Run the experiment from the repo root.

~~~powershell
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --case 4 --case 5 --case 6 --case 7
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --case 0 --irregular
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --previous
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --replay research/full18/practical_2026_11_18/boundary_fit_holdout.json
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --followup --case 3 --case 7
~~~
