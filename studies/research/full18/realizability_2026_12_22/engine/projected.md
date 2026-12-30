# Searching fourteen directional coordinates

[projected.py](projected.py) proposes trial scanners for December hardware with assigned rational times or an ordered grid. It preserves the original order of the three prisms. A check of all measurements and travel conditions is required for every positive verdict.

## Four affine coordinates

Use \(g=(d,G,b_x,b_y)\) for the final distance, shared gap and source offsets. Fix the other fourteen coordinates \(s\). For one exposure let \(q\) be transverse momentum inside a slab, \(H=\sqrt{n^2-\|q\|^2}\), and \(w=q'/z'\) the outgoing slope. The directions depend on \(s\) alone. Write \(u\) for the rotating exit slope and \(D\) for the distance to the next reference plane, successively \(G,G,d\). The exact longitudinal distances are

\[
 L=H\,\frac{3+u^\top p}{H-u^\top q},
 \qquad R=3+D-L.
\]

The next transverse position is \(p'=p+Lq/H+Rw\). Starting at \(p=b+6\ell\), induction gives affine rows for both coordinates and the six travel quantities. The implementation propagates the five coefficients of each row directly, storing the two transverse coordinates in the real and imaginary parts. In stacked form the residual is \(A(s)g+c(s)-y\). All travel signs are linear inequalities in \(g\).

## The nonlinear step

For each trial \(s\), solve a four-column linear least squares problem under the hardware bounds. When the unconstrained solution is nonunique, the initial correction uses a minimum norm increment from the current geometry. If that step leaves the box, bounded variable least squares supplies an alternative. Penalize remaining travel violations while navigating. The linear least squares stage alone does not guarantee strict travel.

At an interior point let \(J_s\) denote the spot Jacobian holding \(g\) fixed. Minimizing over the linearized geometry increment leaves

\[
  \min_{\Delta s}\|(I-AA^\dagger)(r+J_s\Delta s)\|_2^2 .
\]

On a box face the algorithm uses only the free columns of \(A\). It projects by solving the four-column system directly. No square matrix of dimension \(2m\) is needed. The resulting Jacobian is the differential of the reduced residual at a regular zero. Away from a zero it is a Gauss–Newton model. The changing column space and changes of active face are handled by recomputing the geometry and checking the actual residual after each trial.

For an index \(n>1.02\), update the tangent \(r_j\) using a coordinate proportional to its leading kick \((n-1)r_j\). Holding that coordinate fixed changes the index column by \(-r_j J_{r_j}/(n-1)\). This is an invertible local change of coordinates. Every trial still uses the full Snell model. Near \(n=1\) the algorithm keeps the untransformed variables. Damping, sampling and stopping thresholds are numerical heuristics.

## Initialization and minimax polishing

The algorithm centers the times while fitting and converts the phases back to the original origin on return. It uses the signed frequencies from [fit.py](fit.py) and tries different physical assignments. For two to sixteen distinct times spanning at most one second, it also screens triples of nonzero trial frequencies spaced \(1/8\) Hz apart. Centering the complex data removes the constant. The resulting Gram matrix provides all 27,720 three-column systems at once. Regularization favors moderate amplitudes when the span is too short to resolve nearby lines. The selected rates remain free in the nonlinear search.

Near the requested tolerance, [the minimax stage](projected.py) tries to minimize the worst absolute residual over \(g\) and an additional scalar error variable. It begins with up to 64 screen coordinates and the travel inequalities closest to violation. After each solve it checks the candidate against the other rows and adds missed constraints. A bounded number of alternating directional and linear steps can improve remaining contacts. Failure of that numerical LP, a stalled fit and an exhausted time allowance are all inconclusive.

## When a single line hides two rotating prisms

On records with more than sixteen distinct timestamps, a third extracted amplitude no larger than 4% of the second triggers extra starts. Either strong line \(c\) may represent two overlapping circular contributions. Split \(c\) into \(ac\) and \((1-a)c\). The six trial fractions use the two signs of an imaginary part with real part \(1/2\), 0 or 1. These preserve the sum while allowing quite different individual phases. The first two slots start with the common rate, and the third slot starts on the other strong line. The three rates can then vary independently. A weak third line is only a reason to try these starts. It establishes neither a repeated rate nor its location. The ordinary search remains available subject to the remaining budget.

## Verification

[Point replay](proof.py) uses directed intervals and the original rational clock. For exact contacts, a nearby trial may instead initialize [interval inclusion](contact.py). Neither the spectral grid, the least squares rank estimate nor the LP tolerance enters a verified claim. The proposal routine never returns a rejection certificate.

From the repository root, run the following check with NumPy and SciPy installed.

~~~powershell
python -B -m unittest research.full18.realizability_2026_12_22.engine.test_projected -v
~~~

The tests compare all affine columns with the full ray derivatives, differentiate the eliminated residual at an exact synthetic fit, check strict travel in a rank-deficient example and replay both clean and perturbed regular-clock proposals. They also exercise a short zero-tolerance initializer, unsupported inputs and an expired deadline.
