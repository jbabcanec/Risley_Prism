# Producing every finite pattern in a 162 mm radius disk

## Statement

Use the December ranges, with exposure times free and strictly increasing.
For any \(m\ge1\) targets in the closed disk of radius 162 mm about the
optical axis and any \(\epsilon>0\) mm, one constant-speed three-wedge
scanner attains Euclidean error strictly below \(\epsilon\) at every
exposure. With \(V=7/2\) turns per second and \(D=\lceil400/\epsilon\rceil\),
the following duration in seconds suffices.

\[
                    T=(m-1)(D+1)/V.
\]

This is an upper bound for existence. A shorter deadline can be feasible.
The construction also applies when the readings have no prescribed order.

## A two-angle family

Use flat entrances, 3 mm axial thicknesses, 15 mm gaps, 200 mm screen
distance, centered normal launch, glass indices \(1.55\) and three tangent
slopes \(0.324\). For angles in turns let \(G(c,b)\) be the screen spot at
orientations \((c-b,0,c+b)\). Adding \(a\) to all three orientations
rotates this spot through \(2\pi a\). Indeed the launch is invariant under
axial rotations, and the Snell equations and plane intersections transform
by that same rotation.

Write \(l=-0.35910205,\ r=0.30333505,\ h=10^{-7},\ c_0=(l+r)/2\).
For the moment let the first and third phases \(s,t\) independently range
over the rectangle \([l-h,l+h]\times[r-h,r+h]\). Denote the spot by
\((X,Y)\). The [interval checker](wide_proof.py) proves strict physical
traversal on this entire rectangle. On its sides it verifies, for
\(\sigma\in\{-1,1\}\),

\[
\begin{aligned}
s=l+\sigma h&\quad\Longrightarrow\quad \sigma(X-3Y)>19\cdot10^{-6},\\
t=r+\sigma h&\quad\Longrightarrow\quad \sigma(-X-Y)>19\cdot10^{-6}.
\end{aligned}
\]

The transmitted spot is continuous there. By the Poincaré–Miranda theorem
the two displayed linear forms vanish together somewhere in the rectangle.
Their matrix has determinant \(-4\), so the spot is zero. At that point set
\(c_*=(s+t)/2\) and \(b_*=(t-s)/2\). Then \(|c_*-c_0|\le h\) and
\(0<b_*<1\).

The checker also establishes, for every \(|c-c_0|\le h\),

* \(\|G(c,0)\|_2^2>26377>162^2\) in square millimetres,
* strict physical traversal throughout the full period \(0\le b\le1\),
* \(\|\partial_{2\pi b} G\|_2<100\) and
  \(\|\partial_{2\pi c} G\|_2<114\) in millimetres per radian.

Consequently \(b\mapsto\|G(c_*,b)\|_2\) on \([0,b_*]\) attains every
radius through 162 mm by continuity. A common rotation gives every direction.
No monotonicity of the radius is needed.

## One set of speeds and distinct times

Run with speeds \(V(D-1,D,D+1)/(D+1)\) and initial phases
\((c_*,0,c_*)\). During a period \(P=(D+1)/V\) put \(x=t/P\).
The angles above are now \(a=Dx\) and \(b=x\) modulo one. For each target
take ideal turns \(a_i,b_i\) from the previous paragraph. Choose

\[
     x_i=(a_i+\operatorname{round}(D b_i-a_i))/D\pmod1 .
\]

The common rotation is exact. The circular distance to \(b_i\) is at most
\(1/(2D)\), so the error is at most \(100\pi/D<0.786\epsilon\) by the
derivative bound and periodicity. In particular the criterion holds
coordinate by coordinate. Use the phase at \(P x_1\) as the new initial
phase, reduced modulo one, which the December prior permits. Take the
first exposure at zero, then add the representative of
\(P(x_i-x_{i-1})\) modulo \(P\) in \((0,P]\) for each subsequent reading.
Repeats at identical phases consume one full period. Every exposure is
strictly later than the previous one and the last is at most \((m-1)P\).

## Rational implementation

[wide_exact.py](wide_exact.py) uses the slack in the bound to compute
rational turns. A fixed approximate inverse accelerates the search for a
pair in the small rectangle with radius less than
\(\min(1,\epsilon)/32\). Only interval replay can accept the pair.
If the iteration misses, closed rectangle subdivision retains all cells
whose two coordinate intervals include zero. A cell containing the exact
zero survives at every depth. A sufficiently small such cell certifies
the required radius at its center. The number of visited cells allowed
per attempt and the arithmetic precision both grow without bound.

For that rational \(c\), bisect the radial interval separately for each
target, keeping the outer endpoint above the requested radius. If the
target lies below the small inner residual, convergence to that endpoint
is also sufficient. An undecided comparison already encloses the target
squared radius, and the enclosure width tends to zero with precision.
The uniform angular derivative bounds the remaining radial variation on
a shrinking interval. The dot and signed cross products of the computed
spot with the target give the direction of the required common rotation.
Bisect the corresponding quadrant, using rational midpoints of sine and
cosine enclosures. At zero radius the choice of rotation is immaterial.
For a nonzero limiting spot, uncertain signs close to a cut can change
the selected angle only by a vanishing amount on the circle. For a
vanishing spot the displacement due to any angular error vanishes.

The limiting error prior to rounding onto the motor orbit is thus at
most \(\epsilon/32\), leaving ample slack after the additional
\(100\pi/D\). Increase the phase depth and arithmetic precision together
until strict physical replay certifies the requested coordinate error.
The final scanner and all times are rational and the same duration bound
holds. This argument concerns existence and convergence. The search for
a short schedule in [wide.py](wide.py) can use a different winding and
is checked only at the resulting exposures.

## Scope of the arithmetic verification

Run the sibling file with Python using the command below from this directory.

~~~text
python -B wide_proof.py
~~~

All decisions use rational comparisons and 96-bit outward-rounded dyadic
intervals from [bounds.py](bounds.py). Each side uses 16 closed subintervals.
The full-period test partitions \([0,1]\) into 256 closed strips and keeps
the entire \(c\) interval in every strip. On a strip of half-width \(w\)
the outer phase intervals have half-width \(h+w\). The checker calls the
strict tracer at every box. For every strip and stage, the incident glass
axial momentum \(H\), incidence \(I\), transmitted radical \(R\) and
outgoing axial component \(Z\) exceed \(0.1\). The travel numerator
\(3+u\cdot p\) and subsequent air travel both exceed \(0.1\) mm.

For derivative verification let \(u\) be the rotating face slope and
\(q,p\) the incident transverse momentum and position. Then
\(I=H-u\cdot q\), \(R=\sqrt{I^2-(1+\|u\|^2)(n^2-1)}\) and
\(k=(n^2-1)/(I+R)\). For either angular variable in radians, the three
slopes differentiate by a quarter-turn times the signs \((-1,0,1)\)
or \((1,0,1)\). The squared slope length is fixed, giving
\(\dot k=-k\dot I/R\). The checker differentiates the remaining
intersections and direction updates by the product and quotient rules,
then bounds the sum of the two squared derivatives on every strip.
The analytic argument and the interval code have separate roles. No
physical measurements or statistical assumptions enter this result.
