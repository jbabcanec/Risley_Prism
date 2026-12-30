# Certifying a continuous scan against a polyline

[Checker](pathproof.py) · [Tests](test_pathproof.py) · [Coupled ray equations](../realizability_2026_12_22/engine/projected.md)

The inputs are the eighteen native December settings, a strictly increasing list of chosen times \(t_i\) in seconds and ordered vertices \(y_i\) in mm. For \(0\le s\le1\) on each segment, the required inequality is

\[
 \left\|F((1-s)t_i+st_{i+1})-((1-s)y_i+sy_{i+1})\right\|_2\le\epsilon.
\]

The scanner must transmit and travel forward at **every** intermediate point. The certificate uses Euclidean error, including between the vertices. The assignment visits each point on both curves in order and hence bounds their continuous Fréchet distance from above. It also bounds the distance between the two point sets in both directions. Absolute clock readings are unnecessary. The times supply one explicit matching. They need not agree with an experimental clock.

The reference is a piecewise linear path. Sampled observations alone do not identify the original continuous trajectory. A closed loop needs a closing vertex and time. Crossings, repeated vertices and zero-length segments are permitted. No hidden reset of the motor phases is allowed. The test checks a specified correspondence. Failure supplies no lower bound for other matchings or scanners.

## From endpoint discrepancies to an entire edge

Suppose \(M\ge\sup\|F''\|_2\) on an interval of width \(h\). Given upper bounds \(a,b\) on the two endpoint errors, every intermediate error is at most

\[
 a(1-s)+bs+\tfrac12Mh^2s(1-s).
\]

Indeed, subtract the linear interpolant of the scanner endpoints. Project its remainder onto any unit vector and apply the scalar linear interpolation remainder bound. The Euclidean norm follows by taking the supremum over unit directions. Add the affine interpolation of the two endpoint residuals by the triangle inequality.

Set \(c=Mh^2/2\). If \(|b-a|\ge c\) the maximum is the larger endpoint. Otherwise it equals \(a+(b-a+c)^2/(4c)\). The checker rounds \(c\) up first, then maximizes the resulting upper parabola. This preserves the full allowance at a tight endpoint when the other endpoint is well inside. Unresolved edges are bisected in both time and reference position until certified or a limit is reached. A vertex, midpoint or interval that fails to certify cannot produce a positive verdict.

## Scanner-specific acceleration bound

Use the same dyadic outward arithmetic as the [ray kernel](../realizability_2026_12_22/engine/bounds.py). For a scalar or vector function write the triple \([A,B,C]\) of uniform upper bounds on its norm and the norms of its first two time derivatives. Addition and subtraction add bounds. Scalar products, scalar-vector products and dot products use

\[
 [A,B,C]\,[a,b,c]=[Aa,Ba+Ab,Ca+2Bb+Ac].
\]

These estimates follow from the triangle inequality and Cauchy–Schwarz. A positive denominator bounded below by \(d\), with derivative bounds \(b,c\), has reciprocal bounded by \([1/d,b/d^2,c/d^2+2b^2/d^3]\).

Start at the actual launch position and transverse momentum with zero derivatives. The rotating slope vector has triple \([r,r\omega,r\omega^2]\), where \(\omega=2\pi|\nu|\) for the chosen speed in turns/s. At each stage let \([A,B,C]\) bound incident transverse momentum \(q\). The internal axial component \(H=\sqrt{n^2-q\cdot q}\) obeys

\[
 H\ge h=\sqrt{n^2-A^2},\qquad
 |H'|\le b=AB/h,\qquad |H''|\le (B^2+AC+b^2)/h.
\]

Set \(I=H-u\cdot q\), \(K=(1+r^2)(n^2-1)\), \(D=I^2-K\). Use \(I\ge h-rA>0\), the derivative bounds on \(H\) and the dot-product rule for \(u\cdot q\). On the strict positive branch, the kick \(k=(n^2-1)/(I+\sqrt D)\) satisfies

\[
 \frac{dk}{dI}=-\frac{k}{\sqrt D},\qquad
 \frac{d^2k}{dI^2}=\frac{k}{D}\left(1+\frac I{\sqrt D}\right).
\]

The factors \(k,1/\sqrt D,I/\sqrt D\) are nonincreasing in \(I>\sqrt K\), since \(K\ge0\). Evaluating at the lower incidence bound gives upper coefficients for the chain rule. The output axial component \(Z=H-k\) is bounded below by \(h-k_{\max}\). The checker requires positive lower bounds on all radicals and denominators.

Propagate the triples through the exact remaining operations, using \(G=g,g,d\) in order,

\[
 e=p+\frac{3+u\cdot p}{I}q,\quad Q=q+ku,\quad
 P=e+\frac{G-u\cdot e}{Z}Q .
\]

Update \(p,q\) to \(P,Q\). The final second derivative bound gives \(M\). All bounds apply to the analytic ray expression, including across any negative travel. Travel requires its own test.

## Coordinate bounds

The optional `metric="axis"` tests the maximum absolute coordinate error. It takes the larger endpoint component bound instead of their Euclidean norm. The Euclidean acceleration bound controls either component, so the same interpolation estimate applies. The metric is part of the proof and must be specified independently to the checker.

## Strict rays and replay

The all-phase test at each element uses \(3>r\sup\|p\|\) and \(G>r\sup\|e\|\). When this fails, the checker encloses all rotations over each accepted time interval and verifies the full set of strict optical signs directly. When the acceleration bound itself is unavailable, direct interval enclosures of the screen and reference segments give a slower fallback. Every original vertex is checked with the strict ray kernel.

The receipt contains the input digest, precision, largest certified upper error, acceleration bound when available and subdivision counts. The verifier recomputes the entire tree from the supplied rational inputs. Provide the same scanner, times, points, allowance and receipt to verify. The receipt alone is insufficient. Use independent resource limits on untrusted inputs.

Run the standard-library checks from the repository root.

~~~powershell
python -B -S -m unittest research.full18.geometric_2026_12_22.test_pathproof -v
~~~

A known 10 mm circular arc against its quarter-turn chord has midpoint error \(10-\sqrt{50}\) mm. The certified test succeeds at 2.929 mm and fails at 2.928 mm. Other regressions reject a full unintended loop between identical endpoint readings and a grazing intermediate interface at a constant spot, both of which pass a sampled check.
