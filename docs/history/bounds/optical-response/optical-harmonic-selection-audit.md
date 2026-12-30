> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_HARMONIC_SELECTION_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of optical harmonic selection

The current OPTICAL_HARMONIC_SELECTION_2026_09_27 note and control pass
independent mathematical and source review. One scope wording issue was
corrected before this binding: a per-axis norm used to obtain M=2*M_axis
must hold throughout the COMPLEX strip, not merely on the real torus.
No remaining mathematical defect was found. This audit uses free primitive
identities, exact scalar bounds and explicitly generic complex sequences.
It executes no optical model, parameter point, record or expression.

## Reflection and circular orientation

The actual canonical scalar trace uses effective sines A*cos(gamma) and
A*sin(gamma), with the same one-axis response function for both axes when
the beam is normal. Simultaneously reversing a,s,P fixes the operands of
every positive square root, fixes T,v and M, and negates q,b and the next
position. The initial position p+6*tan(beta) has the same reflection.
Thus the original positive branch, rather than a separately chosen square
root sheet, satisfies the stated symmetry. Source affinity follows from
the original position recurrence; its multiplier is the product of the
three gains. At normal beam the source-free displacement B is odd and the
gain G is even under simultaneous effective-sine reversal.

An independent way to check the circular support and its SIGN is to shift
all three rotor phases by pi/2. Oddness gives

    Z0(gamma+(pi/2)*1)
      =-B(A*sin(gamma))+i*B(A*cos(gamma))=i*Z0(gamma).

A Fourier label m therefore survives only if exp(i*pi*sum(m)/2)=i,
equivalently sum(m)=1 mod4. This is not a statement that temporal
frequencies m.N are positive. Arbitrary source offsets generally add even
modes. Normal-beam odd projection removes those source terms exactly;
unfiltered arbitrary-source data cannot inherit the circular rule.

The shared even X/Y coefficient vectors are proportional to (pX,pY)
after accounting for the common quarter-turn phase convention. Their
division-free rank-one relation retains zero sources. These are necessary
physical coefficient identities, not a characterization of all possible
optical coefficients.

## Finite filtering, native units and retained cells

On k/20 the lag phase is 2*pi*N_j*L/20. Subtracting an odd multiple
pi*o_j gives exactly pi*(L*N_j/10-o_j). In degrees the same expression
is 18*L*N_j-180*o_j. Native phase offsets cancel. The per-axis derivative
caps d*(49,44,56) apply on the entire independent effective-sine cube,
so the straight comparison to the antipodal point remains inside their
proved domain. The half-difference supplies the factor 1/2, and sine/cosine
differences are bounded by min(2,absolute phase mismatch in radians).

For an original frequency cell, a fixed odd o_j and the maximum absolute
affine mismatch at its two endpoints give a valid bound. Choosing a poor
integer may weaken the test; it does not silently reject that part of the
cell. Glass, geometry, phases, sources, zero wedges and speed collisions
remain free. Exact odd lag relations imply commensurability, so the note
correctly avoids separated-node claims.

Moving a beam in DEGREES to zero at each endpoint costs at most
(286/315)*d*|beta| after filtering: two equal bounds divided by two leave
one, not a missing or extra factor of two. This move holds the same unknown
source fixed. At normal beam the antipodal difference then cancels it.
For the raw variant, removing the source additionally costs at most
(1331/512)*|p|. Those are whole-cell upper allowances, not exact normal
beam/source assumptions. The complex allowances are the Euclidean
combination of the two real-axis bounds.

## Mode counts and analytic tails

Independently classifying a three-dimensional l1 shell by the number of
nonzero entries gives

    sum_(k=1..3) 2^k*choose(3,k)*choose(j-1,k-1)=4*j^2+2.

Odd projection retains only odd j. On each such shell m->-m pairs the
two circular residue classes. This reproduces odd counts6,44,146 and
circular counts3,22,73 through degrees1/2,3/4,5/6. The common real
Chebyshev counts3,13,34 count nonnegative odd-total multiindices, rather
than distinct temporal nodes. Exact aliases and zero coefficients can
reduce the actual count and do not invalidate these upper bounds.

For the smallest omitted odd degree s, summing
(4*(s+2*k)^2+2)*r^(s+2*k) reproduces the note's selected-tail formula.
The circular shell counts halve that formula for the same declared
complex-function norm. The norm and strip must cover the response being
truncated over the WHOLE tested region; the odd projection preserves that
complex norm because it averages two real phase translations. Circular
variants instead use the normal-beam, source-free response's strip norm.
The complete native strip result includes that subfamily.

At rho=1/128 and M=2000 even the first omitted circular degree-seven
shell contributes more than180000 to this majorant. This evaluates a
scalar UPPER-BOUND FORMULA only. It proves neither a lower physical tail
nor an ambiguity/noise floor.

## Noise, rank and minor certificates

Let D_L be half the difference of two coordinate restrictions. Its
Euclidean operator norm is at most one. Therefore full-record per-axis
RMS allowance eta yields complex filtered l2 error at most20*eta,
independent of the shortened output length n=200-L. Expressing this as
filtered per-axis RMS requires the factor sqrt(200/n). Pointwise
allowances are preserved by averaging the two absolute errors. The
deterministic structural/tail error contributes sqrt(n) times its
pointwise complex bound; the noise term is not charged again.

A sum of q arbitrary sampled exponentials has Hankel rank at most q by
its Vandermonde outer-product factorization. Repeated nodes, cancellations
and zero amplitudes can only lower rank. Each scalar sequence error
appears at most mu=min(number of rows,number of columns) times in the
Hankel array, proving ||H(error)||_F<=sqrt(mu)*||error||_2. The singular
value and square-minor tests follow without an amplitude floor or node
separation. In particular, if a (q+1)-square data minor C satisfies
C* C-lambda I positive semidefinite and lambda>mu*E^2, no rank-q model
can be within the certified sequence error E. Equality does not justify
exclusion. Complex conjugate transpose is essential.

An informative rank test requires at least q+1 rows AND q+1 columns,
hence n>=2q+1. With200 original samples this gives L<=111 forq44 and
L<=53 forq73. Stride p additionally requires2*q*p<=n-1. The note correctly
distinguishes these counts from a2q-sample reconstruction theorem.

The independent control uses generic filter matrices, exact Hankel
multiplicities, free rank factorizations and a complex minor fixture
different from the author's real one. It does not execute a physical
filter or instantiate optical observations. The theorem remains a
conditional necessary test: strip/error/source bindings and a certified
strict data inequality are required to exclude an actual optical cell.
Its failure is unresolved. Blind full18 recovery and useful optical-tail
accuracy are not established here.

Files: `experiments/optical_harmonic_selection_independent_audit_2026_09_27.py`
and `experiments/results/universal_attack_2026_09_27/optical_harmonic_selection_independent_audit.json`.
The report binds the current author note, control and report, the independent
audit files, and the analytic and transport premises. All optical execution
counters are zero.
