# Exact fits at the edge of a measurement band

[contact.py](contact.py) · [Tests](test_regular.py) · [Nine exact observations](../regular/nine_exact.json) · [Existence proof](../regular/nine_exact_receipt.json)

An observation at zero tolerance asks for an equality of real quantities. Rounding a fitted scanner to rational coordinates can violate that equality even when the true root is very close. The certificate below identifies a particular real scanner by a small box and a system with a unique root on a chosen slice of the hardware domain. This proves feasibility. A different scanner elsewhere in the prior might work too.

## The equations to certify

For each distinct assigned time intersect all closed bands in each coordinate. This is done using exact fractions. For every intersection of width at most \(10^{-8}\) mm, prescribe its midpoint as an equality. This choice is a sufficient construction and can miss feasible settings. The number of such equalities \(n\) must be between 1 and 18 for this route. Every other band must hold everywhere on the final box. Each physical sign must be strictly positive throughout the box, at every supplied time.

Let \(F\) be the vector of the \(n\) selected coordinates minus their respective targets. For \(n<18\), a floating-point column selection chooses \(n\) parameters to vary and fixes the rest at the proposed values. The verifier accepts any distinct selection with a successful proof. For 18 equalities there are no fixed parameters. The selected offsets, gap and distance are eliminated first by exact integer row operations. With all four present this is a four-column linear solve followed by the Schur complement in the remaining variables.

## Integer certificate

Let \(z\) be the rational center on that slice. The selected half-widths are \(w_i/R\) in native units, with the fixed integer weights in the source and \(R=2^{74}\). Use directed dyadic interval arithmetic of scale \(S=2^{192}\). Enclose \(S F(z)\) in integer intervals \(f_i\) and \(S\,DF(X)\) in integer intervals \(J_{ij}\) on the box \(X\). Angular enclosures use the exact rational starting turns and the full range of the products with each time. Angular derivatives use \(2\pi\) in turns and \(2\pi t\) in Hz. The positive Snell branch is differentiated through the roots, interfaces and actual travel to the next reference plane.

Take the integer midpoint matrix \(A\) by rounding each interval's midpoint down. Compute an integer matrix \(B\) and a positive integer \(d\) by fraction-free elimination and check the identity \(BA=dI\) exactly. With absolute values of intervals denoting upper bounds, verify in every selected coordinate that

\[
 \sum_k |B_{ik}|
 \left(R |f_k| + \sum_j |J_{kj}-A_{kj}| w_j\right) < d w_i.
\]

Indeed, the map \(N(x)=x-BS F(x)/d\) has derivative \(B(A-S DF(x))/d\). The displayed inequality, integrated on the line from \(z\) to each box point, puts \(N(X)\) in the interior of \(X\). Dropping the residual term also proves a contraction in the weighted maximum norm. Its fixed point exists, is unique within the slice and satisfies \(F=0\) since \(B\) is invertible. All prior and travel checks use the full box. The remaining bands hold there by direct interval evaluation.

Discovery may update the center using Newton corrections and may fail. No discovery choice enters verification except through the supplied center and chosen columns. The final inclusion is recomputed with the standard library. This certificate gives an implicit scanner. Substituting the rounded center into a zero-width band is not the certificate.

## What this does not decide

A singular root, a prior boundary, more than eighteen independent requests for equality, or an unsuccessful initializer may defeat this test. None implies impossibility. The [algebraic fallback](algebraic.md) covers assigned rational clocks in principle. The [14-dimensional interval cover](fiber_cover.md) and the [projected search](projected.md) provide the other accelerated paths.
