> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_TRIANGULAR_READOUT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the triangular seven-degree readout

September 27, 2026. The final author note and control are
`SEVEN_DEGREE_TRIANGULAR_READOUT_2026_09_27.md` and
`experiments/seven_degree_triangular_readout_2026_09_27.py`. This independent
review finds no mathematical defect in their conditional reconstruction
theorem or finite-error accounting. No optical function, state, record,
derivative box, inverse iteration or contractor is evaluated.

## Exact source and sample structure

The exact supplied rates (5/8,5/4,5/2), zero phases and rational times k/20
give Y rows k=0,8,4,2 equal to (0,0,0), (1,0,0), (sqrt(2)/2,1,0) and
(sin(pi/8),sqrt(2)/2,1). The X row2 has third component exactly zero.
Independent symbolic rotor identities verify every entry. These are not
floating-point trigonometric identities or guarantees for a perturbed rotor.

The flat Y-source offset correctly includes both initial source propagation
and final workpiece propagation. Starting with p+6*t and adding three glass
legs 3*a/B_i plus air legs g*t,g*t,d*t gives

    F_flat=p+(6+2g+d)*t+3*a*sum_i(1/B_i).

The independent control reconstructs this free identity and source-inspects
the canonical source distance and reduced-graph initial6 term. No numerical
flat ray is generated. Using an earlier offset that omitted d*t would be
incorrect; the author uses the complete expression.

## Clipped scalar inversion and finite precision

For a continuous scalar f with secant lower slope m>0 on a closed interval,
the clipped inverse T_f exists for every target y, including targets outside
the endpoint image. For every x in the interval,

    |T_f(y)-x| <= |y-f(x)|/m.

Inside the image this is the lower-slope inequality. Below or above it,
endpoint clipping only decreases the relevant distance. Thus intermediate
rounding/noise need not leave an exact root in the next scalar image.

Starting from the whole parameter interval preserves the clipped solution.
A midpoint enclosure [l,u] enclosing f(mid), of width <=nu, supports strict
comparisons y<l and y>u. If neither holds, |f(mid)-y|<=nu and midpoint error
is <=nu/m. After J retained halves, the remaining midpoint error is at most
the original half-width divided by2^J. The combined bound is the maximum
of those two errors, and needs at most J midpoint queries and no endpoint
queries. The proof handles equality without an exact equality oracle.

The independent controls use exact affine and cubic scalar functions with
skewed interval enclosures. They verify the bracket invariant, ambiguous
comparisons, exact endpoints, zero query budgets and targets outside the
image. Four different free triangular systems additionally exercise noisy
targets, initial source arithmetic, returned-coordinate rounding, clipping
at intermediate stages and a final affine-source quotient. These are generic
monotone functions, not optical examples or scan observations.

## Error propagation and the final constants

The optical theorem's m=3d/400 is uniform because each triangular pivot
rotor component is exactly one. At each approximate stage the other wedge
sines and source are clipped to their allowed intervals. Errors in previous
coordinates enter through the uniform column caps d*(49,44,56), and source
error through Gplus=1331/512. The lower slope converts their summed output
effect into the next wedge error. This proves the author's recurrences
against any compatible native inner point; no noisy uniqueness is assumed.

Using sqrt(2)/2<3/4 and sin(pi/8)<2/5 independently reconstructs

    C2=1+(400/3)*49*(3/4)=4901,
    C3=1+(400/3)[49*(2/5)+44*(3/4)*C2]=64701043/3.

For the last source, X row2 eliminates the third wedge error exactly. Its
inverse-source floor G>3/8, d<=200 and q<1 give coefficient

    X=(1600/3)*(49+33*4901).

There is no additional previous Y-source term in that step: the canonical
axes have independent source coordinates, and its effect has already
entered the recovered wedge errors. Source clipping is nonexpansive.

The exact ideal J38 margins pass independent rational comparisons for all
three angles and both sources, with114 scalar queries. The final finite
arithmetic contract uses J40, epsilon=2^-60, query enclosure width <=epsilon,
each affine-source error <=epsilon, returned sine rounding <=epsilon and
final angle-conversion rounding <=epsilon degree. Since m>=3/8, its common
stage tolerance is bounded by

    w=1/(8*2^40)+(2035/192)*epsilon,
    2035/192=1+8/3+1331/192.

The terms are respectively returned-sine rounding, query-width/m, and
Y-source error times Gplus/m. The author explicitly includes all three.
Angle error is <=(2000/33)*C_j*w+epsilon; X-source error is <=epsilon+X*w.
Every one is strictly below0.001 by exact rational comparison. A separate
J38 arithmetic comparison in the audit is only an additional free bound,
not a change to the author's final J40/120-query contract.

The per-axis RMS convention is also correct: a selected single coordinate
may have error sqrt(N)*eta. It cannot automatically receive eta. The stated
perturbation recurrences can saturate their native width caps; no useful
experimental noise threshold follows from these coarse constants alone.

## Quantifiers and limits

This is a constructive five-coordinate INNER theorem with thirteen outer
coordinates supplied. It retains their entire allowed hardware range but
does not estimate them. The three unknown wedges can start anywhere in
the seven-degree interval. Exact nominal rotor zeros give triangularity;
the nearby sign-design family has a separate injectivity proof but is not
covered by this algorithm. Original prism ordering and the exact sampling
grid remain essential.

Finite oracle calls are not a bit-complexity, runtime or implementation
parity result. The prescribed value/source enclosures must actually be
provided at the requested precision, with known-hardware representation
errors included. The source theorem supplies positive physical branch
margins, while useful enclosure execution remains untested here. A finite
returned point lies in the native inner box but is not automatically a fit
of the entire record. Full18 recovery and general seven-degree inversion
remain outside this result.

Evidence: the independently written
`experiments/seven_degree_triangular_readout_independent_audit_2026_09_27.py`
and source-hashed report
`experiments/results/universal_attack_2026_09_27/seven_degree_triangular_readout_independent_audit.json`.
