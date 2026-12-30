# Exact scanner construction and replay

`decision_backend.py` provides three interfaces on the finite rational-time coupled model. All comparisons use the closed componentwise data bands and the original open optical guards.

| Call | Result |
| --- | --- |
| `certify_chart(times, pairs, epsilon, chart)` | Traces a proposed native chart with exact algebraic arithmetic. A verified YES contains the scanner and its full graph assignment. A rejected point identifies a failed prior condition or measured row. |
| `verify_algebraic_model(graph, receipt)` | Reconstructs each coordinate and checks every original polynomial equality and inequality. The caller compiles the graph from the supplied workpiece and tolerance. |
| `try_decision(times, pairs, epsilon, seconds)` | Runs the time-bounded exact search. A verified YES is final. An unrestricted active-subset UNSAT supplies row indices to the polynomial refutation search, and an interruption supplies no conclusion. The main driver applies an external worker deadline. |

## One scanner, exact at all times supplied

The prior gates have a unique lift computed with comparisons and rational field operations. For clock denominator \(D\) put \(m=D/20\). The standard complex step is \(\exp(2i\arctan v)\). The cosine of the principal fine step is the **largest real root** of \(T_m(X)-\cos(2\arctan v)\), where \(T_m\) is the Chebyshev polynomial. Among the angles that multiply to the standard step, \(|2\arctan v|/m\) is nearest zero modulo a full revolution. The sign of the sine is the sign of \(v\). For powers of two a positive half-angle square root suffices at each step. Products on the unit circle recover positive and negative sample powers with the native phase anchored at time zero.

At each interface let \(q\) denote incoming transverse optical momentum, \(u\) the tilted surface slope and \(H=\sqrt{n^2-|q|^2}\) the positive internal axial momentum. Set \(A=q+uH\), \(D_u=1+|u|^2\) and \(c=u\cdot A\). Vector Snell gives outgoing momentum \((A-uZ,Z)\). Its unit norm implies

\[
 Z=\frac{c+\sqrt{c^2+D_u(1-|A|^2)}}{D_u}.
\]

The outgoing normal component equals the displayed square root. Strict positivity selects the physical root and excludes grazing. The constructor also tests incoming incidence, forward axial propagation, and both positive flight lengths before comparing the screen coordinates. This procedure returns a failing row or every auxiliary value needed to replay the original graph.

## Finite refinement

Let \(S_A\) be the set of scanners satisfying the measurements indexed by \(A\) and the original prior. Every full-record solution lies in \(S_A\). An exact candidate from \(S_A\) can be traced over all times. If it fails row \(i\), then \(i\notin A\). Replacing \(A\) by \(A\cup\{i\}\) preserves every full-record solution and removes that candidate. At most \(K-|A|\) row additions are possible for \(K\) readings. The native speed coordinates agree across subsets even when their internal clock denominators differ. A resource interruption can occur during any subset solve. The separate fair full-graph procedure supplies the termination theorem.

## Evidence format and checks

The `algebraic_graph_model_v1` receipt stores one value per graph variable. A rational is an exact fraction string. An irrational is an integer polynomial in ascending coefficient order with a one-based index among its distinct real roots in increasing order. Replay uses exact arithmetic and root isolation, independent of the satisfiability search. A fully rational receipt needs only the Python standard library. Algebraic replay uses the repository's isolated Z3 real-algebraic arithmetic library. The reported native frequencies and angles are approximations to the inverse chart of the exact coordinates.

`python -B research/full18/total_decision_2026_11_18/backend_checks.py` exercises a nonconstant 200-reading scan at exact tolerance zero, with 11,711 graph coordinates. It also checks a moving scan on a signed, irregular clock with a repeated reading, closed-band contacts at \(10^{-30}\), an irrational native speed exactly at the prior endpoint, an incorrect conjugate, and a corrupted forward-flight value. These are point-construction and replay checks for supplied scanners.

Separate end-to-end attempts at unseeded exact search on this machine used a 15-second internal solver allowance. One zero spot at time zero returned pending in 15.30 seconds. The exact observations \((1,0),(0,1)\) at times \(0,1/20\) returned pending in 15.42 seconds. These timings include Python overhead and vary with solver order and machine load. Neither interruption excludes a scanner. The user-facing total procedure handles such interruptions by continuing proof search.
