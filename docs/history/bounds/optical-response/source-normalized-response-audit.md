> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_NORMALIZED_RESPONSE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the source-normalized regional inverse criterion

No defect was found in SOURCE_NORMALIZED_RESPONSE_2026_09_27.md. The theorem
is conditional on bounds over the entire convex wedge region with the
hardware and rotor design fixed. It does not establish those optical bounds,
global full18 confinement or a seven-degree inverse. This review executes
free identities and a distinct nonoptical three-coordinate example only.

For r=(Y-B)/(dG), direct differentiation gives

    -D_j r = F_vj/(dG)+(r-z)*D_j logG

for any chosen z. This is an algebraic identity even if z is the clipped
normalized source mean. Its right-hand z dependence cancels. Multiplication
by fixed centered sample weights removes a scalar z and every derivative of
a source estimator. It is essential that the weights, distance and wedge
scales are fixed in these partial derivatives; the full18 discussion correctly
forbids treating unknown rotors or geometry as fixed quantities.

Let H be the centered Gram matrix and let the combined error vector have
sample RMS norm at most b. For a direction x, the error quadratic form is
bounded by sqrt(x^T H x)*b*||x||. If H>=gI and b<sqrt(g), write
A=x^T H x/||x||^2. The function A-b*sqrt(A) is increasing for A>=g,
because its derivative is at least1-b/(2sqrt(g))>0. Thus the stated lower
margin g-b*sqrt(g) is valid, even when H has a large upper eigenvalue.
The operator upper estimate follows from the bilinear Cauchy inequality
and ||H||<=3h. The residual and logarithmic-gain bounds must hold throughout
the convex region; small residual at a compatible point is insufficient.

The source mean is a smooth quotient followed by scalar clipping. Its
gradient bound uses the same combined error norm, yielding ||u_bar||+b.
Clipping is nonexpansive, so the bound extends through endpoint transitions.
The moment map itself does not use this clipped estimator and remains smooth.

For deterministic record error, ||<u_tilde*f>||<=sqrt(||H||)*RMS(f) is
the appropriate finite-matrix norm. At a compatible point f=e/(dG), giving
the note's eta/(dG_min) dependence. Strong monotonicity and the variational
inequality imply the distance-to-compatible-point bound without assuming
the projected solution is a feature root. Comparing two candidates requires
compatibility with the same observed record; the diameter bound has factor2.
The physical source error cancels d, and clipping retains the native interval.

The independent fixture uses six rows u=b+/-e_j/2, j=1,2,3, with
b=(1/8,-1/8,1/16), distinct positive sample gains a_k, and

    t_k=u_k.v, G_k=a_k*(1+t_k^2), B_k=d*G_k*t_k, Y_k=0.

On V=[-1/8,1/8]^3, r=-t and Psi=H*v with H=I/12 exactly. The clipped
source interval[-1/100,1/100] has both saturated and unsaturated regions.
Nevertheless the two apparent derivative errors cancel for arbitrary z,
including at the transitions. Conservative independent bounds certify
m=1/16 and L=1/3, with a projected-step squared factor at most247/256.
This extends the author example to a noncentered design and actual clipping
transitions. It remains a generic example, not a native rotor sequence or
an optical recovery trial.

The original full18 interval-fiber and pair-elimination statements are prior
results, correctly credited in the author note. Positive gain normalization
can change enclosure quality, but it does not alter the exact compatible set.
At zero gain the division-free fallback is necessary. Both native source
intervals and all unknown geometry remain part of the full18 problem.

The newer SEVEN_DEGREE_GAIN_REFINEMENT note strengthens the physical
fixed-wedge source-noise factor from the author's still-valid conservative
value to8/3. That new floor is independently audited separately; it does
not discharge this note's actual whole-region ratio/residual inequalities.
