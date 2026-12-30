> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_FINITE_DATA_2026_09_17.md)

# A finite-grid ambiguity with every prism moving and every wedge nonzero

September 17, 2026. Mathematics and exact scalar timestamp controls only.
No optical model evaluation, inverse decision, archive read or recovery run.
Research context: `HANDOFF.md`, `DIARY.md`, `FINISH_LINE.md`.

## Result and time contract

On the declared exact mathematical grid \(t_k=k/20\), the original full18
prior contains strictly physical systems with three nonzero wedges and three
nonzero speeds whose entire sampled scans agree exactly, while their native
parameter maximum distance is \(0.02\). Thus at some ideal observations,
already at \(\eta=0\), every estimator has worst-case native error at least
\(0.01\). This excludes the requested strict error below \(0.001\).

The proof exhibits an explicit admissible parameter cube and proves that it
contains such a pair. It does not locate the pair, determine its common scan,
or classify every observation produced by the cube. This is a resonant
sampling/speed-collision stratum, not a generic ambiguity theorem.

The exact-grid contract is the one used in `algebraic_graph.py` and
`exact_prior.py`. It differs from the literal binary64 timestamp vector in
`fmodel.py`. Section 5 proves a separate finite-noise consequence for the
mathematical model at those stored timestamps. No noiseless conclusion about
the stored-time map, or certified comparison with `core.fast_forward` output,
is silently inferred.

## 1. Repeated joint rotor configurations bound the data dimension

Fix the three speeds and arbitrary observation times \(t_0,\ldots,t_{K-1}\).
Define an equivalence relation on sample indices by

\[
 k\sim\ell\quad\Longleftrightarrow\quad
 N_i(t_k-t_\ell)\in\mathbb Z\quad(i=1,2,3).
\]

Let \(m\) be the number of equivalence classes. The normal quadratures are

\[
 s_{x,i}(t)=\sin(a_{x,i})\cos(2\pi N_it+a_{y,i}\pi/180),\qquad
 s_{y,i}(t)=\sin(a_{x,i})\sin(2\pi N_it+a_{y,i}\pi/180),
\]

with wedge angles converted to radians inside the sine. Therefore equivalent
indices have the same complete ordered optical system for every choice of the
remaining parameters. The instantaneous canonical model has no time-dependent
state or memory beyond these rotor angles. Its full \(2K\)-coordinate record
is a fixed replication of \(m\) output pairs. This statement does not exchange
prisms, recover hidden normals from positions, or use a paraxial approximation.

Let \(C\) be a native-coordinate cube of dimension \(d\), holding the speeds
and any other chosen coordinates fixed. Suppose the exact optical map is
continuous throughout \(C\); strict physical margins suffice. The observation
map on \(C\) then factors continuously through \(\mathbb R^{2m}\).

**Finite-configuration theorem.** If \(d>2m\), every such cube of positive
native half-width \(\epsilon\) contains opposite boundary points with identical
full observations and native maximum distance exactly \(2\epsilon\).

**Proof.** Write its center as \(\theta_0\), and let \(J\) insert the \(d\)
varying native coordinates into the full18 vector. On the Euclidean sphere
\(S^{d-1}\), define the continuous odd cube-boundary parametrization

\[
 b(v)=\epsilon\frac{v}{\|v\|_\infty},\qquad
 H(v)=G(\theta_0+Jb(v))\in\mathbb R^{2m},
\]

where \(G\) retains one output pair per equivalence class. Pad \(H\) with
zero coordinates to obtain a map into \(\mathbb R^{d-1}\). Borsuk--Ulam gives
some \(v\) with \(H(v)=H(-v)\). Replication gives equality of the full scans.
Because \(\|b(v)\|_\infty=\epsilon\), the native distance between the two
full18 parameters is exactly \(2\epsilon\). This uses no assumption about
the rank or surjectivity of \(G\). The required topological theorem is stated
and proved in [Borsuk's original paper](https://www.impan.pl/en/publishing-house/journals-and-series/fundamenta-mathematicae/all/20/0/93008/drei-satze-uber-die-n-dimensionale-euklidische-sphare);
the standard sphere-to-Euclidean-space form appears as Theorem 1 in
[Arora's Princeton lecture](https://www.cs.princeton.edu/courses/archive/spring05/cos598B/lec13.pdf).

At fixed speeds, all fifteen nonspeed native coordinates are available at an
interior strictly physical point. Hence \(m\le7\) forbids injectivity on any
open nonspeed neighborhood. At least eight distinct joint rotor configurations
are necessary for such local injection; eight are not asserted sufficient.
The neighborhood statement means that every neighborhood contains an
ambiguous pair, not that every particular central fiber is nontrivial.

## 2. Explicit six-configuration family in the original prior

Take the full18 center

\[
 \theta_0=(10/3,10/3,10/3,\;1,1,1,\;0,0,0,\;
 3/2,3/2,3/2,\;100,6,\;0,0,0,0).
\]

The coordinate order is the repository's native order. Speeds are in Hz;
angular native coordinates are degrees. Fix the speeds and beam positions.
Vary the thirteen coordinates numbered 3 through 15 in zero-based indexing
(the three wedges, three phases, three indices, two geometry distances and
two beam angles) independently by at most
\(\epsilon=1/100\). Denote the resulting cube by \(C_6\).

All of this cube is strictly inside the original prior:

- Wedges lie in \([0.99,1.01]\) degrees, so every wedge is nonzero.
- Phases and beam angles lie in \([-0.01,0.01]\) degrees.
- Indices lie in \([1.49,1.51]\), inside both original binary64 endpoints.
- Workpiece distance lies in \([99.99,100.01]\); gap in \([5.99,6.01]\).
- Every speed equals the nonzero exact real number \(10/3<3.5\).

Uniform strict physical validity follows from Section 2 of
`OUTSIDE_OBSERVABILITY_2026_09_17.md`: its entire subfamily with wedges at most
2 degrees and beam angles at most 5 degrees is valid at every real time,
with complete original index/geometry/source priors. In particular its bounds
\(\chi\ge6/7\), outgoing vertical component \(>4/5\), and propagation
denominator \(\ge283/288\) establish continuity on this cube without testing
any optical trajectory. No closure or grazing limit is used.

At \(t_k=k/20\), each rotor increment is \(k/6\) cycles. The joint
configuration depends only on \(k\bmod6\), and these are exactly six distinct
states whenever the record includes the first six indices. Thus \(d=13>12=2m\).
The theorem produces \(\theta_+,\theta_-\in C_6\) with

\[
 F(\theta_+)(k/20)=F(\theta_-)(k/20)\quad\text{for every integer }k,
 \qquad \|\theta_+-\theta_-\|_\infty=1/50.
\]

In particular, the complete 200-point record agrees. Increasing the number of
samples or the duration while retaining this exact 20 Hz grid does not remove
the obstruction. Changing the duration while holding the count fixed generally
changes the grid and is not covered by that statement.

The fixed witness coordinates are not supplied to an inverse solver. Both
systems remain admissible explanations under the complete original full18
unknown-parameter problem. Restricting to this cube proves a worst-case
obstruction for that larger problem.

Every member of \(C_6\) has a nonconstant sampled scan. Here are explicit
sign bounds, so this does not depend on a numerical trajectory. At index zero,
all three horizontal projected normals exceed \(1/60\), since
\(\sin(0.99^\circ)\cos(0.01^\circ)>1/60\). For the horizontal incoming
beam, \(x_0>-1/5000\), \(q_0>-1/4000\); thus the position at the first flat
entry is \(p_1=6q_0>-3/2000\). The old all-time bounds give \(B\ge6/5\),
\(1-mg\ge49/50\), and \(|q|\le5/8\). Hence \(g_1>-1/5000\) and
\(e_1=(p_1+3g_1)/(1-mg_1)>-1/400\). The exact identity

\[
 u-x=\frac{s(B-v)}{c}
\]

and \(v\le1\) imply \(u_1-x_0>s/5>1/300\), so
\(q_1\ge u_1>3/1000\). Because \(0<1-mq_1<1\), the next entry position
obeys
\(p_2=(1-mq_1)e_1+\mathrm{gap}\,q_1>-1/400+5(3/1000)=1/80>0\).
Positive \(x,s,p\) then keep \(g,e,q\) and each later position positive;
the final horizontal output at index zero is positive. At index three all
normals reverse sign. The per-axis equations are odd under simultaneous
reflection of the horizontal ray, normals and source position. Applying the
index-zero argument to the negated beam angle, still in this cube, shows the
index-three horizontal output is negative. Thus the ambiguous pair proved
above consists of systems with nonconstant sampled scans. This particular
sign proof is asserted for \(C_6\), not for the seven-state construction.

## 3. Seven configurations and the quantitative inference consequence

Replace all three speeds by \(20/7\), and permit all fifteen nonspeed
coordinates to vary by \(1/100\), including both source positions about zero.
Call this cube \(C_7\). The same prior and all-time physical bounds hold.
Now \(m=7\), \(d=15\), and \(S^{14}\to\mathbb R^{14}\) gives the same
\(0.02\) separation. More generally, with speeds \(20p_i/q\), the joint
period is \(q/\gcd(q,p_1,p_2,p_3)\). Sign choices \(p_i=\pm1\) also give
six- and seven-state examples within the original speed bounds.

For either cube let \(y\) be the common ideal-grid observation. The exact
compatible set contains both endpoints. For any estimator output
\(\widehat\theta(y)\), whether or not physically compatible,

\[
 \max\{\|\widehat\theta-\theta_+\|_\infty,
          \|\widehat\theta-\theta_-\|_\infty\}
 \ge\tfrac12\|\theta_+-\theta_-\|_\infty=0.01.
\]

Thus this is an arbitrary-estimator, deterministic, noiseless accuracy
obstruction at some ideal observations. It does not rest on a weak-wedge
noise estimate. No coordinate's identity as the maximally separated one is
needed because the acceptance criterion is the native coordinate maximum.

There is also a local fiber statement on the strict interior of either cube.
The observation map there is real analytic. Let \(r\) be its maximal derivative
rank. Where rank equals \(r\), it is constant on a neighborhood, so the
constant-rank theorem gives a local compatible fiber of dimension \(d-r\),
at least \(d-2m\). This maximal-rank locus is open and dense: if \(r>0\),
a nonzero maximal minor is analytic and cannot vanish on an open subset of
the connected cube interior; if \(r=0\), the map is constant there.
Consequently the thirteen-coordinate six-state slice has local fibers of
dimension at least one on an open dense subset; freeing both beam positions
gives dimension at least three. The full fifteen-coordinate seven-state cube
has dimension at least one. We neither calculate \(r\) nor assert that every
central fiber has this regular form. This local statement supplies no uniform
native excursion or tolerance floor at an arbitrarily specified center;
the quantitative \(0.01\) conclusion comes from the separate boundary argument.

## 4. What this says about structural continuation

The result is an exact finite-data obstruction with nonzero speeds and wedges,
beyond the stationary-prefix and zero-wedge constructions. The chosen speeds
collide exactly in magnitude and resonate with the sampling rate. It does not
imply that arbitrary speed collisions cause ambiguity. It neither identifies
an all-time symmetry of this family nor proves the constructed pair's off-grid
traces differ. Either possibility leaves the finite-data conclusion intact.

The final-rotor branch-visibility lemma concerns an independently varying
rotor and a known upstream coefficient field. In this family the sampled rotor
configurations take only six or seven values. An algebraic branch divisor or
an all-time separation argument alone cannot turn these repeated values into
more independent observations. The obstruction does not rule out a finite-data
theorem on a suitably restricted family or for different sampling schedules.

There is no recovery count, archive classification or completed exceptional-case
algorithm here. The theorem adds a necessary finite-data condition to T6 and
a precise counterexample to unrestricted fixed-grid uniqueness in T5.

## 5. Literal stored timestamps: a separate small-noise statement

The mathematical grids above use exact rational times. The canonical source
instead constructs
`np.arange(0, 10.0, 10.0 / 200)[:200]`, whose binary64 entries are interpreted
as exact data by the validated forward model. They are not all equal to the
rational numbers \(k/20\). Likewise, the exact witness speeds \(10/3\) and
\(20/7\) must not be silently rounded to binary64 parameters.

The old uniform finite-difference result nevertheless transfers the ambiguity
to a small deterministic allowance at the stored times without evaluating
either optical trace. Its output sensitivity to prism-normal differences is

\[
 |\Delta F_{\rm axis}|\le\sum_{j=1}^3 M_j |\Delta s_j|,
 \qquad(M_1,M_2,M_3)=(1352,1208,1043).
\]

At fixed system parameters in the small-angle subfamily,
\(|s_j(t)-s_j(t')|\le (1/25)(2\pi|N_j|)|t-t'|\).
Using \(\pi<22/7\) and \(|N_j|\le7/2\), each axis is time-Lipschitz with

\[
 L=\frac{22}{25}(1352+1208+1043)=\frac{79266}{25}<3200.
\]

The proof is valid for arbitrary times and does not require interpreting the
rotor increment as a permitted change of its native initial phase. All normal
and physical margins used in that proof hold throughout the rotations.

For any alternative timestamp vector \(\widetilde t_k\), put
\(\delta_t=\max_k|\widetilde t_k-k/20|\). The exact-grid Borsuk pair obeys

\[
 \|F_{\widetilde t}(\theta_+)-F_{\widetilde t}(\theta_-)\|_\infty
 \le2L\delta_t.
\]

Exact scalar evaluation of the canonical timestamp expression under NumPy
2.3.5 gives

\[
 \delta_t=\frac1{703687441776640},\qquad
 2L\delta_t=\frac{39633}{4398046511104000}
             \approx9.01150088\times10^{-12}.
\]

At the midpoint of these two *mathematical stored-time* outputs, allowance
\(\eta=L\delta_t\) makes both compatible and retains the \(0.01\) minimax
native floor. At the clean mathematical observation
\(y=F_{\widetilde t}(\theta_+)\), allowance \(\eta=2L\delta_t\) suffices.
Both conclusions also hold for larger allowances. They do not prove exact
equality when \(\eta=0\) on the stored-time map, and do not cover arbitrary
additional perturbations already filling the allowance. Actual floating optical
outputs require their own certified discrepancy bound, which is not provided
here. The exact-grid noiseless result remains logically separate.

**Nearby distinct speeds at finite noise.** For the six-state pair, replace
the speed vector of both endpoints by
\((10/3-\delta,10/3,10/3+\delta)\), with \(0<\delta<1/6\). All speeds are
now distinct and nonzero, and all other coordinates stay fixed. These new
systems remain all-time physical, retain native separation \(0.02\), and
lie in the original prior. At times with \(|t|\le T\), the change in each
endpoint's output is bounded by

\[
 C_NT\delta,\qquad C_N=\frac{44}{7}\frac{3603}{25}
       =\frac{158532}{175}.
\]

Thus their stored-time output midpoint admits both with allowance
\(\eta=C_NT\delta+L\delta_t\). For \(T=10\) and \(\delta=10^{-10}\), this
allowance is strictly below \(10^{-6}\). At either clean endpoint output,
twice this allowance suffices. This is a finite-noise obstruction at extremely
close distinct speeds, not a noiseless ambiguity theorem away from collisions.

## 6. Reproducible controls and proof status

`experiments/attack_finite_data_controls.py` checks exact modular rotor periods,
data/domain dimensions, the complete native cube against exact original prior
endpoints, the previously proved physical-family hypotheses, antipodal cube
normalization on rational control vectors, and the timestamp Lipschitz bound.
It imports no optical model. NumPy is used solely to reproduce the timestamp
expression; every resulting discrepancy is converted to an exact rational.
Reports bind this note, the control source and relevant model sources by hash,
and use exclusive output creation.

These scalar controls do not numerically find a Borsuk pair or machine-check
Borsuk--Ulam. The proof is the explicit application above of the cited
topological theorem. No individual optical value is computed.
