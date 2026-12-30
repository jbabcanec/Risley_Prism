> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_EXACT_AMBIGUITY_2026_09_17.md)

# Exact nonzero-wedge ambiguity from a stationary first prism

September 17, 2026. Mathematical and exact polynomial/scalar controls only.
No optical forward evaluation, optical inverse decision, recovery search or
archive campaign was executed. The scope is the original full18 prior and
the exact reduced per-axis mathematical forward map, with physical order
preserved. The recent `HANDOFF.md`, `DIARY.md`, forward model and existing
failure theory were read before this derivation.

## 1. The new exact family and its limitation

**Result.** A stationary first prism with a strictly nonzero wedge has an
exact ambiguity with the unknown source beam. Its wedge magnitude, phase and
glass index can vary independently while compensating the two unknown beam
angles and two unknown beam positions. Keeping the ray entering prism two
unchanged preserves the entire downstream scan. This gives a three-dimensional
fiber of exactly equal observations, even with two nonzero rotating downstream
wedges and a nonconstant observed scan.

This goes beyond the already documented zero-wedge/flat-plate compensation:
all three wedges in the explicit construction below are bounded away from
zero. The result is nevertheless on the **stationary-first-prism stratum
\(N_1=0\)**. It is not a generic ambiguity, does not establish ambiguity when
all three speeds are nonzero, and cannot explain truth centers with certified
locally injective neighborhoods. No archived failure is classified here.

Two explicit family members have first-wedge angles 1 and 2 degrees and
identical ideal observations at every time. Thus, already at \(\eta=0\), every
estimator has worst native-coordinate error at least 0.5 degrees over these
compatible systems. This exceeds the strict 0.001 target by a wide margin.
Neither denser sampling nor arbitrarily long observations removes this fiber.

## 2. The optical interface between an unknown source and the downstream scan

At the flat entry of prism two, each axis has two ray coordinates: position
\(P\) and air direction, represented by the unit pair \((u,v)\) with
\(v>0\). A stationary first prism and a constant source produce constant
values of these coordinates. The subsequent model depends on the upstream
block only through

\[
                    (P_x,u_x/v_x,P_y,u_y/v_y).
 \tag{1}
\]

This is an exact factorization through four effective beam coordinates.
It is not an assertion that these four coordinates are themselves globally
identifiable when the downstream parameters are also unknown.

The upstream block contains seven free coordinates
\((a_{x,1},a_{y,1},n_1,\beta_x,\beta_y,b_x,b_y)\) once \(N_1=0\) is fixed.
The explicit formulas below show a three-dimensional smooth fiber, rather
than relying only on a dimension count. A complete inverse must retain this
fiber if the observation permits it; reporting only four effective coordinates
would not satisfy the requested full18 output contract.

## 3. General stationary-prism compensation

Use radians inside this section's trigonometric functions. For one axis, let
the first exit face have unit-normal components \((s,c)\), where \(c>0\),
\(s^2+c^2=1\), and \(m=s/c\). The two axes are coupled by the original rotor:

\[
 s_x=\sin a_{x,1}\cos a_{y,1},\qquad
 s_y=\sin a_{x,1}\sin a_{y,1}.
\]

They are constant because \(N_1=0\). Prescribe an outgoing unit ray \((u,v)\)
and its position \(P\) at entry two. The prescription is a construction of an
ambiguity family, not calibrated information given to an inverse algorithm.
Write

\[
 h=cu+sv,\quad \chi=cv-su>0,\quad D=\sqrt{n^2-h^2},
\]

\[
 x=ch-sD,\qquad B=sh+cD.
 \tag{2}
\]

These are the reverse Snell formulas in
[OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md).
Require \(B>0, |x|<1\), put \(z=\sqrt{1-x^2}\), and define

\[
 q_0=x/z,\qquad g=x/B,\qquad q=u/v,
\]

\[
 e=\frac{P-Gq}{1-mq},\qquad
 b=(1-mg)e-3g-6q_0,\qquad \beta=\arcsin x.
 \tag{3}
\]

Here \(G=\mathrm{gap}\). Since \(\chi=cv(1-mq)>0\), the first denominator
in (3) is positive. The source position is \(b\) and the source angle is
\(\beta\). At entry one the position is \(b+6q_0\), so the exact tilted
exit intersection is

\[
 \frac{b+6q_0+3g}{1-mg}=e.
\]

Propagation to entry two gives \((1-mq)e+Gq=P\). Equations (2) preserve the
desired outgoing direction. Apply (2)--(3) independently on both axes, using
their shared physically allowed normal components, to preserve all four
coordinates in (1).

Near a strictly admissible stationary-first system whose source coordinates
are interior to their prior, small changes of the first wedge, phase and
index preserve the required inequalities and prior membership by continuity.
The construction is smooth there. The first three changed physical coordinates
are themselves independent coordinates of the family, so the resulting
full18 fiber has dimension at least three. Positivity and source-prior
conditions must be retained; the general formulas alone do not establish
large allowable excursions.

### Stationary-prefix corollary

More generally, let the first \(k\) physical prisms be stationary, for
\(k=1\) or \(2\), with all their wedges allowed to be nonzero. Fix the
geometry and all downstream parameters. Suppose the prefix is strictly
transmitted and forward, its source lies in the interior of the beam prior,
and the \(3k\) adjustable prefix wedge/phase/index coordinates have a
full-dimensional local prior neighborhood. Then the constant ray at the flat
entry of prism \(k+1\) has an at-least-\(3k\)-dimensional local full18 fiber.

To prove this, vary those \(3k\) prefix coordinates and propagate the fixed
outgoing direction backward through each stationary prism using (2). The
strict branch makes these reverse maps smooth. Reverse the positions as
well: each prism's position gain at fixed directions is

\[
 A=\frac{1-mq}{1-mg}>0.
\]

The numerator is positive because \(\chi=cv(1-mq)>0\); the denominator is
positive by the existing glass-intersection margin. Thus the composed
position gain is nonzero and uniquely determines a compensating source
position on each axis. Source and prefix admissibility persist for small
changes by continuity. The original \(3k\) prefix coordinates are coordinate
projections of the resulting family, so its dimension is at least \(3k\).
Downstream state and parameters are unchanged, preserving whatever sampled
or all-time admissibility the baseline downstream trace possessed.

This gives six continuous ambiguity directions for a stationary two-prism
prefix feeding a rotating third prism. It is a local fiber statement;
without additional bounds it does not promise a large distant excursion.

## 4. An explicit prior-contained family with three nonzero wedges

Choose native degree-valued parameters

\[
 a\in[1,2],\qquad \varphi\in[-10,10],\qquad n\in[7/5,17/10].
\]

For each axis, set

\[
 s_x=\sin(a\pi/180)\cos(\varphi\pi/180),\qquad
 s_y=\sin(a\pi/180)\sin(\varphi\pi/180),
\]

and, separately for either value \(s\), define

\[
 c=\sqrt{1-s^2},\quad D=\sqrt{n^2-s^2},\quad
 x=s(c-D),\quad B=s^2+cD,\quad z=\sqrt{1-x^2},
\]

\[
 \beta_{\rm deg}=\frac{180}{\pi}\arcsin x,\qquad
 b=-6x/z-3x/B.
 \tag{4}
\]

The full18 vector is

\[
 \theta(a,\varphi,n)=
 [0,1,3,\ a,1,1,\ \varphi,0,0,\ n,3/2,3/2,\
        100,6,\ \beta_x,\beta_y,\ b_x,b_y].
 \tag{5}
\]

The order is physical: the stationary prism is first and the two rotating
prisms remain second and third. No canonical permutation is applied. A rule
requiring descending speed magnitude would be an additional prior restriction
and would exclude this particular construction; that restriction is not part
of the original full18 box used here.

All three wedges in (5) are nonzero. The two downstream speeds, 1 and 3 Hz,
are both nonzero and distinct. Varying \(a,\varphi,n\) changes physical
parameters, with the source coordinates compensated as in (4).

### Exact identities establishing equal observations

Using only \(c^2+s^2=1\) and \(D^2+s^2=n^2\),

\[
 x^2+B^2=n^2,\qquad cx+sB=s,\qquad cB-sx=D>0.
 \tag{6}
\]

Thus the forward exit's tangential component is \(h=s\), its transmitted
root is \(\chi=\sqrt{1-s^2}=c>0\), and the outgoing direction is

\[
                         (u,v)=(cs-sc,s^2+c^2)=(0,1).
\]

The source choice makes \(b+6q_0=-3g\), hence the exit position is exactly
zero. Entry two therefore receives the vertical ray at position zero on both
axes, independently of \((a,\varphi,n)\). All subsequent physical parameters
are identical, so all systems (5) have identical outputs **at every time**.
This proves equality of the full position observation, not only equality of a
latent direction or a paraxial approximation.

### Prior and strict-branch bounds

Since \(a\le2^\circ\), \(|s|<1/25\) and \(c>24/25\). The index range
\([7/5,17/10]\) is strictly inside the original stored binary64 index prior.
In particular, the exact rational 1.3 is not used as a physical endpoint.
For bounds only, use \(13/10\le n\le181/100\). Because
\(D^2-c^2=n^2-1>0\),

\[
 |x|=|s|(D-c)\le\frac1{25}
      \left(\frac{181}{100}-\frac{24}{25}\right)=\frac{17}{500}.
\]

Consequently

\[
 z>99/100,\qquad B>6/5,\qquad |q_0|<1/25,\qquad |g|<1/25,
\]

\[
                 |b|<9/25<5,\qquad |\beta|_{\rm rad}<1/25<5\pi/180.
\]

The inequality for \(B\) uses its positivity and (6), then
\(B^2=n^2-x^2\). Every beam angle is below 5 degrees and every wedge below
2 degrees. The all-time strict branch bounds proved in
[OUTSIDE_OBSERVABILITY_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_OBSERVABILITY_2026_09_17.md)
therefore apply to the entire family: exit root at least \(6/7\), outgoing
vertical component at least \(4/5\), and glass propagation denominator
at least \(49/50\). No admissibility test on selected samples is substituted
for that uniform proof.

### The common scan is nonconstant

At \(t=1/4\), the second and third x-normal components vanish because their
phases are \(\pi/2\) and \(3\pi/2\). The vertical ray at zero entering
prism two remains at x=0 through both x-axis traces, so the final x coordinate
is zero.

At \(t=0\), both downstream x-normal components are strictly positive.
Prism two receives \(x=0\), and its outgoing horizontal component is
\(s(nc-\sqrt{1-n^2s^2})>0\), since the difference of the squared positive
terms is \(n^2-1>0\). Its exit position is zero and its following gap is 6,
so entry three has strictly positive position and slope. At prism three,
\(B>1\ge v\) and the tangential identity
\(c(u-x)=s(B-v)\) gives a strictly positive outgoing direction.
Its glass intersection has positive position. The final propagation term is
positive because the established bound \(|e_3|\le32\), \(|m_3|\le1/24\)
implies \(100-m_3e_3>0\). Thus the final x coordinate is strictly positive.

Both times belong to the exact \(dt=1/20\) grid: indices 0 and 5. The
ambiguity is therefore compatible with an explicitly nonconstant sampled
scan, as well as a nonconstant continuous-time trace. This argument uses
symbolic signs and established bounds; no scan array was generated.

### A distant pair and native accuracy

Take \(\theta(1,0,3/2)\) and \(\theta(2,0,3/2)\). Their first wedge angles
differ by exactly one degree, and their observations agree exactly. For any
estimated full18 vector, one of those two admissible systems is at least
half a degree away in that coordinate. This is an impossibility statement
for arbitrary estimator outputs, hence also for estimates constrained to be
physically compatible. It applies to the ideal \(\eta=0\) model directly,
without inserting a noise allowance to manufacture ambiguity.

## 5. A separate exact exclusion: elementary sampled-rotor aliases

The obvious rotor alias/reflection mechanism does not produce a hidden
nonzero-wedge duplicate inside this prior. For one prism define the shared
complex normal on the exact grid

\[
 r_k=\sin(a_x\pi/180)
       \exp\{i(a_y\pi/180+2\pi Nk/20)\}.
\]

**Two-sample rotor proposition.** Suppose two allowed nonzero-wedge triples
\((N,a_x,a_y)\) and \((N',a_x',a_y')\) have the same \(r_0,r_1\). Then the
triples are equal.

**Proof.** Equality of \(|r_0|\) implies \(a_x'=a_x\) or \(-a_x\), because
sine is strictly monotone on the wedge interval. Opposite signs would require
a phase difference of 180 degrees modulo 360, impossible when both phases lie
in \([-18,18]\). The remaining alternative gives equal phase as well.
Divide \(r_1\) by the nonzero \(r_0\): the speed difference must be an integer
multiple of 20 Hz. Its allowed magnitude is at most 7 Hz, so it is zero. □

This excludes a precisely stated class of structural transformations. The
normal sequences are **latent**: equality of observed positions does not
imply equality of individual normal sequences. Therefore this proposition
is not a global optical-identifiability theorem. It does not exclude
compensations involving other prisms or source/geometry parameters. At zero
wedge its division is invalid, as expected. For unordered point clouds or an
unknown time origin, different symmetry questions would arise; neither is
silently substituted for the stated sampled-position problem.

## 6. Symbolic controls and interpretation

[attack_exact_ambiguity_controls.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/attack_exact_ambiguity_controls.py)
checks (6), the reverse-direction identities and compensation numerators in
exact sparse polynomial arithmetic. Separate rational inequalities check the
prior bounds and strict-margin hypotheses. It neither imports optical code
nor constructs a full forward trace. The controls are algebraic checks of the
proof, not optical recovery evidence or an independently machine-checked
full formalization.

Output-preserving continuous transformations are a standard route to proving
structural unidentifiability; see Massonis and Villaverde,
[Finding and Breaking Lie Symmetries](https://www.mdpi.com/2073-8994/12/3/469).
The contribution here is the explicit physically admissible stationary-prism
family, its source compensation, and its nonconstant full position scan.
No novelty is claimed for the general symmetry principle.

The remaining archive-relevant question is different. Discrete ambiguities
can coexist with local identifiability; see Barreiro et al.,
[Structural Identifiability and Discrete Symmetries](https://arxiv.org/abs/2507.19884).
The continuous stationary-prism fiber above necessarily destroys local
injectivity and is not evidence of such a discrete ambiguity. Global
confinement or a distant exact alternative for the all-nonzero-speed,
locally-injective cases remains open.
