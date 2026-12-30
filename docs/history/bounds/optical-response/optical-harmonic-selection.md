> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_HARMONIC_SELECTION_2026_09_27.md)

# Physical polarization, odd filters and finite rank exclusions

September 27, 2026. New v13 work. All optical numerical evaluations and
observations remain prohibited and unexecuted. This note proves exact
structural reductions and conditional finite-data necessary tests. It does
not recover unknown rotors or claim an executed optical exclusion.

## 1. Prior results and precise additional claim

The reflection identity is already in ATTACK_FINITE_DATA (September 17).
CUBIC_CONSTRUCTIVE_INVERSE (September 22) already states that, at normal
incidence, the source-independent displacement is odd in the simultaneous
tilt reversal and the source gain is even. IDENTIFIABILITY_THEORY Lemma A
already gives X/Y harmonic polarization; Lemmas B/D give first-harmonic
visibility and infinite-record dominance. CONSTRUCTIVE_ROTOR_ENTRY already
uses normal-incidence equality of the linear X/Y coefficients. None is
claimed anew.

The additions are their all-order circular support/count consequence; an
explicit retained-cell extension using the new seven-degree transport caps;
and an actual finite difference/Hankel necessary test requiring neither
recovered fundamentals, nonzero amplitudes nor separated nodes. The test
retains all18 unknowns. It becomes informative only when its declared
approximation error is sufficiently small.

## 2. Exact optical structure, including unknown source offsets

Write one-axis output as F(s; beta,p)=B(s; beta)+p G(s; beta), with shared
glass/distance/gap, effective face sines s=(s1,s2,s3), beam angle beta and
source position p. The original strict seven-degree branch has

    F(-s; -beta,-p)=-F(s; beta,p).

For a direct source check, in the original one-prism recurrence

    q=a*c+Bglass*s, T=Bglass*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, v=q*s+R*c, M=Bglass*R/(v*T),
    Pnext=M*(P+3*a/Bglass)+ell*b/v,

simultaneous (a,s,P)->(-a,-s,-P) fixes the positive roots, T,v,M and
negates q,b,Pnext. Induction through the three prisms proves reflection.
The position recurrence is affine in p. At beta=0, comparison of the
constant and p terms gives

    B(-s;0)=-B(s;0),       G(-s;0)=G(s;0).                 (1)

These identities retain arbitrary native glass and geometry, and the
source gain is the same function for both axes. Thus at normal beam,

    X=B(A*cos gamma;0)+pX*G(A*cos gamma;0),
    Y=B(A*sin gamma;0)+pY*G(A*sin gamma;0).                 (2)

Here A_j=sin(ax_j) can have either sign or be zero. No rotor is supplied.
For nonnegative multiindices nu, expand the two common torus functions in
products of cos(nu_j*gamma_j). All B coefficients b_nu of even total degree
vanish; all G coefficients g_nu of odd total degree vanish. Consequently:

* Every odd X coefficient and its phase-shifted Y coefficient are the SAME
  b_nu, independent of both source offsets.
* Every even coefficient pair is (pX*g_nu,pY*g_nu). Across different even
  nu these pairs have rank at most one, including either or both zero
  sources. The division-free relation is
  aX_nu*aY_mu-aY_nu*aX_mu=0.

These are necessary shared physical coefficient constraints, not a claim
that arbitrary coefficients satisfying them form an optical system.

For zero beam and zero source, put

    Z0(gamma)=B(A*cos gamma;0)+i B(A*sin gamma;0).

If m is a signed lattice index, q(m) counts its nonzero coordinates and
k=sum(m_j), its coefficient is

    zeta_m=2^(-q(m))*b_abs(m)*[1+i*exp(-i*pi*k/2)].          (3)

Equation (1) removes even k. The bracket in (3) is 2 when k=1 mod4 and
zero when k=3 mod4. Thus the EXACT support obeys

    sum(m_j)=1 mod4.                                      (4)

This is a lattice selection rule, not a one-sided temporal spectrum:
signed unknown speeds can make m.N either positive or negative. Arbitrary
nonzero beams/sources do not inherit (4) without an explicit allowance.

The shell |m|_1=j has 4j^2+2 labels. At odd j, opposite labels partition
it equally between residues1 and3 modulo4. Hence (4) leaves 2j^2+1 labels
on odd shells and none on even shells. Through degrees1/2,3/4,5/6, the
potential mode counts are respectively 3,22,73. The corresponding common
real Chebyshev coefficient counts are 3,13,34. This improves the generic
three-torus counts7,25,63,129,231,377 without fixing glasses or geometry.
Aliases and vanishing coefficients can only reduce the actual node count.

## 3. A finite odd projection on retained unknown-rotor cells

Choose an integer lag L with 1<=L<200 and fixed odd integers o_j, possibly
negative. For a candidate frequency tuple define

    delta_j=pi*(L*N_j/10-o_j).

On the exact clock t_k=k/20 this is the discrepancy between the actual lag
phase and a simultaneous odd half-turn. Phases cancel from this expression
and remain unknown. Define the finite filter

    (D_L z)_k=(z_k-z_(k+L))/2,   0<=k<200-L.               (5)

For the same candidate let its arbitrary-beam/source torus response be Z,
and define its odd part

    O(gamma)=[Z(gamma)-Z(gamma+pi*(1,1,1))]/2.

O has exactly zero coefficients whenever sum(m_j) is even. The frozen
seven-degree bound |F_sj|<d*U_j, U=(49,44,56), gives for EACH real axis

    |D_L F-O_axis| <= R_L,
    R_L=(d/2)*sum_j U_j*|A_j|*min(2,|delta_j|).            (6)

Proof: compare the second endpoint with the exact antipodal effective-sine
vector. Its j-th discrepancy is at most |A_j|*min(2,|delta_j|); integrate
the original derivative along the independent effective-sine cube and
divide by two. This uses the same unknown hardware and source throughout.

For a whole cell, replace d and |A_j| by proved upper bounds and bound
|L*N_j/10-o_j| over the ORIGINAL frequency interval. Use pi<22/7 for a
rational version. No nearest-integer selection or frequency recovery is
assumed. Every chosen o_j yields a valid bound; a poor choice is merely
weak. Collisions, zero wedges and all original endpoints remain included.
The complex error in (6) is at most sqrt(2)*R_L.

At exact odd half-periods R_L=0, the filtered response has 6,44,146
potential labels through degrees1/2,3/4,5/6. In particular a fourth-order
odd model has44 labels rather than129. This assertion holds for arbitrary
native beam/source and all shared hardware in the seven-degree domain.

Exact odd half-periods force the speeds to be rationally commensurate.
Harmonic aliases are therefore intrinsic. This reduction must not be sold
as a well-conditioned separated-node recovery theorem. Near such cells,
small filter mismatch competes with small harmonic separation. The rank
test below deliberately does not require separation.

## 4. Circular refinement without fixing source offsets

At normal beam (1) gives

    [F(s;0,p)-F(-s;0,p)]/2=B(s;0).

Thus the same finite filter cancels arbitrary native pX,pY exactly at an
exact odd half-period, and its paired output is Z0 with support (4).
For unknown beams use the frozen bound, in degrees,

    |F_betaDegrees| < (286/315)*d.

Moving the beam to zero at each of the two filter endpoints costs at most

    E_beta,a=(286/315)*d*|beta_a|                          (7)

per axis after the division by two. A whole cell uses its beam radii about
zero and d upper bound; those are upper bounds on the original cell, not
new equalities. Comparing the normal-beam filtered signal with Z0 then
uses (6), whose derivative bound is uniform over all native sources.
Consequently the complex discrepancy from Z0 is at most

    rho_circ=sqrt((R_L+E_beta,X)^2+(R_L+E_beta,Y)^2).        (8)

This covers open18-coordinate cells with arbitrary native sources,
glasses and geometry, small but unknown beam angles, and unknown rotors
near the declared odd-half-period relation. It does not require an exact
normal-incidence candidate.

There is also an UNFILTERED retained-cell version with completely arbitrary
native candidate frequencies. Since G<1331/512, its discrepancy from Z0
is bounded per axis by

    E_raw,a=(286/315)*d*|beta_a|+(1331/512)*|p_a|.          (9)

This uses a small-beam/small-source cell hierarchy instead of a
near-half-period hierarchy. All coordinates may vary; the other parts of
the prior are not deleted when the bound is uninformative.

## 5. Explicit selected tails and finite Hankel necessary test

Suppose a source-bound holomorphic strip and norm certificate supplies
rho>0 and |Z|<=M on |Im(gamma_j)|<rho for every point of the region under
test. The same norm bounds its odd projection. For the circular variants
use the norm of the corresponding Z0 instead. A common bound M_axis on EACH
output axis's holomorphic extension THROUGHOUT THAT COMPLEX STRIP gives
M=2*M_axis; a bound only on real torus values is insufficient. Put
r=exp(-rho), and let s be the smallest odd
integer strictly greater than truncation degree K. Contour shifting and
the selected shell count give the odd-tail bound

    T_odd(K)=M*r^s*[(4*s^2+2)/(1-r^2)
                +16*s*r^2/(1-r^2)^2
                +16*r^2*(1+r^2)/(1-r^2)^3].              (10)

For a circular-support response the bound is T_circ(K)=T_odd(K)/2, with
the SAME meaning of its declared complex norm M. These are bounds on
Fourier truncations, not physical Taylor remainders. They require the
complex branch/norm premise; real smoothness alone is insufficient.

Let n=200-L for filtered data, or n=200 for the raw variant. Denote the
selected count by q, and the chosen structural mismatch by rho_struct
(sqrt(2)*R_L, (8), or the Euclidean combination of (9)). If the observation
error is at most eta in each full-record real-axis RMS norm, then the
complex n-vector approximation error obeys

    ||e||_2 <= E=20*eta+sqrt(n)*(rho_struct+T_selected).   (11)

Indeed ||D_L||_(2->2)<=1: half the sum of the two restriction norms is
at most the full vector norm. Equivalently each filtered real-axis RMS
error is at most sqrt(200/n)*eta. Noise is charged once. For a pointwise
per-axis allowance, the filtered allowance remains that same allowance.

Build an ell by (n-ell+1) Hankel matrix from the finite complex vector.
Any sum of at most q sampled exponentials has Hankel rank at most q,
including repeated/aliased nodes and zero amplitudes. Each error entry
appears at most mu=min(ell,n-ell+1) times, so

    sigma_(q+1)(H(data)) <= sqrt(mu)*E.                    (12)

This follows from the Hankel Frobenius bound and the variational singular
value inequality. A certified strict lower bound violating (12) excludes
every candidate in the declared region. No recovered fundamentals,
amplitude floor, regular pencil, Diophantine condition or division by a
frequency difference is needed. A failed test is unresolved, not evidence
of feasibility or rotor identification.

An exact certificate can instead choose a (q+1)-square Hankel minor C and
prove C* C-lambda I positive semidefinite with lambda>mu*E^2, using outward
rational bounds and exact linear algebra. Every rank-q model has a singular
corresponding minor, so this also certifies exclusion. Unknown frequencies
and phases are never estimated by this rank test. Whole-cell strip,
mismatch and error certificates must be bound to the candidate region.

An informative rank test needs n>=2q+1, one more sample than the cited
2q-sample reconstruction theorem. For q44, filtered rank tests require
L<=111; for q73 they require L<=53. The reconstruction counts alone would
give112 and54. Raw q73 fits within200. Integer stride p must further obey
(2q)*p<=n-1 for this rank test; dropping samples cannot be ignored.

## 6. Limits and controls

The separate SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27 note supplies the
uniform original-model strip rho=1/128, M_axis=1000 (M=2000). These
constants are too coarse to make the present low-order tail bounds
useful by itself. Even the first omitted circular shell at degree6 has99
labels, so its contribution to the stated upper-bound formula is
2000*99*exp(-7/128)>180000, using exp(-1/128)>127/128.
This is a lower bound on an overly large UPPER-BOUND FORMULA, not a lower
bound on the physical tail. It proves no optical ambiguity or noise floor.
That global strip certificate supplies existence and an honest finite
bound, subject to its separate source audit; useful exclusions still need tighter
regional strips, structured remainder bounds, or the original optical
constraints. No such bound is invented here.

The exact controls independently expand free odd polynomial monomials into
Laurent coefficients; check original one-stage reflection/source affinity,
selected shell counts and tails; and verify finite-filter energy and an
exact nonoptical Hankel obstruction. No actual optical record, parameter
state, derivative or numerical expression is constructed. The rank test
is proved, not integrated into the frozen cover driver or executed on
optical data. Files: `experiments/optical_harmonic_selection_2026_09_27.py`
and `optical_harmonic_selection.json` in the current result directory.
