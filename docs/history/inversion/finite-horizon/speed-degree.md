> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_SPEED_DEGREE_2026_09_17.md)

# Only three coordinates carry the time-index degree

September 17, 2026. Continuation of the fixed T5 attack. Read HANDOFF.md and
the latest DIARY.md first. This note is symbolic degree accounting, not an
optical evaluation, inverse decision, observation-array read or recovery run.

## Result

The preceding [finite construction](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md)
gave a geometric candidate bound growing as K^14 per support, where K is the
largest integer time index. Its fourteen nonlinear variables were grouped
together. Only three of them are speed-chart variables. Separating these
three variables gives an explicit bound growing as **K^3**, with the same
complete physical branches, original priors, four/five affine unknowns and
strict-limit semantics. This is a refinement of the existing construction,
not a new algorithm or a runtime theorem.

The remaining constants and support counts are still enormous. Keeping the
previous nine-root representation and its unpruned support list, at K=199
and 400 scalar observations the bounds become approximately 1.251e352 and
1.895e355 for ordinary and compatible-center queries. Each is smaller than
the preceding bound by a factor of approximately 4.771e22. Neither number
is useful execution evidence; an upper-bound reduction is not a measured
speedup or proof that this many candidates are necessary.

## 1. Rotor substitution with separate degree groups

Use the same exact chart and rational grid t=k*Delta. For each prism let
h=tan(pi*Delta*N), a=tan(pi*ax/180), p=tan(pi*ay/360). Define the real integer
polynomials C_k,S_k by

    C_k(h)+i S_k(h)=(1+i h)^(2k).

Then the instantaneous rotor components are

    V=a*((1-p^2)C_k-2p S_k)/D_k,
    W=a*((1-p^2)S_k+2p C_k)/D_k,
    D_k=(1+p^2)(1+h^2)^k > 0.                         (1)

The axes can interchange V and W. All phases and speeds remain unknown.
These are exact polynomial identities; no numerical rotor is evaluated.

Take any instantaneous polynomial of total degree at most d in the six
rotor components, indices, beam tangents, named optical roots and affine
coordinates. Substitute (1) and clear the three denominators by multiplying
by product_i D_(i,k)^d. A monomial using e_i rotor factors from prism i has
speed degree at most 2k e_i+2k(d-e_i)=2kd in h_i. Its phase denominators
and numerators contribute at most 6d to the combined phase degree. Each
rotor factor also contributes one wedge tangent; adding the untouched
nonspeed physical degree costs at most another d. Consequently

    degree in each h_i <= 2kd,
    total degree in the other eleven nonlinear variables <= 7d,
    total degree in all selected optical roots <= d.       (2)

The bounds intentionally ignore cancellations and correlations among
monomial degrees. They hold before any root equations are used to reduce
expressions. Clearing denominators introduces no new root-variable power.
All denominators in (1) are strictly positive on the real chart.

The existing instantaneous degree ledger has d<=28 for root equations,
active observation bands and physical guards. Thus for K>=1 every equation
has group-degree bound

    A=56K(H1+H2+H3)+196Y+28Z.                             (3)

H_i denotes the one-variable group h_i; Y denotes the other eleven
nonlinear variables; Z denotes R selected root variables. Prior and native
center faces are linear in chart coordinates and satisfy these bounds too.
For K=0 use max(1,56K) in place of 56K to include speed prior faces; no
information about speeds is obtained from a zero-time observation.

## 2. Exact coefficient bound

Keep l=4 affine coordinates for ordinary queries or l=5 including center
slack, r active inequalities, and R selected optical roots. The multiplier
group has R+r variables. Root equations contain no affine variable; every
active inequality is affine in that group. Differentiation does not increase
any of the group degrees in (3). The earlier multihomogeneous product becomes

    A^R (A+E)^r (A+E+Lambda)^(14+R) (A+Lambda)^l.         (4)

Extract the coefficient of

    H1 H2 H3 Y^11 Z^R E^l Lambda^(R+r).

With invalid binomial coefficients equal to zero, put

    C_l(r,R)=sum_i binom(r,i) binom(14+R,l-i)
                       *binom(14+R+i,R+r).

After choosing the E and Lambda factors, the remaining power is A^(14+R).
Its indicated coefficient gives the bound

    B_(l,r,R)(K)
      =C_l(r,R)*(14+R)!/(11! R!)*(56K)^3*196^11*28^R.   (5)

The saturation equation vP-1 has the only occurrence of v. Its degree-one
term is forced in coefficient extraction, exactly as in the previous proof.
Components lying on P=0 do not invalidate a bound on isolated candidates
outside that divisor. Finiteness, positive-branch filtering and the exact
ordered limits are inherited from the previous construction without change.

This application uses the classical isolated-root multihomogeneous theorem
in [Verschelde, lecture 7, slide 15](https://homepages.math.uic.edu/~jan/mcs563s14/multihomogenization.pdf).
It does not assume generic optical observations or a smooth projective
closure. Auxiliary genericity remains confined to the proved independent
constraint levels and objective perturbations.

## 3. Consequences and limits

For the previous exhaustive list, substitute R=9r ordinarily and R=9(r-1)
for the center query, then sum binom(s,r)*B over l<=r<=14+l. These choices
are upper bounds on the selected root count. The new bound is increasing
in R. Keeping s=6836 or 6874 and K=199 gives the values stated above.

The improvement factor is independent of r,R and l:

    old/new = [28(6K+7)]^14 /
                 [2184*(56K)^3*196^11],                (6)

because 14!/11!=2184. For fixed support counts, time-index growth is cubic.
If the record grows with K, support enumeration also grows; the combined
old support upper estimates become O(s^18 K^3) and O(s^19 K^3), with very
large fixed constants. These are geometric candidate counts, not bit
complexity, memory requirements or arithmetic-operation bounds.

A shorter certified subrecord would lower both s and K in generation, but
deleting observations requires a proof that the omitted constraints follow.
The remaining observations still need exact filtering unless such a proof
is supplied. Renaming a time origin can move high time degrees into phase
prior constraints; it is not a free reduction. The bound for intended rational
times cannot be transferred to literal stored timestamps without using their
own common-base integer exponents.

This advance sharpens the computation analysis and identifies which variables
need sparse treatment. It does not establish useful complete confinement from
an observation, so T5 remains open. T10 is still deferred.

## 4. Executable controls

The companion [script](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/t5_speed_degree_controls.py) checks
exact rotor polynomial identities, denominator-degree accounting on monomials,
independent coefficient extraction on small synthetic systems, and the integer
candidate totals and ratios. It never imports or evaluates an optical model.
Its frozen [report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_speed_degree_2026_09_17/controls.json)
binds this note and the supporting source files. These controls check the
algebraic bookkeeping; they do not formally verify the complete optical theorem.
