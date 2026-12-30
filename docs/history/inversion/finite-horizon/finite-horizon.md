> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_FINITE_HORIZON_2026_09_17.md)

# T5 route test: finite observation horizons need a preserved function ring

September 17, 2026. Symbolic and synthetic scalar mathematics only. No optical
evaluation, inverse decision, scan fixture or archive input. The target remains
complete global confinement of the original full18 inverse. This note does not
close T5 or change its acceptance criterion.

The external route examined here is finite observability through ideals of
output differences. It has a sound complete stopping certificate in the
polynomial setting. Two specific gaps prevent treating it as a solution for
the present finite optical scan: a fixed-reference plateau is not that
certificate, and sampled principal-root regularity does not provide the
invariant analytic domain required by an extension to optical outputs.

## 1. A plateau at one reference state can be misleading

For a polynomial state map f and output h, fix a reference state sigma and
write

    J_k = < h(f^j(x)) - h(f^j(sigma)) : 0 <= j <= k >.

Noetherianity gives eventual stabilization of this ascending chain. Alone it
does not mean every inclusion before stabilization is strict, or that the
first equality J_k=J_(k+1) proves permanent stabilization. The distinction is
relevant to finite observability methods such as
[Kawano and Ohtsuka, 2011, Section 3.1](https://skoge.folk.ntnu.no/prost/proceedings/ifac11-proceedings/data/html/papers/0336.pdf).
Their polynomial setting requires both the transition and output to be
polynomial. The following is an independent exact test of the stronger
one-step stopping inference, not a rejection of eventual finite generation.

Take

    f(x,y) = (xy+1, y),  h(x,y)=x,  sigma=(0,0).

The reference outputs are 0,1,1,1,..., whereas the first three difference
polynomials are

    x,  xy,  xy^2+y.

Thus J_0=J_1=<x>, but J_2=<x,y>. The third observation eliminates alternatives
that the first two retain. This occurs in a two-state polynomial system and
has nothing to do with numerical rounding or optical singularities.

## 2. Pair-state ideals give a correct complete stopping certificate

Keep both initial states as variables and let

    g_(j,a)(x,z) = h_a(f^j(x)) - h_a(f^j(z)),
    I_k = < g_(j,a) : 0 <= j <= k, all output coordinates a >.

Let P be pullback by the polynomial map (x,z) -> (f(x),f(z)). Then
P(g_(j,a))=g_(j+1,a). If I_(k+1)=I_k, the pullback of every generator of I_k
is in I_k, hence P(I_k) is contained in I_k. Induction now puts every later
output-difference polynomial in I_k. Consequently two states with identical
outputs through k have identical outputs forever.

This is constructive when polynomial ideal membership is available: provide
identities expressing the next generators as polynomial combinations of the
current ones. Those identities can be verified by exact arithmetic. The
paired polynomial ring is Noetherian, so some such stabilization exists.
For the preceding example, I_2 is exactly <x-X,y-Y> and is invariant. The
first fixed-reference plateau does not pass this paired test.

The certificate classifies equality of complete output sequences. It does not
assert parameter uniqueness, bound a noisy inverse, or by itself specify a
useful maximum prefix length. In particular no bound of 200 samples follows
from the number of physical parameters or from Noetherianity alone.

## 3. The analytic algebraic extension has an extra domain obligation

For an open semialgebraic domain U, the ring of Nash functions (analytic
algebraic functions on U) is Noetherian; this fact is recorded in
[Mostowski, 1976, introduction](https://www.numdam.org/item/ASNSP_1976_4_3_2_245_0.pdf).
The preceding paired-ideal argument therefore extends to a Nash map f:U->U
and Nash output h:U->R^r, using the ring on U x U. Invariance of the common
domain makes pullback an endomorphism of the same ring at every step.

This is a sufficient route for a globally analytic invariant model. It is not
an effective optical horizon computation: no membership procedure, explicit
stabilization index, or noise bound is supplied by invoking the ring theorem.

The optical rotor transition is polynomial in sine/cosine state variables,
but its output uses selected positive roots and branch inequalities. Regularity
at the retained sample times does not establish one invariant domain on which
every future output is analytic. Extending a model with new algebraic root
variables at each step also does not exhibit a polynomial transition on one
fixed finite state space. The exact finite-scan graph remains valid, but this
extra infinite-horizon inference needs a separate proof.

## 4. Strict sampled roots still allow arbitrarily delayed information

Here is a counterexample to that inference in a broader algebraic observation
class. It is deliberately not asserted to be a realizable optical system.
Use the fixed compact state space

    1 <= a <= 2,  C^2+S^2=1,  u^2+v^2=1,

with polynomial transition keeping a,C,S constant and rotating

    u_next=C*u-S*v,  v_next=S*u+C*v.

Its semialgebraic output is

    h=a*(sqrt(u^2)-u),

with the nonnegative principal root. For any chosen prefix index K>=0, set

    p=12*(K+1)+1,  C+iS=exp(2*pi*i/p),  (u_0,v_0)=(1,0).

Compare a=1 and a=2 with the same other initial coordinates. These are exact
algebraic states. Since p>12K, all k from 0 through K have

    0 <= 2*pi*k/p < pi/6,
    u_k > sqrt(3)/2,  sqrt(u_k^2)=u_k,  h_k=0.

The two records agree throughout the chosen prefix, with a uniform strict
root margin exceeding sqrt(3)/2. Their native amplitude coordinates differ
by one. At the later integer k_star=(p-1)/2,

    u_(k_star)=-cos(pi/p)<0,

so their outputs differ. No integer sample has u_k=0: that would require
4k=p*(2l+1), impossible because p is odd. Thus every sampled principal root
on both infinite sequences is strictly positive, not merely the prefix roots.

The output is not analytic on the full invariant circle at u=0. Removing those
points does not leave a common invariant open domain for all allowed rotations.
That is the missing hypothesis. This fixed compact system therefore has no
uniform finite prefix distinguishing all different infinite output sequences,
even though the chosen pairs have strictly regular sampled roots and a fixed
nonzero parameter separation. The result does not contradict polynomial-output
observability, the Nash invariant-domain argument, or generic-time sampling
theorems on a common analytic interval.

## 5. Consequence for the locked T5 target

The existing 200-sample optical problem cannot be closed by declaring that its
polynomial rotor has a finite state dimension, or by observing a plateau at
one fitted reference. An applicable paired invariant-ring certificate would
be valuable, but it must preserve the actual optical branch/domain and prove
that the available prefix is sufficient. It would still have to classify the
resulting equivalence classes at strict native tolerance .001 and handle the
declared deterministic observation bands.

None of those optical obligations is established here. The older exact
finite-data ambiguity and exact algebraic decision theorems remain unchanged.
This route test identifies an invalid shortcut and a correctly scoped repair;
it is not complete global confinement.

## Controls

`experiments/t5_finite_horizon_controls.py` checks exact polynomial ideal
membership/nonmembership, pullback invariance in the synthetic example,
unit-circle preservation and rational/parity arithmetic for the delayed
information family. The general statements have the algebraic proofs above;
finite controls do not replace those proofs. No optical source is imported.
