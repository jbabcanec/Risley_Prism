> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/STRUCTURED_SLICE_NOISE_AUDIT_2026_09_22.md)

# Physical slice conditioning: an exact compensated family

September 22, 2026. Independent mathematical audit. This is a deterministic
finite-noise obstruction for one normal-incidence, zero-offset last-prism
slice. It is not an obstruction for the full eighteen-parameter moving
record, and it says nothing adverse about exact noiseless recovery. T5 is
unchanged and remains open.

The unrestricted 25-coefficient matrix can be avoided, but the remaining
physical inverse still has real weak directions. The example below uses a
moderate nonzero wedge and has large optical margins. The bound is for the
entire continuous slice, so adding slice sample points cannot remove it.

## 1. Exact physical response and the compensated family

At normal incidence and Q=0, write A>0 for the sine of the wedge angle.
For |u|<=1 the guarded response is

    X(u;A,n,d) = d tan(arcsin(nAu) - arcsin(Au)).

The trigonometric identity

    tan(arcsin(ns)-arcsin(s))
      = (n^2-1)s/[sqrt(1-s^2)+n sqrt(1-n^2 s^2)]

is exact on the stated branch. Put

    R(n)=n^2-n+1,
    b=A^2 R(n),
    g=d(n-1)A.

For fixed positive b,g, define a physical family

    A(n)=sqrt(b/R(n)),
    d(n)=g/[(n-1)A(n)].

With z=b u^2, the response becomes

    X_n(u)=g u/D(n,z),
    D(n,z)=[r+nq]/(n+1),
    r=sqrt(1-z/R(n)),
    q=sqrt(1-n^2 z/R(n)).                         (1)

Because 1+n^3=(n+1)R(n), the constant and first-order terms of D in z
are independent of n. More explicitly, the exact identity

    sqrt(1-v)=1-v/2-v^2/[2(1+sqrt(1-v))^2]

gives

    D(n,z)=1-z/2-z^2 E(n,z),
    E(n,z)=[(1+r)^(-2)+n^5(1+q)^(-2)]
             /[2(n+1)R(n)^2].                    (2)

Thus every member shares the coefficients g and gb/2 of u and u^3.
Their first possible difference is at order u^5. This cancellation is
within the physical parameter family, not in an unrestricted polynomial
coefficient space.

## 2. A uniform exact bound for a concrete pair

Take

    n0=3/2,   A0=1/10,  d0=100,
    b=7/400,  g=5,
    n1=7511/5000=1.5022,
    A1^2=437500/43860121,
    d1^2=438601210000/44135847.                   (3)

The second distance is between 99 and 100; its wedge sine is between
0.099 and 0.1. Both systems are inside the original wedge, glass and
distance prior. Both have normal incoming rays and zero offset.

For every n in [3/2,1503/1000] and z in [0,7/400], we have

    R>=7/4,  R'=2n-1<=1003/500,  r,q>=49/50.

Indeed z/R<=1/100 and n^2z/R<1/40, so the square-root lower bounds
are conservative. These inequalities also give strict transmitted and
positive-axis optical margins throughout the whole family and slice.
In particular D>=49/50.

Here is a reproducible rational bound on the only derivative needed.
At fixed z,

    r_n=zR'/(2R^2r),
    q_n=-z n(2-n)/(2R^2q).

Set B=(1+r)^(-2)+n^5(1+q)^(-2). Then

    B_n=-2r_n/(1+r)^3+5n^4/(1+q)^2
                         -2n^5q_n/(1+q)^3,
    E_n=B_n/[2(n+1)R^2]
                -E[1/(n+1)+2R'/R].              (4)

For compact exact constants, write

    N=1503/1000, L=7/4, Z=7/400, c=49/50, H=1003/500,
    U=ZH/(2L^2c),  V=Z/(2L^2c),
    Bmax=(1+N^5)/(1+c)^2,
    Bnmax=2U/(1+c)^3+5N^4/(1+c)^2+2N^5V/(1+c)^3,
    K=Bnmax/[5L^2]+Bmax/[5L^2] * [2/5+2H/L].

Using n(2-n)<=1 in (4) proves |E_n|<=K. Rational arithmetic gives

    K=3705608826597335855693/4550171677734375000000 < 1.

Consequently the mean-value theorem and (2) imply, uniformly for |u|<=1,

    |X_n1(u)-X_n0(u)|
      <= g|u| z^2 |n1-n0| K/[D(n0,z)D(n1,z)]
      < 5 (7/400)^2 (11/5000)/(49/50)^2
       = 11/3136000
       < 3.508e-6.                               (5)

This is a finite-error bound on exact physical responses, with no
linearization, statistical interpretation, fitted tail, or unverified
floating-point computation. The displayed rational derivative constant
and parameter identities were independently evaluated using Python's
exact Fraction arithmetic.

Reproduction: `python experiments/structured_last_prism_control.py` checks
the rational K, both parameter identities, guard bounds, the uniform
response bound and the native-index separation. Its saved result is
`experiments/results/structured_last_prism_2026_09_22/control.json`.

## 3. What the bound establishes

Let the observed whole slice be the midpoint of the two responses.
Both physical systems are compatible with deterministic error allowance

    eta=11/6272000 < 1.754e-6.

Their glass indices differ by 0.0022. Any estimate of the glass index
therefore has error at least 0.0011 for one of the two compatible systems.
No algorithm can guarantee native-coordinate maximum error below 0.001
from this slice at that allowance. The same conclusion holds at the
larger allowance 1e-5. The substantial distance difference strengthens,
but is not needed for, this elementary two-point minimax argument.

This does not exclude a useful deterministic bound on many other slices,
or with stronger side information, or at smaller allowance. It does not
contradict a globally unique exact normal-incidence inverse: the two
responses differ, just by little. It also does not prove ambiguity for a
full moving three-prism record, whose other upstream states and second
axis can supply additional information. It shows precisely why retaining
the physical constraints removes the artificial 25-coefficient problem
without automatically making every slice stable at the target precision.

## 4. Independent audit of the four-magnitude normal inverse

The following formulas were independently checked algebraically. Their
scope is the class with incidence known to be zero; they do not themselves
exclude nonzero-incidence competitors.

For arbitrary Q at zero incidence, t(u) is odd and m(u) is odd, so

    O(u)=[X(u)-X(-u)]/2=d t(u).

For four positive increasing magnitudes u_i, put x_i=O(u_i)^2,
z_i=x_i/u_i^2 and Y=d^2. Snell's law gives exactly

    z_i=C(x_i+Y)-D sqrt(x_i+Y),
    C=A^2(n^2+1), D=2A^2 n sqrt(Y).

Writing r_i=sqrt(x_i+Y), the second divided difference is

    z[x_i,x_j,x_k]=D/[(r_i+r_j)(r_i+r_k)(r_j+r_k)].

The ratio of consecutive second divided differences is therefore

    Phi(Y)=(r_2+r_4)(r_3+r_4)/[(r_1+r_2)(r_1+r_3)],
    d log(Phi)/dY
       = (1/2)(1/r_2+1/r_3)(1/r_4-1/r_1)<0.

Hence it determines Y uniquely when its observed value is in
(1,Phi(0)). The inverse is globally unique in this declared normal
class. Subtraction in these divided differences can still expose the
physical cancellation proved in (2)-(5); their denominators need actual
deterministic enclosures before a noise claim is made.
