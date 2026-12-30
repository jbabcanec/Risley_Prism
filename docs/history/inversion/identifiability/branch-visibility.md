> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_BRANCH_VISIBILITY_2026_09_17.md)

# The final exit's quadratic branch survives the position observation

September 17, 2026. An exact function-field lemma, with free-polynomial and
rational scalar controls only. No optical evaluation, inverse decision or
archive audit was executed. This is a structural result for a complexified
independent final rotor coordinate. It is **not** a recovery theorem from a
finite sampled scan, and it does not identify the upstream field from data.

## 1. What can be proved

Fix one axis's physically admissible state immediately before the last prism:
incoming horizontal unit direction \(x\in(-1,1)\) and position \(p\). Fix its
index \(n\) in the original range and its detector distance \(d=d_W>0\).
Let the last wedge have a nonzero amplitude \(a=|\sin a_{x,3}|\le1/3\).
Vary its rotor phase independently, while the preceding state remains fixed.

**Position-field proposition.** Over the field containing the upstream state,
material, geometry and last-prism normals, the final position coordinate
generates exactly the same function-field extension as the last transmitted
root \(\chi\). A positive detector distance prevents its coefficient from
vanishing identically as a function of the independent final phase.

**Nonsquareness proposition.** For the stated original index and wedge bounds,
the last transmitted radicand has a simple complex zero that remains simple
after adjoining both last-prism projected normal cosines and both quadrature
normal components. It is therefore not a square in that normal-coordinate
field. The extension in the first proposition has degree exactly two.

The result supplies one noncancellation fact that a future branch-locus/order
argument can use. It does not show that the complex branch locus determines
the physical parameters, distinguish all physical orders, or transfer an
all-time function-field statement to 200 sampled positions.

## 2. Exact field recovery without squaring away the branch

Use the established last-prism identities

\[
 c^2+s^2=1,\qquad B=\sqrt{n^2-x^2}>0,\qquad g=x/B,\qquad m=s/c,
\]

\[
 h=cx+sB,\qquad \chi^2=1-h^2,\qquad
 u=ch-s\chi,\quad t=sh+c\chi,\quad q=u/t,
\]

\[
 e=\frac{p+3g}{1-mg},\quad A=d-me,\quad Y=e+Aq.
 \tag{1}
\]

All quantities except \(\chi,u,t,q,Y\) belong to the base field \(K\), which
contains the upstream coordinates and last-prism normal coordinates. Assume
temporarily that \(A\) and \(h\) are nonzero field elements. Then

\[
 q=\frac{Y-e}{A},\qquad
 \boxed{\chi=\frac{h(c-qs)}{qc+s}}.
 \tag{2}
\]

Indeed \(qc+s=h/t\), and direct rearrangement of the Snell fractions gives
\(\chi(qc+s)=h(c-qs)\). Thus

\[
                            K(Y)=K(\chi).
 \tag{3}
\]

This avoids division by \(h^2-c^2\), which an unnecessary conjugate
rationalization would introduce. The linear-fractional map from \(\chi\)
to \(q\) has determinant \(-h\); the map from \(\chi\) to \(Y\) has
determinant \(-Ah\). These are exact identities, not asymptotic approximations.

For an independent nonzero final rotor, \(s\) is a nonconstant coordinate and
the circle contains \(s=0,c=1\). At that point \(m=0\) and \(A=d>0\).
Equivalently,

\[
 A=\frac{d-m[p+(3+d)g]}{1-mg}
   =\frac{dc-s[p+(3+d)g]}{c-sg}.
 \tag{4}
\]

Hence \(A\) is not identically zero. Also \(h=cx+sB\) is not identically
zero: if it were, squaring would force \(x^2=n^2s^2\) identically for a
nonconstant \(s\), impossible since \(n>1\).

These are field statements. At individual phases, \(A\), \(h\), \(t\),
\(c\) or a displayed chart denominator may vanish, so (2) must not be applied
pointwise without its denominator checks. If \(h=0\) on the physical branch,
\(\chi=1\) is already known. If \(A=0\) at a phase, that phase's position
does not distinguish the outgoing slopes. Neither isolated exception implies
that the entire phase-dependent function loses its quadratic extension.
At \(d=0\) with \(p+3g=0\), \(A\) vanishes identically; that example is
outside the original \(d_W\ge50\) prior and shows why the condition matters.

## 3. A simple critical zero on the normal circle

Now fix the upstream state and physical constants as real values, and work
over the complex numbers in the independent last-phase function field. First
consider the normal circle

\[
                              c^2+s^2=1.
\]

Write \(r=\sqrt{n^2-1}>0\). Its two real points at which \(h=1\) have

\[
 c_\pm=\frac{x\mp Br}{n^2},\qquad
 s_\pm=\frac{B\pm xr}{n^2}.
 \tag{5}
\]

The identities \(x^2+B^2=n^2\), \(1+r^2=n^2\) verify that these points
lie on the unit circle and obey \(c_\pm x+s_\pm B=1\). In a local circle
angle coordinate, the derivative of \(h\) is

\[
 \frac{dh}{d\phi}=cB-sx=\mp r\ne0.
\]

Therefore \(1-h^2\) has a simple zero at either point. The claim is local on
the circle, so it also covers a point with \(c=0\), where \(s\) alone would
be an unsuitable local coordinate.

At least one of the points in (5) satisfies

\[
 |s_\pm|\ge\frac{B}{n^2}
 >\frac{\sqrt{n^2-1}}{n^2}>\frac13.
 \tag{6}
\]

The first inequality follows because the average of \(s_+,s_-\) is
\(B/n^2>0\); the second uses \(|x|<1\). For the last, put \(v=n^2\).
The original rational index bounds give \(169/100\le v<10/3\), so

\[
 v-1-\frac{v^2}{9}
 >\frac{17}{27}v-1
 \ge\frac{173}{2700}>0.
\]

Thus the selected simple zero lies outside the real rotor amplitude interval
\([-a,a]\), but it exists on the complexified phase curve. The result is
not asserting that a physically observed trajectory reaches TIR there.

## 4. The zero survives the actual shared x/y rotor coordinates

For the last prism, the two horizontal normal components obey

\[
 s^2+w^2=a^2,
\]

and the other axis's projected normal cosine satisfies

\[
                              c_y^2=1-w^2=1-a^2+s^2.
\]

Thus the full last-normal field can be taken as

\[
 K=\mathbb C(s,c,w,c_y),\qquad
 c^2=1-s^2,\quad w^2=a^2-s^2,\quad c_y^2=1-a^2+s^2.
 \tag{7}
\]

Because \(a\ne0\), adjoining \(w\) supplies the rotor quadrature coordinate:
\((s+iw)/a\) is the complex rotor variable, with reciprocal \((s-iw)/a\).
This is the actual shared rotor relation; neither axis is being assigned an
independent physical phase.

At the simple zero selected in (6), \(|s|>1/3\ge a\). Consequently
\(a^2-s^2\ne0\), while \(1-a^2+s^2>0\). Each of the two square-root
adjunctions in (7) is locally unramified there: a nonzero analytic radicand
has a local analytic square root. Therefore the simple zero of \(1-h^2\)
remains of odd order after both adjunctions. A square of a meromorphic
function has even zero/pole order, so

\[
                     1-h^2\text{ is not a square in }K.
 \tag{8}
\]

Together with (3), this proves \([K(Y):K]=2\). The final position genuinely
retains the last exit's quadratic branch when the upstream state is fixed.

The wedge/index restrictions are material. Outside this prior, take \(x=0\)
and \(a=1/n\). Then \(h=ns\) and
\(1-h^2=n^2(a^2-s^2)=n^2w^2\), a square after adjoining the rotor quadrature.
For example \(n=3/2,a=2/3\) gives this counterexample, but its wedge amplitude
is outside the original \(a\le1/3\) outer bound. Nonzero wedge by itself
would not justify the general nonsquareness claim.

## 5. Precise scope for a global-identifiability program

The base field in (7) fixes material, source/upstream state and geometry as
coefficients for this lemma. In the full inverse these coefficients remain
unknown. Proving that \(Y\) retains \(\chi\) **over this field** is not the
same as reconstructing that field, its physical labels or \(n,a\) from \(Y\).
The two axes may expose further shared structure, but that has not been
established here.

Treating the last phase as independent is legitimate for the torus-level
algebraic model. A physical trace with colliding or rationally related speeds
may explore only a lower-dimensional phase set. Even rational independence
requires the relevant all-time regularity and a known relation between the
time trace and torus coordinates before a density argument is usable.
Unknown frequency bases and finite sampled data add further obligations.
No claim about 200-sample global uniqueness or archived-case confinement
follows from this lemma alone.

The immediate mathematical use is narrower: the observed-position operation
does not automatically erase the final optical discriminant. A proposed
global factorization or branch-divisor argument may retain that discriminant
rather than assuming its cancellation. Identifying the preceding cascade
and establishing a finite-observation separation theorem remain open.

Free-polynomial identities and rational prior inequalities are checked in
[attack_branch_visibility_controls.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/attack_branch_visibility_controls.py).
The controls do not compute a scan, an optical inverse, a discriminant atlas
or a finite-data identifiability decision.
