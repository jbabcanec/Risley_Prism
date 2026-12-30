> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md)

# A stronger second-exit inequality, with the earlier bounded-scan result retained

September 27, 2026. Exact algebra and symbolic graph construction only.
All eighteen native physical coordinates remain unknown. No optical record,
physical state, forward call or optical contractor is evaluated here.

## What is new relative to September 17

[ATTACK_OPTICAL_SEPARATORS_2026_09_17.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_OPTICAL_SEPARATORS_2026_09_17.md)
already proves that absolute screen coordinates at most 50 force both later
normalized exit roots positive: chi2>3/3250 and chi3>1/25. Its terminal
amplitude-dependent bound also already has threshold 150. The associated
observation-contraction and global-exclusion notes already retain a full
four-variable affine fiber, a fourteen-dimensional search and linear
regularity on bounded-scan classes. Those qualitative results are not new.

The initial September 27 inequality with second-exit threshold 45 is a valid
weaker graph-ready cut, but does not extend the earlier moderate-output
class. The refinement here retains an additional positive propagation term
and gives, globally on the same rational angular outer prior,

    |Y| + C E2 >= A,
    A = 165063/3125 = 52.82016,
    C = 1024942546639/995400000.                           (1)

E2 is the scaled nonnegative second exit root. Consequently |Y|<=R implies

    E2 >= max(0,(A-R)/C),
    chi2 >= (200/211)*max(0,(A-R)/C).                     (2)

At R=50 this normalized lower bound is
561437452800/216262877340829, approximately .002596, strictly larger than
3/3250. The unchanged September 27 terminal cut gives chi3 at least
(200/211)*100/(300+4*192535/512), strictly larger than 1/25 and also larger
than the earlier explicit 6144000/144367141. Both later roots are now
bounded away from zero for R<A. A and R are **position units, not degrees**.
This does not extend the inverse solver's proved wedge-angle range.

## Proof of the refined inequality

Use the source equations, prior caps and all-prism gain bound of
[OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md).
Write c=237/250, g=11/8, e=E2, U=|u2| and sigma=sign(u2).
First assume 0<=e<=1/19. The root relation and unit direction give

    U>=c(1-e)>=Umin=2133/2375>1/2.

The exact square comparison

    (25/16)^2 - [(1801/1000)^2-Umin^2]
       =1270233/288800000>0

gives B3<25/16. The bound |u3-u2|<1/2 gives the same nonzero sign sigma
for u3. The earlier monotone f(T) proof therefore applies unchanged and
gives, for the signed slopes T2s=sigma*T2 and T3s=sigma*T3,

    T3s>=9/10-(5c/2)e>0.

From t2<=U/3+e and 1/(1+x)>=1-x for x>=0,

    T2s>=1/(1/3+e/U)>=3-9e/Umin,
    g3s=U/B3>=(16c/25)(1-e).                             (3)

After lateral sign reflection write m=sigma*m3. This is an algebraic
symmetry of the single-axis inequalities; no rotor branch is removed.
There are two cases.

If m<0, the exact identity

    T3s-g3s=C3*(U+m*B3)/(B3*t3)>0

follows because Umin>25/48>=B3/3. Therefore
A3=(1-m*T3s)/(1-m*g3s)>=1. The middle propagation term is positive,
and (3), gap>=2 give

    A3*(gap*T2s+3*g3s)
       >=6+48c/25-(18/Umin+48c/25)e.                    (4)

The exact source grouping is

    Y=A3*A2*L+A3*(gap*T2+3*u2/B3)+d*T3,
    |L|<=13039/320,
    A2<=(1000/63)e,  A3<=g.

Thus its adverse first term is at least -Csource*e, with
Csource=3585725/4032. Since d>=50 and T3s remains positive, the last
term is at least 45-125c*e. Combining these with (4) gives (1), since

    A=51+48c/25,
    C=Csource+125c+18/Umin+48c/25.

If m>=0, sigma*u3>=U, hence T3s>=T2s because u/sqrt(1-u^2) is increasing on
(0,1). The middle term is still nonnegative, so

    sigma*Y>=150-(450/Umin+Csource)e.

This lower affine function exceeds A-Ce on the entire interval [0,1/19].
The endpoint differences are exactly 303687/3125 and
38609287/493750, both positive. This covers m=0 as well.

Finally for e>=1/19, C/19-A=25975988623/18912600000>0, so (1) follows
from |Y|>=0. The two cases therefore cover every transmitted point,
including critical closure, without assuming the sign of an observation.

## Source-bound implementation and limits

`output_transmission_refinement_2026_09_27.py` uses the earlier complete
source checker and absolute-value graph lift, preserves both earlier cuts,
then adds (1) at each selected actual output port. All original equations,
guards, physical coordinates and native bounds remain. Reconstruction
checks the actual source, output selection, complete source cell, extension
polynomials and certificate metadata. Cell inheritance cannot broaden the
source rectangle. Resource limits preserve an unresolved result.

The scalar margin function implements (2) and the previous terminal bound.
The exact implication is C*E2+R-A=[C*E2+W-A]+(R-W), with W=|Y|<=R.
The threshold R must bound compatible **model** coordinates in the original
physical frame. Deterministic observation error must be added; an RMS
contract must first be converted to pointwise allowances. Arbitrary
recentering is not allowed. No such record premise is evaluated here.

The logical absolute-value graph includes W=0; the inherited floating
diagnostic evaluator is still not claimed for this extension. An inequality
or affine fit does not prove physical existence, full18 reconstruction,
global uniqueness, inverse accuracy or useful computation time. Larger-output
branches survive even where this bound is noninformative.
