> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md)

# Stronger prior-wide forward margins for the full three-prism relation

September 17, 2026 UTC. Mathematical derivation and exact scalar controls only.
No optical trace, recovery experiment, or archived observation was evaluated.
This note sharpens [GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md)
on its same reduced per-axis model and original full18 prior. It does not add
a calibration or assume a positive margin from critical transmission at the
second or third tilted exit.

## Result

At any time for which the three-prism closed transmitted branch is admissible,
the outgoing vertical air components satisfy

    Z1 > 1/2,       Z2 > 1/12,       Z3 > 1/440.

At the first tilted exit its transmitted root also satisfies

    chi1 > 1/5.

Thus the first tilted exit is uniformly regular. Only the last two exit roots
can approach zero. First-exit regularity was already proved with a weaker
constant in EXACT_SIMPLIFICATION_LEMMAS.md; it is not a new identifiability
claim. The sharper constants here improve value/position enclosures and can
be used in a two-critical-root continuity argument. They do not prove
parameter recovery or make inverse conditioning uniform.

## 1. The first exit

Use the exact conservative prior consequences

    |tan(beam angle)| <= 1/2,  |tan(wedge angle)| <= 1/3,
    13/10 <= n <= nu = 181/100.

For either axis, x is incoming horizontal unit momentum, (s,c) the unit exit
normal with c positive, and B=sqrt(n^2-x^2). They obey

    |x| <= X = 1/sqrt(5),
    |s| <= S = 1/sqrt(10),   c >= C = 3/sqrt(10).

The bound on s uses its actual normalization:
|s| <= |a|/sqrt(1+a^2), where a is the wedge tangent. It is stronger than simply
using |s| <= 1/3. The effective normal angle is phi=asin(s).

Write h=c*x+s*B and chi=sqrt(1-h^2). The derivatives of h in x and phi are

    h_x = c-s*x/B > 0,       h_phi = c*B-s*x > 0.

For example, c>9/10, B>6/5, and |s*x|<1/6 prove both signs on this full
first-stage rectangle. Maximize x and phi first; at their positive corners,
h is increasing in n. Simultaneous sign reversal of x,s changes h to -h.
Therefore |h| <= H, where

    H = (3/sqrt(5)+sqrt(nu^2-1/5))/sqrt(10),
    H^2 = 48761/100000 + 3*sqrt(153805)/2500.

Since sqrt(153805) < 1961/5,

    H^2 < 3833/4000 < (979/1000)^2 < 1,
    chi^2 > 167/4000 > 1/25.

This proves chi1>1/5 for every first-stage parameter combination, not merely
for a previously selected transmitted subset.

It remains to sharpen the vertical direction bound. Let outgoing horizontal
momentum be u. The first-stage angular map is strictly increasing in incoming
x and in phi on the transmitted rectangle. This follows by differentiating
the reverse relation: x_psi=B*chi/d>0 and x_phi=B*(chi/d-1)<0,
with d^2=chi^2+n^2-1. Its n derivative at positive phi has the sign making u
increase with n. Hence the greatest u occurs at x=X, s=S, n=nu. Symmetry gives
the same upper bound for |u| at the opposite corner. The rectangle is wholly
transmitted by the bound on H; the forward branch stays positive by the
forward-margin proposition, so no disconnected angular branch is used.

The corner's vertical component is

    T(H) = (H+3*sqrt(1-H^2))/sqrt(10).

Here H>1/sqrt(10), and T decreases on that interval. Consequently

    T(H) > (979+3*sqrt(41559))/(1000*sqrt(10))
         > (979+3*203)*6/19000
         = 1191/2375 > 1/2.

Every first-stage vertical component is at least this corner value.

## 2. A threshold lemma for later exits

Suppose an incoming unit ray has |x|<=X<=1. For a later admissible closed
exit, write outgoing ray (u,t), n<=nu, and B=sqrt(n^2-x^2). For any threshold
0<r<=1/2, a hypothetical t<=r has t<B because B>4/5. The Snell identity from
GLOBAL_OPTICAL_MARGINS gives

    1 <= B*t+x*u
      <= sqrt(nu^2-x^2)*t+|x|*sqrt(1-t^2).

On 0<=|x|<=X<=1, 0<=t<=r<=1/2, the expression on the last line is increasing
in |x| and t. Indeed nu^2*(1-t^2)>x^2 proves the first derivative positive;
nu^2-x^2>1 and t/sqrt(1-t^2)<1 prove the second positive.

It follows that the entirely scalar test

    r*sqrt(nu^2-X^2)+X*sqrt(1-r^2) < 1

proves t>r. It makes no sign assumption on the incoming or outgoing lateral
direction, and permits chi=0 at this exit.

## 3. Second and third exits

After exit one, X<=sqrt(3)/2. At r=1/12, the threshold expression is

    sqrt(25261)/1200 + sqrt(429)/24
      < 159/1200 + 83/96 = 2393/2400 < 1.

Therefore Z2>1/12. After exit two, X<=sqrt(143)/12. At r=1/440, use

    sqrt(nu^2-143/144) < 1511/1000,
    sqrt(143)/12 < 287/288,

to bound the threshold expression by

    1511/440000 + 287/288 < 1.

Thus Z3>1/440. No lower bound on chi2 or chi3 was introduced.

## 4. Consequences and executable checks

The Cartesian and affine-coefficient recurrences in GLOBAL_OPTICAL_MARGINS
may use (delta1,delta2,delta3)=(1/2,1/12,1/440). In particular, a final
air-slope denominator can use 1/440 instead of the earlier 1/23168. This is
an improvement in a proved lower bound, not measured solver acceleration.

The existing uniform intersection margin 1-m*t_glass>=7/12 is unchanged.
These constants apply only where all preceding closed transmitted ray
equations hold. They do not declare physically invalid traces valid.

[attack_prior_margins_control.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/attack_prior_margins_control.py)
checks the rational square comparisons, derivative-sign sufficient bounds,
and threshold certificates. It also computes the resulting *prior-only*
position bounds. These are scalar proof controls, not numerical optical
evaluations and not a machine-checked proof of the full derivation.
