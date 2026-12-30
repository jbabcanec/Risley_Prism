# A spectral inequality for the whole scanner prior

On the original 200 distinct timestamps \(k/20\), a screen tracing the four cardinal points of radius 100 at five revolutions per second is impossible even with component error \(0.343003963220323\). Each of the four points individually has an exact flat-stack solution. The proof uses the signed frequency range \([-3.5,3.5]\) Hz and the coupled Snell equations. It allows every ordered wedge, index, launch and geometry in the original prior, with arbitrary harmonics in the actual screen signal. Search took 0.011 seconds and independent recomputation of the inequality took 0.006 seconds on the development machine. [Implementation](oscillation.py) · [Reproducible workpiece and controls](oscillation_checks.py)

## The screen displacement is a positive combination of three rotor contributions

At one time let \(q_0\) be the incoming transverse unit direction, and \(q_j\) the transverse air momentum after prism \(j\). The transverse glass momentum after its flat entry equals the preceding air momentum. The tilted exit has face slope \(u_j\), glass axial momentum \(H_j\), outgoing axial cosine \(Z_j\) and outgoing normal momentum \(R_j=Z_j-u_j\cdot q_j>0\). With \(D_j=1+|u_j|^2\), tangential conservation and the transmitted root give

\[
 q_j=q_{j-1}+c_j u_j,\qquad
 n_j^2-1=D_j c_j^2+2c_j R_j,\qquad 0<R_j\le\sqrt{D_j}.
\]

Consequently \((n_j-1)/\sqrt{D_j}\le c_j\le\sqrt{n_j^2-1}/\sqrt{D_j}\). Write \(u_j=|r_j|e_j\) using a rotating unit vector \(e_j(t)\), absorbing a negative wedge in its initial phase. When the wedge is zero its term vanishes. The instantaneous kick is \(k_j e_j\) with

\[
 M_j\sqrt{(n_j-1)/(n_j+1)}\ \le k_j\le M_j,\qquad
 M_j=\frac{|r_j|}{\sqrt{1+r_j^2}}\sqrt{n_j^2-1}<K=\frac{93}{200}.
\]

The bounds follow from the exact physical branch. In particular the direction of a kick cannot reverse independently of its rotor, even near critical refraction. [Snell kick identities](../global_2026_11_18/positive_radius.md)

Let \(L_s\) and \(m_s\) be physical segment length and material index for the seven segments. The displacement of each segment in the screen plane is its transverse momentum times \(L_s/m_s\). Put \(A=\sum_s L_s/m_s\) and let \(\alpha_j\) be the fraction of this sum downstream of the tilted exit of prism \(j\). On summing segments, the actual screen point \(F\) and source position \(b\) obey

\[
 \frac{F-b}{A}=q_0+\sum_{j=1}^3\alpha_j k_j e_j(t),
 \qquad 0\le\alpha_j\le1 .
\]

This identity uses the actual tilted-plane intersections. The weights can have an arbitrary time dependence within their proved bounds.

## Bounding the weights using the observed radius

The physical Snell ray globally minimizes the convex optical action \(\sum_s m_s L_s\) among polygonal paths constrained to the interface planes. Through the six axial vertices, one trial path gives action at most

\[
 \sqrt{36+|b|^2}+3(n_1+n_2+n_3)+2g+\sqrt{d^2+|F|^2}.
\]

Since \(m_s\ge1\), this bounds \(A\) from above. For a closed distance slab \(d\in[l,h]\) and any common upper bound \(R_*\) on the true radii of its selected spots, write \(U=111/2+\sqrt{h^2+R_*^2}\). The source lies in \([-5,5]^2\) and \(g\le15\), so \(A\le U\). Its lower bound \(B=\max\{(19+l)/(9/5),B_{\rm chord}\}\) uses the total axial length \(15+2g+d\), \(m_s\le9/5\), and \(A\ge |F-b|\) from the normalized displacement identity before summing kicks (all transverse air and glass momenta have norm at most one). A valid record-wide \(B_{\rm chord}\) is \(\min_i\max(|y_{ix}|,|y_{iy}|)-\epsilon-5\). [Convex action derivation](../global_2026_11_18/fermat.md)

The last segment's physical air length is \((d-u_3\cdot F)/R_3\) by the tilted-plane equation. Thus every \(\alpha_j\) exceeds or equals

\[
 f=\max\{0,(l-(13/40)R_*)/[(263/250)U]\},
\]

since \(\tan18^\circ<13/40\) and \(\sqrt{1+(13/40)^2}<263/250\). Two prefixes improve this. Before the first tilted exit, \(A\)'s accumulated weight is less than \(6/(4/5)+18/(83/100)<30\). Before the second tilted exit it is less than \(6/(4/5)+18/(1/5)+18/(83/100)<120\). Here \(Z_0>4/5\), \(H_j>83/100\), and \(Z_1>1/5\) everywhere in the prior. The first glass and first air segments have total axial length at most 18. The second glass length in axial units is at most 18 as its subsequent air flight is positive. Therefore lower bounds for \((\alpha_1,\alpha_2,\alpha_3)\) are \(a=(\max(f,1-30/B),\max(f,1-120/B),f)\). [Uniform axial bounds](../feasibility_2026_11_18/feasibility_theory.md) · [Last air segment identity](../global_2026_11_18/positive_radius.md)

## A reusable support inequality

Choose a finite sequence of screen test vectors \(w_i\) summing to zero. Suppose every selected row satisfies \(w_i\cdot y_i-(\epsilon+5)\|w_i\|_1\ge0\), where \(y_i\) is its reading. This keeps \(w_i\cdot(F_i-b)\) nonnegative across its entire measurement square and source prior. Let \(P\ge0\) bound \(\sum_i [w_i\cdot e(t_i)]_+\) uniformly for one unit rotor of any allowed speed and phase. Let \(D\ge0\) bound \(\sum_i w_i\cdot e(t_i)\). Since the signed sum is bounded above by its positive part, the smaller of \(D\) and \(P\) bounds the signed sum.

With \(n=n_j\), prism \(j\) contributes at most \(M_j[P-\sqrt{(n-1)/(n+1)}\,a_j(P-D)]\) to the normalized sum. Subtract the fixed lower gain from each time-dependent gain, use the signed bound for that fixed term and the positive-part bound for its remainder. The glass-dependent bound before multiplication by \(\sin|{\rm wedge}_j|\) is \(\sqrt{n^2-1}\,P-(n-1)a_j(P-D)\). It is increasing on the entire glass prior since \(n/\sqrt{n^2-1}>1\) and \(0\le a_j\le1\). At \(n=9/5\) the square-root ratio \(\sqrt{2/7}\) exceeds \(8/15\). Consequently every scanner in the distance slab must satisfy

\[
 \sum_i \big(w_i\cdot y_i-\epsilon\|w_i\|_1\big)
 \ \le\
 U K\left[3P-\tfrac{8}{15}(a_1+a_2+a_3)(P-D)\right].
\]

Indeed the zero mean of the probe cancels the common launch \(q_0\) in the normalized sum. The sum of the unnormalized source terms cancels as well after applying the common upper \(U\) to the nonnegative terms. The code covers \(50\le d\le200\) with 15 closed intervals. A strict violation on every interval gives a global NO. This inequality takes any valid uniform Fourier bounds \(P,D\) and any balanced probe. The helper **full_prior_projection_upper** returns its maximum screen-space right side across all intervals.

## Explicit quarter-turn frequency test

On any uniformly spaced run with step \(0<h\le1/20\) and length \(m\) divisible by four, let unit vectors \(w_i\) rotate by a quarter turn each sample. The signed rotor step angle has magnitude at most \(7\pi/20\). The relative angular increment \(\delta\) between the probe and a real rotor therefore lies within \(7\pi/20\) of a positive or negative quarter turn. The geometric series bound gives

\[
 \left|\sum_{k=0}^{m-1} e^{ik\delta}\right|\le 9/2,\qquad
 \left|\sum_{k=0}^{m-1} e^{2ik\delta}\right|\le 9/4 .
\]

For the first inequality, \(\cos\delta\le\sin(7\pi/20)<73/81\), giving \(2/|1-e^{i\delta}|\le9/2\). For the second, \(|\sin\delta|\ge\cos(7\pi/20)>4/9\). Taylor bounds at \(11/10>7\pi/20\) verify those rational constants. With arbitrary relative phase, write \(x_k=w_k\cdot e(t_k)=\cos(\phi+k\delta)\). The signed sum satisfies \(D=9/2\). Its positive part has

\[
 \sum [x_k]_+
 =\tfrac12\left(\sum x_k+\sum |x_k|\right)
 \le\tfrac12\left(9/2+\sqrt{m(m+9/4)/2}\right)=P ,
\]

by Cauchy–Schwarz and the second-harmonic bound on \(\sum x_k^2\). These bounds use the scanner's speed range and remain valid for all launch angles, directions and prism orderings. Measured screen harmonics can lie beyond 3.5 Hz. They enter the inequality only through measured, certified projections. The search tries signed rotations and several initial directions on contiguous uniform subruns. The verifier accepts any rational initial unit vector and recomputes the evidence from the selected input times.

## Boundary checks and remaining gap

~~~powershell
python -S -B research/full18/practical_2026_11_18/oscillation_checks.py
python -S -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/practical_2026_11_18/oscillation_workpiece.json --verify research/full18/practical_2026_11_18/oscillation_decision.json
~~~

The [200-row input](oscillation_workpiece.json) and [decision receipt](oscillation_decision.json) replay through the standard solver.

The radius-100 control selects all 200 timestamps. At \(\epsilon=0.343003963220323\), the weakest distance interval is \([190,200]\); its normalized certified excess is approximately \(9.69\times10^{-16}\). At \(0.343003963220325\) the same spectral search is inconclusive. All four individual spots have exact flat-stack settings. The flat scanner centered at the origin fits the full record at \(\epsilon=100\), so the actual optimal tolerance of this control lies between the proved NO and 100. The narrow interval above locates this certificate's switch. It gives no two-sided localization of the true optimum. An independently generated nonconstant scan, produced by three co-rotating nonzero wedges at an admitted rational rotor step, passed the negative controls at zero tolerance. Corrupting a timestamp or a proof direction invalidated replay.
