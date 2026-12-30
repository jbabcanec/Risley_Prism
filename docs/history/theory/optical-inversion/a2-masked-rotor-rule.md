> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/A2_masked_rotor_rule.md)

# A2. An alternative masked rotor theorem

2026-09-29. Uses Lemmas 1--6, the coefficient and window notation, and
hypotheses C1--C5 of A_rotor_explicit.md. This separate derivation is an
alternative to that note's completed sections 5--11; it does not replace
them. The class restrictions and leakage limitations remain substantive.
No claim is made that these sufficient inequalities hold at K=200.

## 1. A masked finite-window rotor rule

All constants below are uniform bounds for the declared class, not
unavailable quantities of an unknown truth. Use lower bounds a_min,mu_min
and an upper bound S_A from A_rotor_explicit.md sections 1--2. Put

    h_max=max_{w_k>0}|t_k-t_c|, H=delta_A/4,
    0<rho<=min(1, delta_A/[8(K_A+1)], delta_g/2, 1/[6h_max]),
    W_lo=1-2 pi^2 mu_2 rho^2>0,
    ell=l_A(H), l=l_i(rho), lprime=l'_i(rho),
    kappa=2 pi^2 mu_2>0.

The window has M>=2 so mu_2>0. Require the following explicit inequalities,
where chi>=0 is an amplitude-maximization tolerance:

    2 ell+chi < mu_min,                                  (A1)
    2 ell+chi < a_min[1-Omega_bar(rho)],                   (A2)
    2 ell+chi+S_A Omega_bar(H-K_A rho) < a_min,            (A3)
    l < a_min W_lo.                                      (A4)

They are conditions to check, not claims that any supplied K satisfies
them. In particular taking a cutoff too small can make them fail even
when eta=0. All frequencies below are measured on the circle modulo f_s.

Algorithm. Initially no generators are selected. At each of P stages,
form centers sum_j m_j Nhat_j for the already selected generators, with
integer coefficients sum|m_j|<=K_A, including the zero center. Remove
the open H-neighborhood of every center. On the remaining compact set
select a maximizer of |Y~(f)|. A chi-approximate maximizer can be used
instead. For its frequency also require

    |Re(Y~'(f) conjugate(Y~(f)))| <= nu,                  (A5)

with nu>=0 a prescribed stationarity tolerance. Exact maximizers have
chi=nu=0. Representatives close to the native speed interval are taken
in (-f_s/2,f_s/2); rho<=1 and |N|<=3.5 avoid a wrap at f_s=20.

### Theorem A2-mask

Under (C1)--(C5) and (A1)--(A4), each selected frequency lies within rho
of a different signed generator. In particular the procedure selects
all P generators, up to the labeling by selection order. If (A5) also
holds, the radius improves to

    r_N=min(rho, (1/kappa){
       [(a_min W_lo+l)/(a_min W_lo-l)] lprime/a_min
          + nu/[a_min(a_min W_lo-l)] }).                 (A6)

The computed complex number

    c_hat_i=Y~(Nhat_i) exp(-2 pi i Nhat_i t_c)

has phase within

    r_phi=arcsin(l/(a_min W_lo))+2 pi |t_c| r_N           (A7)

of ay_i if A_i>0, and of ay_i+pi if A_i<0, on the circle.
If r_phi<pi/2-phi_max, phi_max=pi/10 for the native 18-degree phase
prior, sign(Re c_hat_i) determines sign(A_i), and the corresponding
phase arc intersects the native phase interval to give its enclosure.
An amplitude enclosure is

    ||Y~(Nhat_i)|-a_i| <= l+2 pi^2 mu_2 a_max r_N^2.

Proof of selection. Suppose j generators have already been selected,
each with error at most rho. Every truncated line supported on those
generators is within K_A rho of its removed center. Every remaining
true generator and its rho-neighborhood remain in the interior of the
search set: their distance from a center is at least
delta_A-K_A rho>H+rho.

Let a_rem be the largest amplitude among remaining generators. At its
true frequency Lemma 5 gives |Y~|>=a_rem-ell. For any search point take
the nearest nonzero line of Lambda_A, as in that lemma.

If it uses only already selected generators, its distance from the
search point is at least H-K_A rho, giving the upper bound
S_A Omega_bar(H-K_A rho)+ell. This is below a_rem-ell-chi by (A3).
If it involves an unselected rotor but is not its positive generator,
Lemma 1 bounds its amplitude by a_rem-mu_min. Its spectral value is
at most a_rem-mu_min+ell, excluded by (A1).
In the remaining case it is an unselected generator. At distance at
least rho the upper bound is a_rem Omega_bar(rho)+ell, excluded by (A2).
Thus a chi-approximate maximum lies strictly within rho of a remaining
generator. Separation makes that generator unique. Induction proves
the selection statement without assuming that the largest P lines
are themselves all generators.

Proof of refinement. In that neighborhood write Y~=c W+R with |c|=a,
|R|<=l and |R'|<=lprime, as in Lemma 6. The local window is positive
and at least W_lo. Since 2 pi rho h_max<=pi/3,

    W''(x)=-4 pi^2 sum w_k(t_k-t_c)^2 cos(2 pi x(t_k-t_c))
             <=-2 pi^2 mu_2=-kappa   for |x|<=rho.

Hence |W'(x)|>=kappa |x|. Expanding (A5) and isolating its leading term
gives

    a(aW-l)|W'| <= (aW+l)lprime+nu.

Use a>=a_min, W>=W_lo to obtain (A6). A disk of radius l around the
nonzero complex number cW changes its argument by at most
arcsin(l/(a_min W_lo)). The time-origin correction contributes the
second term of (A7). Its distance from the two half-plane boundaries
proves the wedge-sign claim. Lemma 2(c) proves the amplitude bound. QED.

### Corollary A2-mask (all competitors within the declared class)

Run the same data-defined algorithm with common class constants. For
every compatible member the theorem assigns one physical rotor to
each selected frequency and gives (A6),(A7). Thus two compatible members
have matched frequency distance at most 2r_N and matched phase distance
at most 2r_phi. Selection labels are not physical-chain labels; G or a
joint inversion must still establish the chain positions.

### Proposition A2-compute (finite computation)

The exact-maximizer statement has a finite-precision counterpart whenever
the strict inequalities admit chi>0, nu>0. The search set is a finite
union of closed arcs. The finite trigonometric sum Y~ and its derivatives
have explicit bounds from the supplied samples, window moments and
triangle inequalities. Subdivide the arcs and enclose the function and
derivative until a point meets the chi and nu tolerances. This terminates:
an exact maximum exists, lies in the interior by the strict selection
gaps, and has zero derivative of |Y~|^2. Continuity and computable
derivative bounds give neighborhoods meeting the positive tolerances.
Finite interval bounds certify global chi-optimality. Endpoints or
additional local maxima cause no difficulty because the value bound
is global. Feed those actual tolerances into (A1)--(A6).

This proves computability to declared positive tolerances, not a cost
bound, and does not claim an exact real frequency is produced in
finitely many arithmetic operations.
