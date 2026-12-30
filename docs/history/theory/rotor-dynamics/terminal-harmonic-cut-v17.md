> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_HARMONIC_CUT_V17_2026_09_27.md)

# Automatic flat references and a finite terminal harmonic constraint

September 27, 2026. This result removes a reference-band premise on selected
small-output fifteen-degree rows. It then gives a two-sided finite harmonic
constraint retaining all unknown hardware, both closed signs of the terminal
wedge, zero wedges and arbitrary rotor frequencies. It is a necessary
constraint, not a reconstruction or a complete global inverse.

No optical state, observation, rotor, expression, derivative or contractor is
numerically evaluated. The controls use free identities, scalar envelopes and
unrelated generic expressions. Frozen v1-v16 files are unchanged.

## 1. A flat terminal reference is automatically in the larger band

Consider a strictly transmitted physical candidate with all three wedges
within±15degrees. Suppose one original output coordinate obeys the v16 gate

    |F| <= d/14 - 17501/25984.

OUTPUT_FORCED_FIFTEEN_MARGIN_V16 proves all three normalized exit-root
squares at that row are at least1/2. In particular the last prism's incoming
air sine a satisfies |a|<1/sqrt(2). Use the original last-prism notation

    c=sqrt(1-s²), B=sqrt(n²-a²), q=a*c+B*s,
    T=B*c-a*s, R=sqrt(1-q²), b=q*c-R*s, v=q*s+R*c,
    Delta=T-R, M=B*R/(v*T), Q=P+3*a/B,
    F=M*Q+d*t_out, t_out=b/v, t_in=a/sqrt(1-a²).

Flatten only the terminal face, keeping its glass and all upstream/source/
geometry parameters unchanged. Its output is

    F0=Q+d*t_in=F/M+d*(t_in-t_out/M).                    (1)

This is a symbolic reference function; it is not a numerical optical query.
It is independent of all three terminal rotation/amplitude coordinates.

The scalar interval from the actual s to zero stays on the half-margin
branch. Indeed q_s=T/c>0 on the full pretransmission rectangle, and the two
endpoint q values are the original q and a. Both lie within the required
closed interval. The existing half-margin propagation gives v²>1/2
throughout. This proves admissibility before integrating derivatives; no
convexity of the full multirow physical domain is assumed.

On this interval, the exact identities and native bounds give

    1/M-1=q*s*Delta/(B*R),
    |q|/R<=1, B>109/100, |s|<13/50, Delta<3/2,
    |1/M-1|<39/109,  1/M<148/109.                       (2)

The tangent derivative is

    partial_s t_out=Delta/(c*R*v²).

Since c>24/25, R>7/10 and v²>1/2, integrating over |s|<13/50 gives

    |t_out-t_in|<65/56.                                 (3)

Using |t_out|<1, the v16 gate's consequence |F|/d<1/14, and (1)-(3),

    |F0|/d < 148/(14*109)+65/56+39/109
            =9861/6104 <13/8 <1019/597.                  (4)

Thus the flat reference automatically lies strictly inside the new v16
terminal15-degree band. This implication retains all native glass, source,
beam, gap and distance ranges; it does not fix any of them. It removes a
separate reference-output condition on precisely these qualifying rows.

## 2. Uniform gain along the complete flat-reference interval

The v15 half-margin response theorem makes F_s positive along that scalar
interval. Its outputs therefore stay between F and F0 and inside
[-13d/8,13d/8]. The sharper v16 terminal theorem yields

    F_s >= kappa*d,     kappa=1173/88000.                (5)

For an upper bound reuse the exact output elimination

    F_s=Delta*(d*J-F*K)/(c*R²*v),
    J=c*(1+q²R/T)-s*qR²/T,
    K=s*(1+q²R/T)+c*qR²/T.

The previously proved free caps q²R/T<2/5 and |q|R²/T<11/32 give

    J<2383/1600, |K|<2831/4000,
    Delta/(c*R²*v)<125/28.

Together with the path output bound,

    F_s/d < (125/28)*(2383/1600+(13/8)*(2831/4000))
            =84463/7168 <12.                            (6)

Consequently there is a row-dependent scalar g in[kappa*d,12d] such that

    F-F0=g*s.                                          (7)

At s=0 this identity is valid without dividing by s. No lower bound on wedge
amplitude or rotor factor is needed. The gain need not be the same in
different rows or axes.

## 3. Two closed amplitude sectors replace per-row sign branches

Let S be m distinct original sample indices where BOTH axes satisfy the
error-adjusted output gate. Retain either closed amplitude-sign sector
A3=epsilon*a, epsilon in{-1,1}, a>=0. At each selected sample let

    u_k=(cos(phi+k*omega), sin(phi+k*omega)), |u_k|²=1.

For example, a sufficient whole-cell anchor test is
|y_ka|+sqrt(N)*eta_a<=B(d_min) on both axes, with B the v16 threshold and
d_min a justified distance lower bound. An independently certified tighter
coordinate allowance may replace sqrt(N)*eta_a. The actual error contract,
original coordinates and original N must be the same throughout.

The two effective face sines are epsilon*a*u_ka. Multiply (7) by
epsilon*u_ka and sum both axes and all selected samples. Even at a=0,

    kappa*d*a*m <= epsilon*sum_(k,a) u_ka*(F_ka-F0_ka)
                  <=12*d*a*m.                           (8)

All per-row signs are handled by u_ka². Both closed sectors retain the zero
wedge. There is no speed separation, nonzero amplitude division, assumption
that selected phases are well spread, Fourier truncation or omitted tail.

Let the original record have N samples and deterministic per-axis RMS
allowances eta_x,eta_y, including the model/arithmetic discrepancy charged
by the compatibility contract. Define the exact finite correlation

    P=epsilon*sum_(k,a) u_ka*(y_ka-F0_ka).

Cauchy-Schwarz, first by axis and then over the two axis norms, gives

    |P-epsilon*sum u_ka*(F_ka-F0_ka)| <= b,
    b²=N*m*(eta_x²+eta_y²).                              (9)

The original N is retained for a selected subset. The sharper support is
sqrt(N)*(eta_x*||u_x||+eta_y*||u_y||); (9) is a conservative uniform
bound that uses only ||u_x||²+||u_y||²=m. Thus every compatible candidate
satisfies

    kappa*d*a*m-b <= P <=12*d*a*m+b.                     (10)

P is a single finite Fourier functional of the flat-reference residual,
not a claim that the original scan has a finite Fourier expansion. The
reference depends on the shared unknown upstream physics and terminal
glass. Its optical part has eleven nonlinear coordinates; terminal speed
and phase enter through the exact weights, with amplitude handled in (10).

## 4. Exact amplitude and affine elimination in this relaxation

For fixed remaining coordinates and a in[a_-,a_+], the union of the closed
intervals in (10) is exactly

    [kappa*d*a_-*m-b, 12*d*a_+*m+b].                     (11)

One direct proof solves the admissible amplitude interval:

    max(a_-,0,(P-b)/(12*d*m))
      <= a <= min(a_+,(P+b)/(kappa*d*m)).

For d>0, m>0, b>=0 and 0<kappa<=12, it is nonempty exactly when (11)
holds. This is exact elimination for the single harmonic relaxation only;
it does not assert an amplitude satisfying the original scan equations.

At fixed nonlinear coordinates, F0 is affine in the same four unknowns
Z=(d,g,p_x,p_y). Its finite weighted sum P is therefore affine in Z. The
two amplitude-eliminated gaps

    L_minus=kappa*d*a_-*m-P,
    L_plus=P-12*d*a_+*m                                 (12)

remain affine in Z. Minimize each entire shared expression at all16 corners
of one Z box, then enclose its remaining nonlinear dependence. This retains
cross-row cancellations and the same distance/source/gap for every row.
For a rigorously obtained whole-cell lower L of either gap, L>0 and L²>b²
exclude that cell of the harmonic relaxation. Equality remains compatible
with the closed noise budget. One completed gap proof suffices; an
incomplete corner list does not establish a whole-box lower bound.

The generic implementation preserves both grouped and exactly collected
expressions and the entire original operation-domain prefix. It checks
four-coordinate affinity, all corner enclosures, amplitude sector, selected
indices, original N and RMS allowances. Collection/resource failure retains
only complete prior variants or returns unresolved. Its fresh verifier
binds the caller's DAG, box and all settings, not merely a saved verdict.

API convention: the supplied `correlation_output` is the unpolarized
C=sum u_ka*(y_ka-F0_ka). The compiler itself forms P=epsilon*C using its
`sector` argument. A source adapter must not insert epsilon a second time.

## 5. What is still missing

The module is a generic algebraic certificate. Its supplied correlation DAG
must separately be associated with the actual flat-reference optical source,
rotor chart, actual observations, sign sector and the qualifying output
rows. It reports those optical hypotheses as unverified. Generic exclusion
examples are not optical exclusions. No numerical optical entrypoint is
called, and this version does not add such a source adapter.

This theorem uses the v16 output gate and terminal band, the v15 common
margin theorem and exact row collection, and the v14 affine-corner method.
It credits the earlier terminal inversion/rotor reduction. The new point is
the automatic reference-band proof, its two-sided finite harmonic consequence
and exact amplitude removal without row-sign or separation assumptions.
Useful whole-cell optical bounds, physical existence, reconstruction and
full18 global cost remain open.
