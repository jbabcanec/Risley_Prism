> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CENTER_EXTENSION_SOURCE_SPEC_2026_09_27.md)

# Exact source specification for a center coefficient compiler

September 27, 2026. Independent specification review. No optical parameter
vector, state, observed record, forward value, extension value or contracted
optical graph is used. All checks below concern free-symbol identities,
literal rational constants and uninstantiated source equations.

## Domain, coordinate order and clock

The nonlinear coordinate tuple is
`q=(h1,h2,h3,a1,a2,a3,p1,p2,p3,n1,n2,n3,b_x,b_y)`.
Its source indices are `(0,...,11,14,15)`. The remaining coordinates form
`z=(d_W,gap,source_x,source_y)` at source indices `(12,13,16,17)`, with the
unchanged box `[50,200] x [2,15] x [-5,5] x [-5,5]`.

The compiler domain is the rational angular outer box: `|h_i|<=2/3`,
`|a_i|<=1/3`, `|p_i|<=1/6`, `|b_axis|<=1/2`. Each glass coordinate has exactly
the stored-binary rational endpoints `Fraction(float(model.LO[9+i]))` and
`Fraction(float(model.HI[9+i]))`. These are not the decimal rationals 13/10
and 9/5; the former may be used as a safe lower bound, while 1801/1000 is a
safe upper bound. The misleading exact-decimal description of the generic
`algebraic_graph.py` does not describe `build_reduced_transfer_graph`.

Physical transformations, with angular inputs in degrees, are
`h_i=tan(pi*N_i/20)`, `a_i=tan(pi*ax_i/180)`,
`p_i=tan(pi*ay_i/360)`, `b_axis=tan(pi*beam_angle_axis/180)`.
The exact sample clock is `t_k=k/20`, for `k=0,...,199`; it is not a claim
about every binary64 timestamp produced by numpy.arange. The native prior
is contained in this outer box. An arbitrary rational center in the outer
box need not be native. No sorting or permutation of prisms is permitted.

Distances for both profile moduli mean the ordinary infinity norm of this
transformed fourteen-vector, not degrees or a normalized prior-width norm.
The universal quarter-power comparison requires distance at most one.

## Rotor and each projected face

For prism i define

```
cs=(1-h_i^2)/(1+h_i^2), sn=2*h_i/(1+h_i^2),
U_0=a_i*(1-p_i^2)/(1+p_i^2), W_0=2*a_i*p_i/(1+p_i^2),
U_(k+1)=cs*U_k-sn*W_k, W_(k+1)=sn*U_k+cs*W_k.
```

Thus `U+iW=a*(1+ip)^2/(1+p^2)*((1+ih)/(1-ih))^k` with positive rotation.
Equivalently the phase is `ay*pi/180+2*pi*N*k/20`. Negative wedge amplitude
and speed, zero amplitude, repeated speeds and phase boundaries remain in
the domain. The rotor norm is `U^2+W^2=a^2`.

For axis x use `(V,secondary)=(U,W)`; for axis y use `(W,U)`. Set
`R=sqrt(1+a^2)`, `Q=sqrt(1+secondary^2)`, `c=Q/R`, `s=V/R`.
The projected outward normal is `(s,-c)` and `c^2+s^2=1`, `c>0`.
Its slope is `V/Q`. This is the canonical model's separate-axis projection;
substituting a radial three-dimensional refraction law would change the source.

## Raw direction and denominator copies

Initially `x=b/sqrt(1+b^2)`. At each prism set

```
B=sqrt(n^2-x^2), w_raw=c*x+s*B,
w=clip(w_raw,-lambda_i,lambda_i), r=sqrt(1-w^2),
u=c*w-s*r, t=s*w+c*r,
D=Q*B-V*x, E=Q*t-V*u.
```

In the universal mode every lambda_i is one. For the optional data-margin
mode, lambda_1=1 and `lambda_i=sqrt(1-m_i^2)` for i=2,3, with fixed rational
`0<m_i<1` supplied by the declared refined cap condition below. These are
exact algebraic cutoffs, not rounded rational replacements.

Always propagate this raw u as the next incoming x. The pair (u,t) is unit
and `E=R*r>=0`, including at r=0. It may be outside physical branch conditions
at an unphysical center; the extension does not assert otherwise. In
particular, do not substitute the denominator-clamped t into E or propagate
a direction reconstructed from a clipped slope. The raw physical tangent
residual must remain separately identifiable for branch validation.

Because raw `|x|<=1` and `n>=13/10`, B is positive everywhere in the outer
domain, with `B^2>=69/100>16/25`. The first exit retains the prior-wide
`r1>213/1000` even if later exits are not physical. The later roots may be
zero in the universal extension. A square-root arithmetic primitive must
retain a zero radicand and must not silently take sqrt(abs(radicand)).

Define copies only for division:

```
tau=(51/100,9/100,27/10000),
t_den=clip(t,tau_i,1), D_den=clip(D,83/100,19/10).
```

The raw D need not obey the physical 83/100 bound after transmission fails;
this is precisely why the denominator copy is required. A negative raw t
does not make the extension undefined. The exact product denominator is
always at least `(83/100)*tau_i>0` after these projections.

## Transfer coefficients and composition

A fully specified choice compatible with both audited modulus bounds is

```
g0=11/8,
G=(33/64,99/80,33/20),
S=(17/10,166/15,10000/27),
A_i=clip(B*E/(t_den*D_den),0,g0),
Bg_i=clip(A_i*x/B,-G_i,G_i),
T_i=clip(u/t_den,-S_i,S_i).
```

Bg must use the incoming x. In particular it is defined from the already
clipped A, not by an unrelated independently clipped raw ratio. This keeps
the exact extension used by the Bg difference proof. All three gain caps
follow from the separately audited physical `A<11/8` theorem; they introduce
no physical restriction and are narrower than the legacy caps used in the
universal modulus.

For a symmetric clip onto the indicated magnitude, compose

```
K2=clip(A2*A1,0,g0^2), K=clip(A3*K2,0,g0^3),
H2=clip(A2*Bg1+Bg2, plus/minus H2cap),
H=clip(A3*H2+Bg3, plus/minus Hcap),
J2=clip(A2*T1+T2, plus/minus J2cap),
J=clip(A3*J2, plus/minus Jcap),
H2cap=g0*G1+G2, Hcap=g0*H2cap+G3,
J2cap=g0*S1+S2, Jcap=g0*J2cap.
```

These composed clips are redundant in exact arithmetic once the individual
caps hold, but specify an unambiguous capped expression. They cannot enlarge
any difference bound. The exact output is affine in all four unchanged z:

```
beta=6*b_axis*K+3*H,
row=(T3,J,K,0) for axis x, and (T3,J,0,K) for axis y,
Fbar=beta+row*z.
```

The physical equality is obtained directly by composing
`P_next=A*P+3*Bg+G_distance*T` from `P1=source_axis+6*b_axis`, taking
the first two G_distance equal to gap and the third equal to d_W.
No division by K, A or E occurs; zero gain and rank-deficient fibers remain.
Do not clip Fbar itself, since an output clip can destroy this affine form.

The narrower caps above are compatible with `C14=112960000033` and the
universal quarter-power theorem: each individual cap is no larger than its
previous bound, and the difference proof uses only these upper bounds and
nonexpansiveness of fixed clips. The data-margin recurrence uses these same
g0,G,S caps explicitly.

## Optional cap contract and source agreement

With `Astar=165063/3125`, `C2=1024942546639/995400000` and
`M=192535/512`, an externally justified rational model-output cap
`0<=Rout<Astar` yields

```
m2=(200/211)*(Astar-Rout)/C2,
m3=(200/211)*(150-Rout)/(150+3*Rout+4*M).
```

The cap is in original screen-position coordinates, includes deterministic
noise allowances, and is not an angular restriction. It is a fixed mode
parameter, not another coordinate varying in the quoted Lipschitz norm.
Universal clipping preserves every transmitted source state, including
closed critical limits. The data-margin variant preserves only physical
states satisfying both normalized root floors at every axis/sample. The
output-to-root theorem ensures all compatible systems satisfy these floors
when the cap contract is justified. Ordinary transmission alone does not
justify the data-margin candidate gate.

Physical agreement from these diagnostics requires care: a returned clipped
root is not the original root when tangent clipping is active. In particular
the data-mode clipped root automatically meets its floor. A sufficient
direction-agreement check proves every raw tangent lies within its mode
cutoff and every raw vertical component is forward; then all directional
clips are inactive. Native membership and additional source obligations
remain separate. The clipped root alone cannot establish this condition.

A source-bound compiler must validate the source type, exact grid/count,
physical and auxiliary coordinate identities, all required priors, defining
equations and branch guards, and canonical output-row association. Additional
constraints can restrict physical solutions but do not make every extension
center physical. Binding names alone, or reusing a physical-only coefficient
enclosure at an unphysical extension center, is insufficient. In particular
the older margin recognizer does not check output_indices; a compiler that
attaches row identities must do so itself.

An arithmetic report should distinguish an interval enclosing coefficients
of this exact extension from physical feasibility. All 400 rows must remain
available and caller-owned row keys must bind later targets. The present
control only verifies symbolic identities and source contracts; it executes
no center oracle and provides no new inverse-angle guarantee.

Control: `experiments/center_extension_source_spec_2026_09_27.py`.
Report: `experiments/results/universal_attack_2026_09_27/center_extension_source_spec.json`.
