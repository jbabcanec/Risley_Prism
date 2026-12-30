> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md)

# A finite feasible observed-data escape at fifteen degrees

This note turns the previously audited nonfit flat-candidate saddle into
an explicit **two-sided, feasible descent step** for the actual 200-sample
summed least-squares objective. All three target wedges may be active,
the last target wedge is fifteen degrees, glass and geometry remain
continuous native unknowns, and deterministic per-axis RMS noise up to
`1e-5` is allowed. The direction is selected from observed data.

The step length is the rational number `1e-7` in the two native coordinates
(last wedge in degrees, last speed in Hz). At least one sign reduces the
objective by at least

    1 / 1200000000000000.

The guaranteed decrease is very small. This is a finite escape theorem
for a specified family, not a practical iteration-count claim, recovery
algorithm for arbitrary initial states, or full18 convergence result.
No optical observations, rotor sample values, or inverse iterations were
evaluated to establish it.

## 1. Target, observations and candidate

Use `t_k=k/20`, `k=0,...,199`, and

    J(theta)=1/2 sum_k |F(theta)_k-Yobs_k|_2^2.

The exact target is the all-active family from
`WIDE_ANGLE_RESEARCH_2026_09_27.md`: speeds `(3/5,9/5,3)` Hz, zero phases,
zero source/beam, positive wedge angles at most fifteen degrees, with the
last exactly fifteen degrees. All three glass indices and both geometry
coordinates range independently over the native priors. The observed
record may differ from that exact target by deterministic noise satisfying
either a per-coordinate absolute bound `eta<=1e-5`, or, more generally,

    sqrt(sum_k ex(k)^2/200)<=eta,
    sqrt(sum_k ey(k)^2/200)<=eta,   eta<=1e-5.

These are worst-case deterministic conditions, not distributional claims.

The candidate has zero beam/source and all wedges zero, speeds
`(1/2,3/2,5/2)` Hz, and arbitrary continuous native glass/geometry. Its
record is exactly zero. Only its last phase, last wedge and last speed
will change. Setting its last phase to either `+9` or `-9` degrees leaves
its record and objective unchanged because that wedge is flat.
In the trigonometric formulas below, the selected phase is
`phi=+pi/20` or `-pi/20` radians.

## 2. Uniform target-coordinate and physical-domain bounds

The existing all-state monotonicity/reflection proof gives target face
quantities below `.469,.686,.927` and outgoing air sines below `.225,.474`
after the first two prisms. At the positive outer endpoint, with
`s0=13/50`, `n0=1801/1000` and `sqrt(1-s0^2)<483/500`, the third satisfies

    R3>3/8,
    b3 < (927/1000)(483/500)-(3/8)(13/50) < 4/5.

Monotonicity and odd reflection extend this to independent signed rotor
components. Thus all air cosines exceed `3/5`. For every prism entry,
`|a|<=237/500`, and the glass axial component
`B=sqrt(n^2-a^2)>6/5`. The face slope obeys `|m|<13/48`.

The exact transverse position transfers are

    p_exit=(p_entry+3*a/B)/(1-m*a/B),
    p_next=p_exit*(1-m*b/V)+L*b/V.

They imply `1-m*a/B>7/8`, `|1-m*b/V|<3/2`, and `|b/V|<4/3`.
These absolute-value estimates handle either sign of a leg and do not
assume positive signed propagation lengths. At an inter-prism gap
`L<=15`,

    |p_next| <= (12/7)|p_entry|+772/35 < 2|p_entry|+23.

The initial coordinate is zero, so the third entry has absolute coordinate
below 69. The third exit is below `2808/35`; propagation to the screen
with `d<=200` gives

    |Y_axis(k)| < (3/2)(2808/35)+200(4/3)
                =40636/105 <400.

This holds for every target rotor state, with no sampling. Under either
noise condition in section 1, each observed coordinate has absolute value
below 401. For RMS noise this follows from `|e_axis(k)|<=sqrt(200)*eta<1`.

For the candidate, perturb only the last wedge `alpha` and speed `N`.
With the upstream wedges and beam/source zero, its **exact** screen
coordinate is

    F_axis=d*k(b_n(s)),
    b_n(s)=s*g_n(s),
    g_n(s)=n*sqrt(1-s^2)-sqrt(1-n^2*s^2),
    k(b)=b/sqrt(1-b^2),
    s=sin(pi*alpha/180)*cos(2*pi*N*t+phi)   [X],
    s=sin(pi*alpha/180)*sin(2*pi*N*t+phi)   [Y].

The upstream glass indices and gap remain arbitrary; they disappear from
this formula because their rays and transverse coordinates stay zero.
On any path `alpha=xi*v_alpha`, `N=5/2+xi*v_N` with
`|v_alpha|,|v_N|<=1` and `|xi|<=1/2`, we have `|s|<=1/100`.
Both relevant square-root denominators exceed `99/100`, the outgoing
sine has absolute value below `3/100`, and all interfaces are transmitted.
The perturbed speed lies in `[2,3]`; the wedge lies in `[-1/2,1/2]` degrees.
Both signs remain inside the native prior, including the speed gaps from
the other two candidate rotors. The unchanged hardware can be anywhere
in its native range, including its boundary.

## 3. Observed-data phase selection, including deterministic noise

Put `kappa=pi/180` and `K=(n3-1)*d`. Native bounds give `15<=K<162`.
At a flat last wedge the Hessian in `(alpha,N)` is exactly

    [[a,b],[b,0]],       a=200*kappa^2*K^2,

because `F_alpha_alpha=0` and all pure speed derivatives vanish. These
identities hold for arbitrary observed data, even when the gradient is
nonzero. The mixed entry is computed from the observed record alone:

    b(phi)=kappa*K sum_k 2*pi*t_k *
               [Yobs_x(k)*sin(2*pi*(5/2)*t_k+phi)
                -Yobs_y(k)*cos(2*pi*(5/2)*t_k+phi)].

The exact target has a 100-sample period and the audited reflection
identity `Re W=X(0)>15/4`. Consequently at least one phase in `+/-9`
degrees has

    |b_true|/K > (pi^2/18)*(15/4)*sin(9 degrees) >9/32.

For coordinatewise noise, using `sum t_k=995` gives

    |b_obs-b_true| <= kappa*K*2*pi*(1990)*eta <219*K*eta.

For the broader per-axis RMS condition, Cauchy-Schwarz gives

    |b_obs-b_true| <= kappa*K*2*pi*sqrt(2646700)*eta
                   <219*K*eta,

since `sum t_k^2=26467/4`, the combined two-axis noise norm is at most
`20*eta`, and `sqrt(2646700)<1990`. No noise independence or probability
argument enters.

At `eta<=1e-5`, the same target-selected phase therefore has
`|b_obs|/K>27/100`. Also `a/K^2=pi^2/162<61/1000`, so

    b_obs^2-a > (119/10000)*K^2 >=1071/400 >1.

An implementable rule is thus to evaluate the two observed mixed entries
with outward arithmetic and choose either phase for which

    b(phi)^2>a+1

is certified. There is no need to compare their magnitudes exactly, infer
the target hardware, or know which phase the proof selected. At least one
inequality has a uniform positive gap, so progressively refined valid
enclosures resolve the test. This rule uses the full noisy record; it
does not impose target periodicity on noisy observations.

Once the directly checkable bounds `max|Yobs|<401` and `b(phi)^2>a+1`
hold, the descent construction below applies to that observed record
without knowing its generator. The specified target/noise family is used
to guarantee that one of the two phase tests succeeds.

## 4. A rational direction without a spectral computation

Let `u=|b|`, `beta=u/(a+1+u)`, and

    v=(-sign(b)*beta, 1-beta).

Its coordinate absolute values sum to one. Direct algebra gives

    v^T H v + |v|_2^2
      =(a+1)*(a+1-u^2)/(a+1+u)^2 <0,

so `v^T H v<-1/2`. No eigenvector or eigenvalue evaluation is required.
Replace beta by a dyadic `beta_tilde` in `[0,1]` satisfying
`|beta_tilde-beta|<=2^-30`, and use the analogous direction `v_tilde`.

The observed bound 401 implies `|b|<219*K*401<15,000,000`, while `a<1700`.
As a function of beta the curvature is

    Q(beta)=(a+2u)*beta^2-2u*beta.

Its absolute derivative on `[0,1]` is below `31,000,000`; therefore dyadic
rounding changes curvature by less than `31,000,000/2^30<1/16` and

    v_tilde^T H v_tilde < -7/16.

The direction is rational, preserves the coordinate absolute-sum bound,
and can be obtained by a finite certified interval computation. Rounding
must satisfy the stated error; an unchecked floating eigenvector is not
the construction used here.

## 5. Explicit third- and fourth-derivative bounds

Here derivatives with respect to `s` are bounded first, then composed
with the degree/Hz path. For `|s|<=1/100` and native `n<2`, differentiation
of `sqrt(1-q*s^2)` gives

    f'=-q*s/f,  f''=-q/f^3,  f'''=-3*q^2*s/f^5,
    f''''=-3*q^2*(1+4*q*s^2)/f^7.

The root lower bound `99/100` yields valid absolute bounds for derivative
orders zero through four:

    g_n: (3, 1/16, 7, 1, 60),
    b_n: (3/100, 4, 1/5, 22, 5),
    k:   (1/33, 2, 1/10, 4, 2),
    d*k(b_n(s)): (7, 1600, 400, 61000, 130000).

For the path in section 2, `pi/180<1/50` and `2*pi*t<63` give

    |s^(0..4)| <=(1/100, 13/20, 43, 2740, 178000).

The chain rule then gives, separately for each screen coordinate,

    |F^(0..4)| <=(7, 1040, 69000, 4500000, 300000000).

All constants are uniform over the entire path radius, all native candidate
glass/geometry and every `t` in `[0,199/20]`. For a single residual coordinate,

    J'''=3*F'*F''+(F-Yobs)*F''',
    J''''=3*(F'')^2+4*F'*F'''+(F-Yobs)*F''''.

There are 400 coordinates and `|F-Yobs|<408`. Thus

    |J'''| < 10^12,
    |J''''| <=62161200000000 < M4=10^14.

The reproducible control checks the scalar derivative identities and every
rational envelope inequality exactly. No actual time-dependent optical
coordinate is substituted into them.

## 6. Two signs give a finite decrease and a finite selection criterion

For `j(xi)=J(theta+xi*v_tilde)` after choosing the phase, Taylor's theorem
with the fourth-derivative bound gives

    [j(t)+j(-t)]/2
      <=j(0)+(t^2/2)*j''(0)+M4*t^4/24
      <=j(0)-7*t^2/32+M4*t^4/24.

The odd terms, including a possible noise-induced nonzero gradient, cancel.
Take the rational step `t=1/10000000`. Both candidates are feasible by
section 2, and `M4*t^2=1`, so

    min(j(t),j(-t)) <=j(0)-17*t^2/96
                    <j(0)-D,
    D=t^2/12=1/1200000000000000.

This is a decrease of the **actual summed observed-data objective**, not
of a feature surrogate, matrix envelope, or unobserved coefficient error.

For selecting the sign numerically, use `F(theta)=0` to evaluate the exact
objective difference directly:

    Delta_plus/minus =sum_(k,axis) [F_plus/minus^2/2-Yobs*F_plus/minus].

This avoids subtracting two large objective values. Let
`D=1/1200000000000000`. The exact best-sign decrease above is `(17/8)*D`.
If each difference is enclosed in an interval of width at most `D/4`, at
least one interval has upper endpoint at most `-(15/8)*D`. Returning
either candidate whose upper endpoint is below `-D` therefore certifies
the full stated decrease. Equal candidate objectives cause no
selection problem. The required interval accuracy is explicit and much
finer than ordinary double precision may deliver after cancellation.

The proof supplies this finite sufficient selection criterion and a finite
pair of rational parameter perturbations. Evaluation/refinement must use
valid enclosures of the supplied observed numbers and elementary functions;
unresolved fixed-precision arithmetic cannot be called a successful step.
The present controls do not execute these optical evaluations or claim a
runtime for them.

## 7. Reproduction and limits

Run `python experiments/finite_saddle_escape_control_2026_09_27.py`.
The exact, source-hashed report is
`experiments/results/constructive_turbo_2026_09_27/finite_saddle_escape.json`.
It checks eight scalar derivative identities, physical denominator/position
bounds, path derivatives, curvature rounding, deterministic noise constants,
and the final Taylor decrease. Every optical evaluation counter is zero.

The result closes the finite-step gap for this family of flat nonfit
candidates, with deterministic observation noise. It retains unknown
candidate/target glass and geometry but does not extend the family to
arbitrary beam/source, target speeds, wedge patterns or candidate states.
Repeated descent need not preserve the same hypotheses and is not proved
to converge to a compatible reconstruction. Full native inverse recovery
remains open.
