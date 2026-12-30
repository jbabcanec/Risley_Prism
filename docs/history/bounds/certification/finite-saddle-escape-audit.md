> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_SADDLE_ESCAPE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the finite observed-data escape

September 27, 2026. Reviewed the derivation and scalar controls for
`FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md`, the earlier wide-angle
stationary-family proof, and the canonical separate-axis optical model.
The audit uses exact algebra and whole-domain inequalities. No optical
record, rotor sample values, forward state or inverse iteration was evaluated.

**Verdict:** the finite two-sided descent theorem is supported for its
stated symbolic family, including deterministic per-axis RMS noise.
The finite-arithmetic sign selection needs the extra curvature reserve
described below to retain the full advertised decrease. This is a
family-specific escape result, not a full18 recovery theorem or a global
strict-saddle result.

## 1. Optical formula, units and feasible path

At the flat candidate, zero source/beam and two upstream flat prisms
leave the incoming ray and transverse position at zero at the last
prism. Its glass ray is also normal before the tilted exit. Consequently
the exact screen coordinate is the scalar expression

    f(s)=d*b(s)/sqrt(1-b(s)^2),
    b(s)=s*(n*sqrt(1-s^2)-sqrt(1-n^2*s^2)).

There is no omitted upstream thickness or gap term in this configuration.
The effective input is `s=sin(pi*alpha/180)*cos(2*pi*N*t+phi)` for X
and the corresponding sine for Y. Here `alpha` is in degrees, `N` is
in cycles per time unit, and `phi=+/-pi/20` radians for the selected
nine-degree phases. The canonical model traces the two scalar axes
separately; substituting a radial three-dimensional ray formula would
be a different model.

The exact period/reflection identities use the declared rational grid
`t_k=k/20`. This is not a bit-for-bit equivalence claim for floating
`np.arange` timestamps. Applying the family guarantee to such a record
requires its timestamp/model discrepancy to be included in the stated
deterministic allowance or separately bounded.

On `alpha=xi*v_alpha`, `N=5/2+xi*v_N`, with coordinate magnitudes at
most one and `|xi|<=1/2`, the effective sine has magnitude at most `.01`.
The glass and outgoing-air radicals remain strictly positive, with the
quoted `.99` lower bounds. The last speed stays in `[2,3]`, its wedge
in `[-.5,.5]` degrees, and the other candidate coordinates remain fixed
within their native priors. The steps are feasible even when unchanged
glass or geometry is at a prior boundary. Candidate and target glass
values need not agree, and neither set is discretized.

The target family is more restricted than the native domain: target
speeds `(3/5,9/5,3)`, zero phases and source/beam, all wedges positive
and at most fifteen degrees, with the last exactly fifteen degrees.
The previously audited all-state transmission envelope applies to that
whole family, not only a sampled trajectory.

## 2. Independent target-coordinate bound

The monotone positive-endpoint bound gives outgoing sine caps
`1/4,1/2,4/5`. The last follows from

    1-(927/1000)^2>(3/8)^2,
    (927/1000)(483/500)-(3/8)(13/50)<4/5.

The subtraction is evaluated after maximizing at the common positive
face cap, as required by the earlier monotonicity proof. Reflection then
covers both signs. Air slopes are bounded by `1/3,2/3,4/3`; native face
slopes have magnitude below `1/3`; the second and third incoming glass
axial components exceed one.

Using the exact signed-position transfer with absolute values yields a
particularly simple independent sequence:

    E1=0,
    |P2|<5,
    |E2|<(5+3/4)/(1-1/12)=69/11,
    |P3|<(69/11)(1+2/9)+10=53/3,
    |E3|<(53/3+3/2)/(1-1/6)=23,
    |Y|<23*(1+4/9)+200*(4/3)=2699/9<300.

Here `P` denotes entry-plane position and `E` exit position. This is
stronger than the source note's `<400` bound, which is therefore safe.
No positivity of signed propagation lengths is assumed. Keeping the
source's conservative constants gives `|Yobs|<401` under either noise
convention and candidate residual magnitude below 408.

## 3. Mixed Hessian and deterministic noise

Let `K=(n3-1)*d`, so `15<=K<162`, and `kappa=pi/180`. At zero wedge,
`F_alpha_alpha=0`, every pure speed derivative vanishes, and the exact
two-coordinate Hessian for arbitrary observed data is

    H=[[a,b],[b,0]],  a=200*kappa^2*K^2.

The factor 200 is correct: at each sample the squared X and Y wedge
derivatives sum to `kappa^2*K^2`. There is no extra factor of two.
Differentiating in speed supplies `2*pi*t`, so the stated mixed entry
has the correct degree/Hz units and sign. Noise changes `b` but not `a`.

The all-active target's period/reflection calculation gives
`Re W=X(0)>15/4`. Therefore one of the two phases has
`|b_true|/K>9/32`. The coordinatewise noise estimate `<219*K*eta`
checks directly.

For deterministic per-axis RMS noise at most `eta`, the combined
400-coordinate error vector has norm at most `20*eta`. Meanwhile

    sum_(k=0)^199 (k/20)^2=26467/4<82^2.

Cauchy--Schwarz gives the independent, stronger estimate

    |b_obs-b_true| < [79376/441]*K*eta <180*K*eta.

Thus the source's common factor 219 safely covers RMS noise as well.
Each coordinate error is also at most `sqrt(200)*eta<1` at `eta=1e-5`.
No stochastic or independence assumption is involved.

The resulting gap

    b_obs^2-a>(.27^2-.061)*15^2=1071/400>1

ensures that a certified search of the two phases can identify one with
`b^2>a+1`. The observed data need not retain the noiseless symmetries.
The objective may have nonzero gradient; the later two-sided argument
does not assume stationarity under noise.

After phase selection, the finite descent proof needs only the observable
bound `max|Yobs|<401` and a certified `b^2>a+1` at the stated flat
candidate. It therefore applies conditionally to any record passing
those checks. The all-active target/noise family proves that a phase
passing the checks exists; it is not used as hidden data by the step rule.

## 4. Direction, fourth derivatives and Taylor remainder

For `u=|b|` and `beta=u/(a+1+u)`, the proposed direction
`(-sign(b)*beta,1-beta)` satisfies

    v^T H v+||v||^2=(a+1)*(a+1-u^2)/(a+1+u)^2<0.

Its squared norm is at least one half, hence its curvature is below
`-1/2`. With `a<1700`, `u<15000000`, the curvature derivative with
respect to beta on `[0,1]` is bounded by `2*(a+u)<31000000`.
A certified dyadic beta error at most `2^-30` therefore changes
curvature by less than `1/16`, giving the useful reserve

    v_tilde^T H v_tilde < -7/16.

The rational direction stays in the unit coordinate box. Beta must be
enclosed and rounded with the stated error; an ordinary floating-point
direction without such a check is not sufficient.

I differentiated the scalar radical/slope expressions and checked their
absolute derivative envelopes analytically. The derivatives of the
effective sine follow from Leibniz's rule, with degree rate below `1/50`
and temporal phase rate below 63. An independent exponential-series jet
calculation reconstructs all repeated-chain-rule coefficients and
confirms the path bounds

    (7,1040,69000,4500000,300000000).

Squaring the residual jet independently gives

    |J''''|<=400*[3*(69000)^2+4*1040*4500000+408*300000000]
            =62161200000000<10^14.

The two-sided Taylor average cancels both the gradient and cubic term.
With `t=1e-7`, the weaker curvature bound `-1/4` already proves an
existence decrease `D=t^2/12`. The stronger retained reserve proves

    min(Delta_plus,Delta_minus) <= -(17/96)*t^2=-(17/8)*D.

This is a finite step within the proved neighborhood, with all constants
uniform over the retained continuous hardware. It is a statement about
the summed objective; dividing that objective by 200 divides its
guaranteed decrease by 200.

## 5. Finite comparison precision and scope

Evaluate trial objective differences as
`sum(F_trial^2/2-Yobs*F_trial)` because the base candidate record is zero.
This avoids subtracting two large objective values, although significant
cancellation can remain inside the sum.

If each difference interval has width at most `D/4`, the reserve above
puts at least one upper endpoint at or below `-(15/8)*D`. Selecting a
trial with certified upper endpoint below `-D` therefore certifies the
full advertised decrease `D=1/1200000000000000`.

The reserve matters: if only the weaker existence decrease `D` were
used, interval width `D/4` would certify only `3D/4` for the trial chosen
by its upper endpoint. The source author was notified and incorporated
the stronger reserve. Finite comparison therefore has an explicit error
budget rather than an implicit exact-arithmetic comparison.

Observed samples are treated as given numbers for the objective. The
deterministic noise bound relates them to the unknown target; it is not
an irreducible interval width for each numerical objective evaluation.
The theorem requires valid, refinable arithmetic enclosures for those
given numbers and elementary functions. No evaluation/runtime claim is
made by the algebra controls themselves.

Independent supporting control:
`experiments/finite_saddle_escape_independent_audit_2026_09_27.py`;
source-bound report:
`experiments/results/constructive_turbo_2026_09_27/finite_saddle_escape_independent_audit.json`.
The new finite escape is positive progress beyond a curvature obstruction.
It does not show that subsequent steps remain in the same family or that
repeated descent finds a compatible eighteen-parameter reconstruction.
