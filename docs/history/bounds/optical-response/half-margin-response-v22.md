> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md)

# Half-margin response bounds and global finite-row costs

September 27, 2026. This strengthens the original unflattened response on
the native fifteen-degree region where all three exits have R_i^2>=1/2.
It retains all eighteen native unknowns. Together with the separately proved
clipped comparison path, it yields a global vanishing pair bound on that
region, removing v21's small-step hypothesis for two qualified endpoints.
No optical state, rotor, observation, numerical expression or forward call
is evaluated. Scalar arithmetic below concerns whole-domain envelopes.

## 1. Sharper absolute derivatives on the half-margin region

Use the frozen v21 notation and identities, separately on either axis:

    B=sqrt(n^2-a^2), c=sqrt(1-s^2), q=a*c+B*s, T=B*c-a*s,
    R=sqrt(1-q^2), b=q*c-R*s, v=q*s+R*c, Delta=T-R,
    M=B*R/(v*T), f_a=1/M, f_s=v*Delta/(c*R),
    C=(B/T)*(s+q*R*v/T),
    D=s*{c*[1-n^2*(R/T)^3]+s*(n^2-1)*(q/T)^3}.

The prior convex direction identity propagates the native |a0|<7/16 to
|a|,|b|<1/sqrt2 whenever every exit has that half margin. Hence

    v>1/sqrt2>70/99, R>=1/sqrt2>70/99,
    B,T>sqrt(119/100)>109/100,
    |a|/B, |q|/T <13/20.

The correlated ratio bound follows from (1/2)/(119/100)=50/119<169/400.
Native faces satisfy |s|<13/50,c>24/25 and glass 13/10<=n<29/16.
Since Delta^2+2*R*Delta=n^2-1<585/256 and 1+140/99>585/256,
Delta<1. The local derivatives therefore obey

    1/M <(1169/1000)*(63/50)=73647/50000<3/2,
    f_s=Delta*(1+q*s/(c*R))<1+13/48=61/48,
    f_s/v^3=Delta/(c*R*v^2)<165/56,
    J=3*n^2/B^3=(3/B)*(1+(a/B)^2)<1707/436<4.          (1)

Here |q|/R<=1 follows from the half margin. None of these estimates
independently substitutes an upper glass index into a lower unrelated B.
The inherited global transmitted gain bound is 0<M<U=11/8.

The v15 polynomial estimates give |s+q*R*v/T|<2831/4000. Since
B/T=c+q*s/T<1169/1000,

    |C|<3309439/4000000<5/6.

As in v21, T^2>=n^2*R^2 implies 0<1-n^2*(R/T)^3<1. Also
(n^2-1)/T^2<1 and q^2<=1/2 give (n^2-1)*|q|^3/T^3<13/40. Thus

    |D|<(13/50)*(1+(13/50)*(13/40))
                          =28197/100000<2/7.          (2)

## 2. Complete native position and adjoint chain

Let P0=p+6*t0, Q_i=P_(i-1)+3*a_(i-1)/B_i and
P_i=M_i Q_i+ell_i*b_i/v_i, ell=(g,g,d). The unchanged native bounds
|p|<=5, |t0|<15/32, d>=50, g<=15 give |Q1|<285/32. On this half region
|b/v|<1 and 3|a|/(B*d)<39/1000. Therefore, with U=11/8,

    qbar1=57/320,
    qbar2=U*qbar1+3/10+39/1000=37371/64000,
    qbar3=U*qbar2+3/10+39/1000=584649/512000,
    |Q_i|/d<qbar_i.                                   (3)

The source position, beam and common gap are all retained. Let e_i bound
the magnitude of the outgoing angular adjoint divided by d. Because
v^-3<99/35, (1/M)*v^-3<297/70. The original exact backward chain gives

    e3=0,
    e_(i-1)=U^(3-i)*[11/100+(297/70)*(ellbar_i+(2/7)*qbar_i)]
                       +(3/2)*e_i,
    |F_si|/d<(165/56)*U^(3-i)*(ellbar_i+(5/6)*qbar_i)
                       +(61/48)*e_i,                 (4)

where ellbar=(3/10,3/10,1), and 11/100=U*4/50. Exact rational arithmetic
yields

    e=(10157280419/501760000,2880201973/250880000,
       719663153/125440000,0),
    response=(205774584103/12042240000,
              3942968513/376320000,13189539/2293760)
            <(18,11,6).                              (5)

This pointwise derivative theorem is independent of the new path proof.
No later prism has been flattened. The inequality concerns the actual
original physical output, not the common-baseline surrogate.

## 3. Global comparison by the separately constructed path

GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27 proves an absolutely continuous
path joining any two half-margin effective-sine triples at the same native
hardware and axis. Put delta_j=|s'_j-s_j| and k=1525/1308. Its coordinate
total variations obey

    TV(s1)=delta1, TV(s2)=delta2,
    TV(s3)<=max(delta3,k*((3/2)*delta1+delta2)).        (6)

The path remains inside the native face range and half margins. It clips
later faces into their conditional admissible intervals and is not asserted
to be the raw straight segment or a physical rotor trajectory. Integrating
the absolute derivative bound (5) along that path proves

    |F(s')-F(s)| <= d*[18*delta1+11*delta2
                 +6*max(delta3,k*((3/2)*delta1+delta2))]. (7)

For a simpler linear envelope, max(x,y)<=x+y and exact fractions give

    18+9*k=12423/436<57/2,
    11+6*k=3923/218<18.

Consequently the global necessary comparison is

    |F(s')-F(s)| <= d*[(57/2)*delta1+18*delta2+6*delta3]. (8)

Both endpoints must have all three half margins; one anchor alone does not
suffice for this global result. Their separation has no small-tube limit.
Identical states have identical outputs, and these costs vanish at coincidence.
The old v21 one-anchor local theorem remains available where only one row
is qualified. Pointwise output-affine estimates with variable rates cannot
silently be integrated using total variations as constant rates; (7) instead
integrates the absolute upper bounds directly and has no such issue.

## 4. Implementation, source and inverse limits

`global_half_row_transport_v22_2026_09_27.py` intersects (7) with all older
applicable costs, including signed ordered lower bounds. Its flow combines
original row weights before charging one original separate-axis RMS support.
Generic Boolean premises are unproved caller obligations. Missing premises
remain unresolved rather than extending the physical scope.

The source compiler retains the authenticated v20/v21 lag-factorized DAG,
all18 input ranges, original source constraints, exact sample clock and row
indices. It binds the new half caps and global path theorem. The future
numerical wrapper reuses the original native-angle and direct output gates;
the global improvement is enabled only for pairs whose two endpoints are
qualified. That numerical API is implemented and source-reviewed but never
called in these controls. Symbolic compilation supplies no data or existence
certificate, and original physical constraints remain obligations.

The same module now also binds paired-axis graph energy to the original
source. For each integer sample lag it constructs the exact unit-step
recurrence z^lag-1, z=(1-h^2+2*i*h)/(1+h^2), and the return magnitude

    sqrt(clamp(-(Re(z^lag)-1)/2,0,1)).

The clamp agrees with the exact unit-circle identity for every real chart
input; it is not a correction of invalid optical roots. This return is
|sin(pi*N*lag*dt)|, depends only on the prism's h speed chart, and is shared
by every equal-lag edge. The amplitude sqrt(a^2/(1+a^2)) depends only on its
original signed wedge tangent. Symbolic ancestry checks these assertions
while the complete original optical operation prefix and all18 coordinates
remain retained. No physical rotor is numerically evaluated.

The future paired-source gate requires both axes at every selected original
sample, qualifies every endpoint using the same original-N RMS allowances,
and only then encloses its entire source DAG. The exact return/amplitude
enclosures, distance box and global coefficients feed the generic graph
kernel with its checked Laplacian support. Source mutation, foreign clocks,
partial row maps and typed declaration corruption are rejected. The wrapper
remains unexecuted; source compilation alone supplies no optical exclusion.

The theorem is a global forward comparison on a data-qualifiable region,
not global inverse confinement. Unknown rotors, signed/zero wedges and
speed collisions remain. The separate v22 phase-free graph consequence uses
(8) to retain both-axis circle geometry; the separate quotient audit shows
why these uniform constraints cannot by themselves identify six nuisance
directions. No recovery, useful global covering cost or archive increase
follows from (5)-(8) alone.
