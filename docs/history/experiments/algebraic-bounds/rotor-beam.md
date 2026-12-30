> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/rotor_beam_README.md)

# Native rotor cuts and a global beam bound

These are further observation-only restrictions for the frozen independent-axis
record, with all18 parameters initially unknown over the original broad prior.
The ideal clock is k/20. They do not concern the separate coupled-vector model
and do not establish global1/1000 recovery. Earlier proof sources and evidence
remain unchanged.

## A temporal rotor/glass inequality at295 ports

For each axis, sample and sign sigma, write s_i for its actual projected face
sine and beta for its beam angle. The exact normalized Snell increment obeys

    u_i-u_(i-1)=s_i*(D_i-E_i),
    0<=D_i-E_i<=sqrt(ng_i^2-1).

Therefore every reflected prefix horizontal component is bounded above by

    Z=sigma*sin(beta)+sum_i sqrt(ng_i^2-1)*max(sigma*s_i,0).

If Z<=z in[0,1), air slopes are at most z/sqrt(1-z^2), and glass slopes at
most z/sqrt((13/10)^2-z^2). Their signs may be negative; the upper bounds are
positive. The exact affine position formula and the existing all-prism gain
bound G=11/8 imply

    sigma*Y <= U(z),
    U(z)=5G^3+[6G^3+15(G^2+G)+200]*z/sqrt(1-z^2)
         +3(G^3+G^2+G)*z/sqrt((13/10)^2-z^2).

Whenever sigma*observed-eta>U(z), Z>z is necessary. Each port's threshold
is selected on an exact4096-denominator grid, with outward dyadic evaluation
of U and a strictly positive saved contradiction gap. This is coefficient
construction from the data, not parameter fitting or a statistical test.

`rotor_amplitude_certificate.json` contains295 necessary ports:34 negativeX,
62 positiveX and199 positiveY. Eighty ports also justify the common exact
threshold1/7. The t0Y grid threshold is599/4096. A native DAG compiler may
attach all295 cuts even when its expensive optical graph uses fewer samples:
these inequalities involve only native angles, speeds and indices.

At sample k,

    s_i=sin(ax_i)*cos(2*pi*N_i*k/20+ay_i*pi/180) forX,
    s_i=sin(ax_i)*sin(2*pi*N_i*k/20+ay_i*pi/180) forY.

The positive part is(s+abs(s))/2. Closed Z>=z is a safe outer implementation
of the strict necessary inequality. No optical-state decision variables are
needed. No physicality assumption is made between observed sample times.

`rotor_amplitude_cuts.verify(record,certificate)` recomputes the coefficient
proof and source/data bindings. `select_ports(record,certificate,indices)`
replays before returning the requested sample ports. The serialized artifact
uses exact rational strings. Five tamper controls pass. Rigorous interval
evaluation retains the saved blind candidate at every port, with minimum
slack above0.150. This candidate is used only for the final retention control,
not the proof or its constants; no generating parameters are read.

## A global physical-coordinate bound: beam_y>−1.25degrees

At t=0 the Y projected face is sin(ax_i)*sin(ay_i), so its absolute value
is at most sin(18degrees)^2, approximately0.09549, across the entire native
prior. This does not assume small unknown wedges. The full prior already
limits both wedge magnitude and phase offset to18degrees.

`zero_time_beam_bound.py` proves each complete symmetric incoming-ray/face/
glass rectangle is physical before applying monotonicity. It checks positive
normal derivative, transmitted sine below one and positive forward direction.
The positive endpoint recursion then yields approximate full-prior bounds:

| Stage | Outgoing horizontal magnitude | Normalized exit-root lower | Safe gain upper |
|---|---:|---:|---:|
|1|0.50782548|0.80903029|1.093|
|2|0.59648951|0.74199341|1.117|
|3|0.68996878|0.65464520|1.149|

All stored values are outward exact rationals. The glass upper endpoints are
the original binary64 endpoints, not an inward decimal substitution.

Under the hypothetical region beam_y<=−5/4degrees, initialize the signed ray
upper at sin(−5/4degrees), then propagate monotone outgoing-ray bounds. For
the position recurrence, the safe bound is

    A*Q <= G_i*max(Q_upper,0),

because A>=0. A negative outgoing-slope upper is multiplied by the minimum
allowed distance; a positive one by the maximum. This preserves the signs
of adverse contributions and imposes no internal travel-direction condition.

The resulting first Y output is at most53.836111160566894, whereas the actual
observed lower band is54.13708857809549. The exact contradiction gap exceeds
0.3009774175. Hence every compatible original-prior system satisfies

    beam_y>−5/4degrees.

All other17 native parameters remain free. This excludes the entire slab
beam_y in[-25,−5/4], whose original-prior geometric volume fraction is19/40,
or47.5%. This is not a posterior probability or the fraction of physically
admissible systems. Its overlap with prior exclusions must be composed, not
added numerically.

The executable `ZeroTimeBeamContractor(record,certificate).contract(cell)`
returns an exact native cell contraction or exclusion with a proof binding.
It excludes cells whose upper beam endpoint is at most−5/4, and otherwise
uses the safe closed outer lower endpoint−5/4. `verify(record,certificate)`
recomputes the complete envelope and signed position bound.

`zero_time_beam_controls.json` records exact and serialized replay, seven
tamper controls, the negative-distance branch, boundary exclusion, refusal
to claim the stronger unproved−1degree cutoff, and retained membership of
the saved blind candidate. Both the derivation and default implementation
received an independent mathematical/source audit with no substantive defect.

## Stronger t0 phase/glass coupling

The same whole-prior envelope supplies exit-root lower bounds e_i. Since
sqrt(ng_i^2-1+E^2)-E decreases with E, the exact normal gap obeys

    D_i-E_i <= delta_i(ng_i),
    delta_i(n)=(n^2-1)/(sqrt(n^2-1+e_i^2)+e_i).

The resulting native expression

    Z0=sin(beam_y)+sum_i delta_i(ng_i)*max(sin(ax_i)*sin(ay_i),0)

must exceed9/50. Otherwise, using the sharper stage-specific gain caps above
in the affine amplitude bound would give Y0<=53.437107541, contradicting
the actual record by more than0.699981. `zero_time_rotor_certificate.json`
saves this separate proof and its rigorous candidate retention check. This
sharper coefficient is valid only at t=0; it must not be attached to arbitrary
later phase values.

These results have been passed to the main interval-cover implementation.
The source proofs, exact certificates and retention controls are complete;
integration performance and remaining full-prior coverage are recorded by
the parent cover task. No global SOLVED claim follows from these cuts alone.
