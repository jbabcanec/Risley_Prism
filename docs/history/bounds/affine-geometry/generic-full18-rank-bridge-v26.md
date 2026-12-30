> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GENERIC_FULL18_RANK_BRIDGE_V26_2026_09_27.md)

# Archived full18 rank evidence, its clock contract, and the projected14 criterion

New v26 work, September 27, 2026. This is a read-only provenance and scalar
containment audit of already saved certificates, followed by free matrix
algebra. No archived audit or optical certificate kernel is rerun. No
optical state, observation, Jacobian, derivative, rotor, DAG, forward map
or inverse procedure is evaluated.

The archive does contain a source-authenticated execution of a rigorous
full18 local-rank test inside the connected seven-degree interior. Under
that archive's established validated-arithmetic and computation contract,
it supplies the nonidentity witness for the SAME stored 200-time clock.
It does not supply a self-contained replayable optical certificate: the
preconditioner and Jacobian enclosure arrays are not retained. Nor does
it discharge the witness premise for the distinct exact k/20 clock.

## 1. What is old, and what this inspection adds

`T5_DOMAIN_TOPOLOGY_2026_09_17.md`, Sections4-5, already proves the
conditional real-analytic propagation from one same-model, same-clock
full-rank witness. It already cites the local-identifiability archive
and explicitly distinguishes literal binary timestamps from the ideal
k/20 grid. Neither analytic genericity nor the need for a rank witness
is new here. The companion `GENERIC_AFFINE_RANK_V26` independently states
the primary zero-set theorem with its exact assumptions.

This note adds an explicit archived certificate whose entire saved box
lies in the seven-degree interior, a source/hash/coordinate/clock audit,
and a precise division-free projected14 target. It does not replace the
remaining nonlinear rank obligation by four-affine rank, or turn a
saved success label into an independently replayed optical theorem.

## 2. Existing evidence and its authenticated source chain

The original saved files are under
`experiments/results/lisa_2026_09_10/`:

* `local_identifiability_all.jsonl`, SHA256
  `c78dbc0ed0654b2ded5a22988f3c230522819383d55acc55f8ad740d0229a793`;
* its manifest, which binds the generation script, `fmodel.py`,
  `certify_det.py`, and `ivx.py`, and declares200 points,T10,all samples;
* `local_identifiability_audit.json`, which binds that entire output file
  and the weighted supplement and records eighteen earlier replays;
* `classification_all/manifest.json`, which additionally binds the
  original `model.py`, canonical `reverse_problem_v2/core.py`, and input
  classification file used by the local audit.

All recorded source hashes in both manifests still match the current
frozen sources. This authenticates the recorded subset, not a complete
dependency or runtime environment. The local generator wildcard-imports
`lisa_failure_probe`, whose hash is absent from its historical manifest.
The imported model and RG source have recorded classification-manifest
hashes; the helper's new v26 hash is not a retroactive execution attestation.
The local audit's input SHA matches the actual classified
archive. The selected center equals its classified truth metadata; no
truth is regenerated and no observation is constructed.

The generation source explicitly computes an outward matrix E bounding

    |C J_scaled-I| <= E,                                (1)

where J is the original eighteen-coordinate interval Jacobian and C is
an arbitrary floating left-inverse proposal. Its numerical pseudoinverse
does not itself need to be rigorous. The outward evaluation of(1) is the
proof step; the saved E matrix is not merely a floating SVD/rank label.
The source also attempts a nonzero box with the same C and stores its
outward contraction bound. All eighteen coordinate radii are positive.

The code uses all400 scalar rows, with an all-true200-sample mask. It does
not subsample a shorter prefix or recalibrate a shorter record's clock.
The coordinate order, source distance6, plate thickness3, full native
geometry/source box and ordered three-prism model are unchanged.

## 3. A concrete saved seven-degree interior certificate

Case386047, line8963 of the bound JSONL, has stored wedge centers
approximately(5.52194,5.94471,-6.73007) degrees. Its saved normalized box
radius is the stored binary value of1e-12, with native wedge radii the
stored values3.6e-11 degrees. Exact rational comparisons of the stored
binary values prove the entire box is strictly inside every native prior
and inside the smaller wedge cube(-7,7)^3. The angular comparisons include
all phase and beam bounds. Glass bounds use the original stored-binary
1.3 and1.8 endpoints, not substituted exact-decimal endpoints.

The saved18-by-18 nonnegative point-defect matrix has exact rational
maximum row sum

    6474699984411139729 / 19342813113834066795298816 <1. (2)

This exact scalar check uses the JSON numbers interpreted as their
original binary64 values. The saved outward point bound is approximately
3.347342e-7 and dominates(2). The saved nonzero-box bound is approximately
0.00111530976<1. Its saved positive physical margin lower bounds exceed
0.773,0.926,0.981 for the stated TIR, forward and grazing tests.
The preconditioner SHA is
`4567d4e9308d6d6c9dfea4b2d364962675d184c91259e8395e668afec0ace391`.

There are619 ordinary saved boxes with wedges strictly inside seven
degrees and exact point E-row sums below one. This is a metadata inventory,
not a new certificate campaign. The chosen case is not one of the eighteen
separately replayed cases in the old audit. No separate replay is claimed
for it here; its evidence is the authenticated original generation.

The source interpretation of(1), not the scalar inequality(2) alone,
links the saved numbers to the optical Jacobian. In particular, arbitrarily
writing down a small matrix E would not prove anything about optics.

## 4. The trusted computation boundary

The archived proof is conditional on the explicitly documented `ivx`
assumptions A-fp, A-libm and A-blas: binary64 primitive rounding, specified
deterministic trigonometric error envelopes and matrix-product error
bounds. These are validated-numerics assumptions, not statistical/Fisher
heuristics and not a machine-checked proof of the system libm.

The archived source-authenticated execution is also trusted to have run
the bound-generating source on its recorded input and to have saved the
reported E and box bound. Hashes detect later changes; they do not prove
execution history or the correctness of an arbitrary output from first
principles. The saved record retains C's hash, not C itself, and does
not retain Jm,Jr or the explicit-box defect matrix. Therefore this v26
inspection does NOT independently rederive the optical enclosure or
supply a self-contained replayable certificate. That would require a
separately authorized reconstruction, or a retained complete certificate
containing those arrays and its arithmetic validation. Neither is done.

Under the archive's established certificate contract, (1)-(2) prove an
injective derivative and the box bound proves local injectivity for the
archived exact mathematical forward model. If that trusted computation
dependency is not accepted, the full18 nonidentity premise remains
conditional. The report preserves this distinction explicitly.

## 5. The two clocks must remain distinct

The certified source calls

    np.arange(0,time_limit,time_limit/n_points)[:n_points]

with T=10 and n_points=200, then inserts those stored binary timestamps
as exact constants with zero interval radius. This is the canonical
stored-time contract of that run. Its generated timestamp array itself
was not retained in the local record, so replay additionally depends on
the trusted same-runtime clock construction. Python3.12.14 and NumPy2.3.5
are recorded only by the predecessor classification manifest (1600
samples, T80). The local200 manifest records no runtime versions; the
predecessor metadata does not attest the local run's environment. No
array is reconstructed or compared here.

The exact mathematical reduced graph in the later algebraic work instead
declares t_k=k/20. Small numerical differences do not establish equality
of the two maps or a rigorous rank transfer. A single constant speed
rescaling would transfer a genuinely uniform alternative clock, but the
stored rounded array is not asserted to be exactly uniform in real
arithmetic. A perturbation argument would need an authenticated derivative
margin and the relevant clock-sensitive matrix bounds; the saved E and
one hash alone do not supply those bounds. Existing representation slop
is not silently repurposed as a clock-error certificate.

Thus, accepting the archived certificate contract, the exact mathematical
map at the SAME stored200 timestamps has a full18 rank witness in the
seven-degree interior. The exact k/20 map still needs its own witness or
a proved transfer. This note changes neither frozen clock convention.

## 6. Precisely scoped analytic consequence

Use the original ordered physical coordinates, not sorted absolute speeds.
Let U be the open native box with wedges restricted to(-7,7)^3 and all
remaining fifteen coordinates in their original open intervals.
Equivalently there are eighteen coordinates total: three speeds, three
wedges, three phases, three glasses, distance,gap,two beam angles,two
source positions. This product is connected. The uniform seven-degree
branch theorem supplies strictly positive original roots and denominators
for every point of U and every time, including the fixed archived times.
The exact sampled map is real analytic there; no floating guard or sorting
operation is included in that mathematical map.

For the archived clock define D(theta)=det(J(theta)^T J(theta)). It is
real analytic, nonnegative and nonzero at the archived interior witness
under Section4's contract. The established analytic zero-set theorem
then makes its rank-deficient set closed relative to U, of empty interior
and measure zero. The rank18 set is open and dense; the inverse function
theorem applied to a nonzero18-row minor proves local injectivity there.
The particular nonzero minor need not be computed to establish existence.

This is generic LOCAL identifiability for that same clock, under a trusted
archived computation. It is not global uniqueness, a uniform singular
value floor, a finite-noise inverse diameter, a 5-7-degree initialization
radius, useful recovery cost, or an identification of every allowed
system. Native zero-wedge ambiguities remain on exceptional sets. A
regular point can share its record with distant regular or singular
points; local rank does not exclude such explanations.

For the ideal k/20 map the identical implication holds, but the full18
nonidentity witness remains an explicit premise in this artifact.

## 7. Exact projected14 criterion using the actual affine columns

For either fixed clock, write the original decomposition

    F(q,z)=beta(q)+A(q)z,
    q=(N[3],ax[3],ay[3],n[3],beam_angles[2]),
    z=(d,g,p_x,p_y).

Here q has fourteen coordinates and z four. At a candidate let

    B=D_q beta + sum_j z_j D_q A_j,
    J=[B,A], G=A^T W A, H=B^T W A, Q=B^T W B,            (3)

where W has the original positive axis weights on the original scalar
rows. Both axis weights must be positive for this full18 rank test; with
both positive, row scaling by W^(1/2) does not change rank. If G is positive definite, exact
block square completion gives

    R=Q-H G^(-1) H^T >=0,
    rank(J)=4+rank(R).                                  (4)

This is the Gram of the fourteen nonlinear derivatives projected off the
FOUR ACTUAL source/geometry columns. It is not a derivative of a guessed
profile minimizer, a glass-independent source projection, or a subtraction
of parameter counts. The derivatives of A in B retain the common unknown
affine values z and all cross-row hardware correlations.

Without division define

    Rtilde=det(G)*Q-H adj(G) H^T.

Then, on G>0,

    Rtilde=det(G)*R,
    det(J^T W J)=det(Rtilde)/det(G)^13.                  (5)

Consequently full18 rank is equivalent to G>0 and Rtilde positive
definite, or to G>0 and det(Rtilde)>0 since Rtilde is PSD. If rank(A)<4,
rank(J)<=14+rank(A)<18; source/geometry rank failure cannot be ignored.

The v25 phase-free return result supplies a nonempty open ideal-clock
region with G>0. It does not prove Rtilde>0 anywhere there. For example
the unrelated family beta(q)=A0 L q with fixed full-rank A0 has B=A0 L,
so its projected matrix vanishes identically despite full affine rank.
The remaining exact k/20 full18 witness can be targeted through(5),
retaining singular branches and source dependence. This is a matrix
criterion and missing obligation, not a new optical computation.
