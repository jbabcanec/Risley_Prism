> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GENERIC_AFFINE_RANK_INDEPENDENT_AUDIT_V26_2026_09_27.md)

# Independent review of generic affine identification

September 27, 2026. This review uses free symbolic identities, scalar clock
arithmetic, unrelated polynomial counterexamples and read-only provenance.
It neither imports an optical evaluator nor instantiates observations.

The v26 affine theorem is sound with its stated qualifications. The new
conclusion is conditional identification of distance, gap and two source
positions for every fixed native hardware setting with at least two nonzero
wedges, for almost every speed triple. The fourteen nonlinear parameters
remain unknown in the original inverse problem.

The independent derivation starts with three successive affine transfers,
extracts distance/gap/source coefficients, and only then substitutes flat
prisms. For active positions i<j it obtains U=W_j/M_i and
V=(i-1)t0+(j-i)W_i+(3-j)U. The unit-determinant shear
R_g=V-(3-j)U removes late-face dependence. A late change at fixed early
face gives a nonzero U edge and zero R_g edge. An early change gives a
nonzero R_g edge independent of the late face. The unrestricted U component
of that second edge does not enter the determinant.

The frozen W_s>1/5, M<11/8 and K>3/8 inequalities apply to the entire
seven-degree effective-face cube. They give the raw minor coefficient
81(j-i)/140800 times the two effective-face changes. Four endpoint gains
must be retained even when edges share an endpoint. Paired-axis clock
identities supply the factor sqrt(3) times the two nonzero wedge amplitudes.
The useful axes may differ; the fixed Gram includes both axes and all four
choices. The three-active case uses the independently audited v25 result.

The same sample set {0,6,12} therefore has a nonzero determinant somewhere
in the open speed cube for every admitted fixed non-speed setting with at
least two active wedges. This separate witness in every fiber is essential:
joint analytic nonidentity alone would not prove the stronger quantifier.
The actual positive-root mathematical coefficients are analytic on the
connected seven-degree rectangle. Mityagin's Proposition 0 and its complete
two-claim proof were read from the retained primary text. Nonidentity on a
connected open set makes the zero set null with empty interior; continuity
makes the nonzero set open. These statements do not concern the literal
piecewise floating implementation or change the exact k/20 clock contract.

The low-active classification has explicit upper and lower rank arguments.
All-flat rows have rank two because of the two source columns. With one
active wedge, one shared null vector bounds rank by three. A nonzero
normalized within-axis edge produces an explicit three-column minor. A
nonzero native active speed cannot be an integer turn at lag one, so a
paired-axis face change exists; monotonic W gives that edge. Stationary
active wedges give rank two. Sparse rows can alias, so the exact rank-three
statement properly concerns all 200 samples, not just the six selected rows.

The countermodels in the audit check why this cannot establish full18
identification, a uniform conditioning bound, global uniqueness from local
rank, or genericity on every lower-dimensional boundary stratum. The
conditional noise inequality uses the original two RMS error balls and the
full matrix's singular value; it is not a statistical guarantee.

No correctness change was needed in the author theorem. The audit report
binds the author result, independent script, frozen witness and primary
research artifacts. Its control count measures algebra and provenance
checks, not recovered optical cases or a machine-checked analytic theorem.
