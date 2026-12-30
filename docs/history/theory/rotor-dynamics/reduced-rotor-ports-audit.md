> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/REDUCED_ROTOR_PORTS_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of reduced-graph rotor ports and local feedback

The adapter `risley_lattice/reduced_rotor_ports.py` is sound as a necessary
outer projection of the recognized reduced graph and as a source of local
necessary linear cuts. The independent symbolic control passes 125 checks.
No optical forward call, screen record, physical parameter vector, sampled
rotor trajectory, or inverse solve was constructed or evaluated in this audit.

The audited adapter SHA-256 is
`aa431698344f329e117a3553343fe0b5398455796a8efe284f179f72b49ff9c4`.
The report records source hashes for the adapter, reduced graph, generic cell
kernel, and independent control:

- `experiments/reduced_rotor_ports_independent_audit_2026_09_27.py`
- `experiments/results/constructive_turbo_2026_09_27/reduced_rotor_ports_independent_audit.json`

## Exact representation and outer bounds

For physical prism index `i`, the graph uses

\[
a_i=\tan\alpha_i,\quad p_i=\tan(\phi_i/2),\quad
h_i=\tan(\pi\Delta t N_i),\qquad\Delta t=1/20.
\]

The initial rotor is
\(z_0=a_i(1-p_i^2,2p_i)/(1+p_i^2)\), and the step is
\(R(\omega_i)\), with \(\omega_i=2\arctan h_i\). Thus
\((U_{i,k},W_{i,k})=R(k\omega_i)z_0\). These are tangent-wedge
coordinates, of squared radius \(a_i^2\), rather than the normalized exit
normal. The corresponding transverse sine normal divides them by
\(\sqrt{1+a_i^2}\). The adapter uses this scale consistently.

The audited equations bind the initial positive phase, Cayley step, every
recurrence, and every norm identity. The generic row pullback is
\(R(-k\omega_i)(c,s)\), which has the correct sign for testing
\(cU_{i,k}+sW_{i,k}\).

Independent 160-bit dyadic trigonometric intervals certify the stock graph's
rational outer caps: \(|h_i|\le2/3\), \(|a_i|\le1/3\),
\(|p_i|\le1/6\), and beam tangents of magnitude at most \(1/2\).
These cover the native angular endpoints; they are outer enclosures, not
exact transformed endpoint identities. The reduced builder's glass bounds
are exactly `Fraction(float(LO[j]))` and `Fraction(float(HI[j]))`, for
`j=9,10,11`. They are native stored-binary bounds, not exact decimal 13/10 and
9/5. The adapter now checks both these bounds and their declared prior
kind, sign and value. The prior-metadata gap found during review is closed.

The radius bound is
\(r^2=\min\{\overline{a_i^2},\max(\underline a_i^2,\overline a_i^2)\}\).
Since \(|p_i|<1\), the initial cosine is positive and
\(t(p)=2p/(1-p^2)\) is increasing. With \(t_-\le t(p_i)\le t_+\),
branch \(\varepsilon\in\{-1,1\}\) retains exactly the necessary rows

\[
\varepsilon(-t_+,1)\cdot z_0\le0,\qquad
\varepsilon(t_-,-1)\cdot z_0\le0,\qquad
(-\varepsilon,0)\cdot z_0\le0.
\]

The last row retains the intended sign even when the phase interval has zero
width. Any amplitude interval containing zero keeps both branches. Zero
amplitude is valid in both. All three physical-order indices were independently
checked; the adapter does not reorder prisms.

## Necessary feedback inequality and its scope

For nonnegative row multipliers \(\lambda_j\), let
\(v(h)=\sum_j\lambda_jR(-k_j\omega(h))(c_j,s_j)\).
The generic kernel certifies \(\|v(h)\|^2\le B\) over the whole supplied
speed interval and returns a rational \(\gamma\ge r\sqrt B\). The rows imply

\[
\sum_j\lambda_j b_j\ \ge\ v(h)\cdot z_0\ \ge\ -\gamma.
\]

For rectangle rows, the adapter substitutes exact graph RHS functions
\(+U,-U,+W,-W\), respectively. Their corresponding inequalities are
equalities, following the rotor recurrence. Sector and sign rows have RHS
zero. Consequently the returned graph inequality is exactly
\(\sum_j\lambda_jb_j+\gamma\ge0\).

A positive multiplier on any of the first three rows makes this reasoning
branch-dependent. The application guard requires the target amplitude box
to have the matching weak sign. It allows amplitude zero. Rectangle-only
cuts require no amplitude sign, and zero sector multipliers do not impose
one. The guard also requires containment in the entire original source cell,
including phase, radius, and every other graph coordinate. It reconstructs
the cut from the original cell and multipliers after checking the recognized
graph names, identities, sample count and time step. It does not trust the
reported polynomial or reported numerical proof fields. A caller must discard
the attached cut if its target cell is later broadened.

Independent exact controls include a same-sample `+U,+W` combination with
normal squared norm 2, and a sign-row/rectangle combination whose normals
cancel exactly to produce `U>=0` or `-U>=0`. They check both accepted and
rejected sign scopes, zero amplitude, and rejection of broadened speed,
amplitude, phase, squared amplitude and affine source intervals. Corrupted
graph identities and changed variable order are rejected; forged reported
cut/proof fields are ignored and safely reconstructed.

## Limits of this audit

The adapter does not prove that an externally supplied narrower cell encloses
all compatible graph points. That remains the contractor/caller's obligation.
It preserves the original graph constraints as obligations; the rotor rows
and cuts do not replace the optical, observation, transmission, or branch
constraints. Feasibility of the relaxed rotor problem is unresolved for the
physical inverse problem. The stock broad root cell remains unresolved.

This audit establishes the algebra and scope of this adapter and feedback
mechanism. It does not reprove full optical equivalence of the reduced graph,
close the full18 inverse problem, or prove a finite root-cell exclusion cover.
