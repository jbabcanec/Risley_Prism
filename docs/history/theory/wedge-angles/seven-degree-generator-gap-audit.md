> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_GENERATOR_GAP_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the generator gap and conditional catalog

September 27, 2026. Mathematical/source review of
SEVEN_DEGREE_GENERATOR_GAP and finite_generator_catalog, with separate exact
generic controls. No optical values, coefficients, observations, spectra,
derivatives or numerical expressions were evaluated.

**Verdict: no substantive defect found.** The linear subtraction gives the
stated stronger gap and the catalog kernel implements its conditional
selection/pruning theorem. Optical catalog completeness and separation are
external unverified premises, as the result explicitly reports.

The Fourier normalization is consistent. Each scalar e_j exponential
coefficient is A_j times the mean of the positive j-derivative times
sin(gamma_j)^2, hence contains the factor1/2. The X coefficient and the
phase-shifted Y coefficient add in the complex positive-index generator.
Subtracting m*s_j from both axis maps removes exactly m*A_j*exp(i*gamma_j),
so only e_j changes. In particular -e_j is unchanged, and negative A_j
does not exchange the two labels. The residual first coefficients have
sign(A_j), allowing zero, so their combined magnitude is the original
generator magnitude minus m*|A_j|. Only nonnegative residual j-derivatives
are required. Initial phases multiply each temporal coefficient by a
unit-modulus factor; they do not affect this magnitude proof. Signed speed
is still the frequency of the positive lattice index e_j.

The ratio step uses the UPPER bound |zeta_ej|<=d*U_j*|A_j| in the correct
direction: m*|A_j| is at least [3/(400*U_j)]*|zeta_ej|. Its minimum is
3/22400. The relative gap does not establish an absolute noise allowance
as a wedge tends to zero, and does not identify a zero-wedge rotor.

For bounded lattice pruning, both the catalog's true label and an integer
combination of selected generator labels lie in the COMPLETE order-K
ball. Their estimated circular discrepancy differs by at most
(K+1)*epsilon. A true match is removed; a false match remains when
delta>2*(K+1)*epsilon. This is why separation between detected peaks alone
is insufficient. The independent control includes a hidden zero-coefficient
label that aliases a detected generator while all detected peaks are
separated. It is a counterexample to that weaker premise, not a valid
input to the theorem.

After exact pruning, every remaining nongenerator involves an unselected
generator still present in the catalog. Its magnitude cannot exceed
(1-lambda)*Umax. Thus the strict lower-interval test cannot mislabel it.
Tied generator magnitudes are harmless. For symmetric magnitude intervals
around estimates with error at most e, the worst guaranteed lower and
upper bounds are M-2e and M+2e, yielding exactly
lambda*M>(4-2lambda)*e. A failed strict margin or resource cap remains
unresolved. Completion identifies three unordered signed generators only
under the supplied premises; it gives neither physical prism order nor
phase estimates.

Source inspection confirms that the kernel normalizes exact rational
inputs, rejects Boolean numeric aliases, uses circular distances, bounds
all enumerated integer coefficients by their l1 sum, and binds the caller
catalog and scalar settings during replay. Typed digests prevent a forged
Boolean/integer certificate field from exploiting Python equality. Generic
results retain source_binding_verified=False and do not claim optical
recovery. The kernel cannot establish its own physical catalog provenance;
successful replay is a conditional mathematical certificate only.

Independent controls use six monotone polynomial pairs with unequal X/Y
responses and both wedge signs; a complete25-mode rational lattice with
wrapped frequency representatives and bounded errors; an independent
label-based pruning oracle; strict/cap boundaries; and changed input/proof
fields. The report binds author note, module, script and report, alongside
this independent note/control. No frozen file was changed.
