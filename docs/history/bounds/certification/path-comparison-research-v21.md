> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PATH_COMPARISON_RESEARCH_V21_2026_09_27.md)

# Primary comparison research for v21

The useful primary source is I. Bihari, “A generalization of a lemma of
Bellman and its application to uniqueness problems of differential
equations,” *Acta Mathematica Academiae Scientiarum Hungaricae* **7**
(1956), 81–94, DOI [10.1007/BF02022967](https://doi.org/10.1007/BF02022967).
The Hungarian Academy's [journal archive](https://real-j.mtak.hu/7434/)
provides the [original volume](https://real-j.mtak.hu/7434/1/ActaMathHung_07.pdf).
Crossref metadata independently verifies the citation. The publisher's
subscription preview was not used as a theorem source.

The retained excerpt contains printed pages 81–94, corresponding to volume
PDF pages 83–96. The introduction on page 81 and section 3 on pages 83–85
were read; the displayed theorem and proof on pages 83–84 were also checked
against rendered page images because the extracted mathematical text is
imperfect. The rest of the article was retained, not claimed read. The
source index records the exact files, acquisition ranges and hashes. PDF
metadata required many ranges from the volume; only the article excerpt
was saved, and no full-volume digest is claimed.

## What the primary theorem supplies

Section 3 assumes a nonnegative, nondecreasing continuous function
\(\omega\) on the nonnegative half-line. For the stated continuous
functions and constants, the integral inequality

\[
Y(x)\le k+M\int_a^x F(t)\omega(Y(t))\,dt
\]

implies

\[
Y(x)\le\Omega^{-1}\left(\Omega(k)+M\int_a^xF(t)\,dt\right),
\qquad \Omega(u)=\int_{u_0}^u\frac{dt}{\omega(t)}.
\]

The primary text explicitly restricts the conclusion to the interval where
the argument belongs to the inverse's domain. Its proof bounds the
derivative of \(\Omega(V)\), where \(V\) is the right side of the integral
inequality. The end of section 3 relaxes positivity of the continuous
coefficient by a limiting argument. For the application below we use
\(\omega(u)=a u+b\) with \(b>0\), so the reciprocal and inverse have no
zero-denominator ambiguity on \(u\ge0\). Degenerate coefficients are
handled by a separate direct proof or a limit, not by silently dividing
by zero.

For an admitted optical comparison path satisfying
\(|f'|\le a|f|+b\), applying this principle to the nonnegative magnitude
gives the usual one-sided growth estimate. It does not by itself prove
the sharper signed, symmetric endpoint inequality in
`OUTPUT_CONDITIONED_ROW_TRANSPORT_V21_2026_09_27.md`. That note proves its
inequality directly using
\(\Psi(z)=\int_0^z (a|v|+b)^{-1}\,dv\) and
\(|(\Psi\circ f)'|\le1\). The function \(a|z|+b\) is not nondecreasing
on the entire real line; Bihari's half-line hypothesis must not be applied
to signed \(f\) without this distinction.

## Concrete consequence and remaining premise

This research supports retaining an output-dependent derivative bound
through integration instead of substituting a worst-case position first.
The v21 implementation already does this and obtains endpoint row
inequalities without assuming that the interior output remains within the
endpoint output band. Its exact primary obligations remain the proved
path-admission condition and derivative coefficients throughout that same
path. Neither Bihari's theorem nor the scalar metric establishes those
optical hypotheses, a whole-prior nonlinear exclusion, or a new inverse.

One possible further sharpening is precise and limited: when independently
proved endpoint signs differ, retain the necessary product inequality

\[
(1+a|f_0|/b)(1+a|f_1|/b)\le e^a
\]

before relaxing it to a linear endpoint bound. The nonnegative product
term discarded by the linear bound can matter. This would require a
certified product enclosure over the same candidate cell and the same
original noise set; a new noise allowance per comparison would be invalid.
This is a proposed extension, not an implemented optical certificate.

All research acquisition and audit work used no optical observations,
states, physical rotor evaluations, numerical optical expressions or
forward/inverse trials. The present range statements remain distinct:
transmission on the full native \(\pm7^\circ\) wedge cube is proved; a
five-unknown inverse on that cube is proved under supplied thirteen
coordinates and the stated finite rotor sign coverage; blind full18
recovery remains open. The v21 local fifteen-degree comparison does not
replace those hypotheses or claim an initialization tolerance.
