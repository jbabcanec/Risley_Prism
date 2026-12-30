# Unequal known prism thicknesses

**December 25, 2026 · Unreviewed research ideas · Outside the paper.** Only the rational calculations below were run. There was no Lean rebuild, proof of the proposed extension, new ray trace or solver run. The existing [timing results](../finite_2026_12_24/README.md) use fixed equal thicknesses. This note records what would have to be justified to go further.

## Setup and identifiability

Take three ordered prisms, flat entrance first, with known positive axial vertex thicknesses $h_j$, equal gaps $g$ and screen distance $d$ measured from the preceding exit vertex. For a beam of slope $s_0$ specified $L$ upstream, the first entrance point is $p_0=b_L+Ls_0$. A reference-plane change preserves the physical prior only when the offset bounds are transported too. For common known thickness $h$, the substitution

$$
(g^\ast,d^\ast,F^\ast)=(3/h)(g,d,F),\qquad b^\ast=(3/h)(p_0-2hs_0)
$$

gives the reference geometry in numerical length units with thickness 3 and reference distance 6. Apply the [reference bounds](../alignment_2026_12_24/TableTwo.lean) to these starred coordinates. One length scale cannot equalize unequal thicknesses.

With $r=q/H$ the internal slope, $u$ the exit slope, $v$ the emergent slope and $\ell=g,g,d$ in turn, the stage equations are

$$
x=(I-ru^\top)^{-1}(p+h_jr),\qquad y=(I-vu^\top)x+\ell v .
$$

Require the original forward and transmission tests, with axial travel $h_j+u\cdot x>0$ and $\ell-u\cdot x>0$. If $h_1$ is independently unknown, replacing it by $h_1+\Delta$ and $p_0$ by $p_0-\Delta r_1$ preserves $x$ and every subsequent stage. Here $r_1$ is constant across exposures. At interior settings small changes preserve strict travel for a finite schedule. This ambiguity does not settle the separate case of one unknown shared thickness.

## Candidate route for known unequal thicknesses

Use the [rank calculation](../passive_uniqueness_2026_12_13/rank_bridge.md) and [nine-time fold calculation](../passive_uniqueness_2026_12_13/fold.md) with

$$
L_j=d+(3-j)g+\sum_{i>j} h_i/n_i,\qquad B_0=L+2g+d+\sum_i h_i/n_i .
$$

The ordered quadratic coefficients to check are $c_{jj}=1/((n_j-1)L_j^2)$ and $c_{ij}=1/(L_i n_j L_j)$ for $i< j$. The derivative of $h_i/n_i$ is $-h_i/n_i^2$. Evaluate the rational coefficient matrices at $h_i=0$ **only as a limit**. A zero-thickness flat ray fails the strict glass test.

* At $n=(4/3,7/5,3/2)$, $g=6$, $d=100$, horizontal offset $(1,0)$ and the rank script's phases and advances, the ordinary and augmented minors reduce to 638 and 498 modulo 1009.
* For the fold use $\lambda=(1,5,25)$, $A_j=(1,j/10)$, and replace $A_3$ by $\delta A_3$. Write $e=(u,0)$ for the scaled launch variation. At $\delta=1$ the limiting Jacobian determinant is $70u^2+356u+729$ modulo 1009. Its roots are 741 and 753, with the script's adjugate and second derivative pairing equal to 443 and 968. This gives a nonzero resultant at this witness. The first attempted prime 1019 gave no roots in the prime field, so the split-root check used 1009.
* A possible way to obtain **real** folds inside other open hardware ranges is to write $p=a(\delta)u^2+b(\delta)u+c(\delta)$. Divide the third speed column by $\delta$. At $\delta=0$ the seven hardware and launch columns then factor through $c_{11},c_{12},c_{22}$ and the two parallel vectors $e/(n_1L_1),e/(n_2L_2)$. This suggests rank at most six, at most five when $u=0$. Including the removed factor would give $a,b=O(\delta^2)$ and $c=O(\delta^3)$. The coefficients of $\delta^2$ in $a,b$ at the limiting witness reduce to 576 and 280 modulo 1009. If the divisibilities hold generally and the second coefficient stays nonzero, the leading discriminant is positive for small positive $\delta$.

For any fixed positive triple consider $h_i/R$ as $R$ grows, with $g/R=6$ and $d/R=100$. In the limiting fold map the hardware coefficients scale as $R^{-2}$ and the launch coefficients as $R^{-1}$, so scale $e$ by $R^{-1}$ and the linear residual coordinates by $R^{-2}$. The proposed argument is to exhibit nonvanishing at large finite $R$, then use rationality in $(n,g,d,\delta)$ to avoid the zero sets inside an open box. Transporting a nonzero resultant alone does not guarantee real roots. That is the purpose of the small $\delta$ step.

**Open checks.** Re-derive the Taylor coefficients, rank losses and lift to strict physical folds at the new thicknesses. Check the rescaling of all cofactors, the simultaneous choice of parameters inside the physical prior and the connectedness argument. In optical rigidity the spatial difference now contains $h_j(\sigma_j-1)r_j$. The field involutions must fix each $h_j$ and each must be nonzero for cancellation. The [existing proof](../passive_uniqueness_2026_12_13/lean/SpatialRecovery.lean) uses the numeral 3. Revisit singular competitors and timing before claiming any new sample count.

## Reproducing the arithmetic

From the Wedge root run the following with Python 3.10 or later, using `python -B -` and the code on standard input. The substitutions affect only in-memory copies of the two existing scripts. The coefficient check evaluates at eight values since the predicted maximum degree in $\delta$ is seven, from the speed column, the three quadratic terms involving rotor 3 and the two launch terms. The eight evaluations themselves do not prove this degree bound.

```python
from pathlib import Path
import sys

base = Path("research/full18/passive_uniqueness_2026_12_13")
sys.path.insert(0, str(base))
def load(name, edits):
    s = (base / (name + ".py")).read_text(encoding="utf-8")
    for old, new in edits:
        assert s.count(old) == 1
        s = s.replace(old, new)
    ns = {"__name__": "local_calculation"}
    exec(s, ns)
    return ns

p = 1009
rank = load("check_rank_bridge", [
    ("3/indices[a]", "0/indices[a]"), ("3/n for n", "0/n for n")])
M, det = rank["matrix"](), rank["determinant_mod"]
print(det([r[:15] + r[22:25] for r in M[:18]], p), det(M[:33], p))

fold = load("check_fold", [
    ("3/x for x", "0/x for x"),
    ("a-b*t for", "(a-b*t)*(delta if t==Q(3,10) else 1) for"),
    ("b+a*t for", "(b+a*t)*(delta if t==Q(3,10) else 1) for")])
fold["PRIME"] = p
coeffs = ([576,383,176,505,192,256], [280,987,214,837,127,938],
          [0,100,204,862,323,249])
for k in range(8):
    fold["delta"] = k
    rows = fold["rows"]()
    z, plus, minus = [det(fold["jacobian"](rows, t), p) for t in (0,1,-1)]
    a, b = ((plus+minus)*505-z)%p, ((plus-minus)*505)%p
    assert [a,b,z] == [sum(x*k**i for i,x in enumerate(c,2))%p for c in coeffs]
    if k == 1:
        print(a,b,z)
        print([(u,fold["transverse"](rows,u)) for u in range(p)
               if (a*u*u+b*u+z)%p == 0])
```
