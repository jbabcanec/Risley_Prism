import Mathlib.Analysis.Complex.Basic
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
Algebraic obstructions on common-rotation planes in the coupled Snell problem.
These results start from the candidate limits in the written continuation arguments.
They do not assume or certify physical realizability of an auxiliary complex ray.
-/
namespace PhaseScan
open Set
noncomputable section

/-- The squared radius on the centered axial sheet cannot have the same
nonnegative value on both glass signs.  The disjunctions include both possible
orderings of the two scales, even if the ordering were allowed to change. -/
theorem resonance_axial_exclusion {u v d r : ℝ}
    (hv : 0 < v) (hvu : v < u) (hvd : v < d) (hr : 0 ≤ r)
    (hp : r = -(6 + u + d) * (d - v) ∨ r = v^2 - d^2 ∨ r = (6 + u)^2 - d^2)
    (hm : r = (u - d) * (6 + v + d) ∨ r = u^2 - d^2 ∨ r = (6 + v)^2 - d^2) :
    False := by
  have hu := hv.trans hvu
  have hd := hv.trans hvd
  rcases hp with hp | hp | hp
  · exact (not_lt_of_ge hr) (hp.trans_lt (mul_neg_of_neg_of_pos
      (neg_neg_of_pos (by positivity)) (sub_pos.mpr hvd)))
  · nlinarith [sq_lt_sq' (by linarith : -d < v) hvd]
  rcases hm with hm | hm | hm
  · by_cases h : u < d
    · exact (not_lt_of_ge hr) (hm.trans_lt (mul_neg_of_neg_of_pos
        (sub_neg.mpr h) (by positivity)))
    · nlinarith [mul_nonneg (sub_nonneg.mpr (le_of_not_gt h)) (sub_nonneg.mpr hvu.le)]
  · nlinarith
  · nlinarith [sq_lt_sq' (by linarith : -(6 + u) < 6 + v) (by linarith : 6 + v < 6 + u)]

/-- Raw candidate products for a given glass sign, allowing either relative
ordering.  The free middle case also has these products. -/
def resonanceSheet (M N d σ r : ℝ) : Prop :=
  r = -(M + σ * (3 + d)) * (N + σ * (3 + d)) ∨
  r = (3 + σ * N)^2 - d^2 ∨ r = (3 + σ * M)^2 - d^2

/-- Bounds from the optical prior and the second glass equation suffice.
No independent hypothesis about the sizes of the auxiliary lengths is needed. -/
theorem resonance_axial_sheets {z h n G d r : ℝ}
    (hz : 971/1000 ≤ z) (hh : 0 < h) (hn : 1 < n) (hn' : n ≤ 155/100)
    (he : h^2 = z^2 + n^2 - 1) (hg : 0 < G) (hg' : G ≤ 15) (hd : 20 ≤ d)
    (hr : 0 ≤ r)
    (hp : resonanceSheet (3 + G + h*G/z) (G - 3 - h*G/z) d 1 r)
    (hm : resonanceSheet (3 + G + h*G/z) (G - 3 - h*G/z) d (-1) r) :
    False := by
  have hz' : 0 < z := by linarith
  have hl : z < h := by nlinarith
  have hu : h < 158/100*z := by
    have hz2 : (971/1000 : ℝ)^2 ≤ z^2 := by nlinarith
    nlinarith [sq_nonneg (h - 158/100*z)]
  have hv : 0 < h*G/z - G := sub_pos.mpr ((lt_div_iff₀ hz').mpr (by nlinarith))
  have hv' : h*G/z - G < d := by
    have hq : h*G/z < 158/100*G := (div_lt_iff₀ hz').mpr (by nlinarith)
    linarith
  apply resonance_axial_exclusion (u := G + h*G/z) hv (by linarith) hv' hr
  · rcases hp with e | e | e
    · left; rw [e]; ring
    · right; left; rw [e]; ring
    · right; right; rw [e]; ring
  · rcases hm with e | e | e
    · left; rw [e]; ring
    · right; right; rw [e]; ring
    · right; left; rw [e]; ring

open Polynomial in
private theorem monic_fiber (a b y : ℂ) : {x : ℂ | x^2 + a*x + b = y}.Finite := by
  let p : Polynomial ℂ := X^2 + C a * X + C (b - y)
  have hc : p.coeff 2 = 1 := by
    simp [p, coeff_X_pow]
  have hn : p ≠ 0 := by
    intro h
    simp [h] at hc
  refine (finite_setOfPred_isRoot hn).subset ?_
  intro x hx
  change x^2 + a*x + b = y at hx
  change p.eval x = 0
  simp [p]
  rw [← hx]
  ring

/-- A finite set of product limits can be met by a fixed monic quadratic
only at finitely many values of the complex input. -/
theorem resonance_finite_preimage {S : Set ℂ} (hs : S.Finite) (a b : ℂ) :
    {x : ℂ | x^2 + a*x + b ∈ S}.Finite := by
  have h := hs.biUnion (t := fun y => {x : ℂ | x^2 + a*x + b = y})
    (fun y _ => monic_fiber a b y)
  exact h.subset fun x hx => mem_biUnion hx rfl

private theorem finite_square {S : Set ℂ} (hs : S.Finite) (a b : ℂ) :
    {x : ℂ | (x+a)^2-b^2 ∈ S}.Finite := by
  refine (resonance_finite_preimage hs (2*a) (a^2-b^2)).subset ?_
  intro x hx
  change x^2 + 2*a*x + (a^2-b^2) ∈ S
  rwa [show x^2 + 2*a*x + (a^2-b^2) = (x+a)^2-b^2 by ring]

/-- One choice of the incident parameter avoids all three candidate products,
for each sign, even when the list contains zero. This handles the large and small
third kicks in the distinct-rate case and excludes the small kick at a generic
first angle in the free-middle case. -/
theorem resonance_tilt_avoid {S K : Set ℂ} (hs : S.Finite) (hk : K.Infinite) (G d : ℂ) :
    ∃ x ∈ K, ∀ σ : ℂ, σ = 1 ∨ σ = -1 →
      -(3 + G + x + σ*(3+d)) * (G - 3 - x + σ*(3+d)) ∉ S ∧
      (3 + σ*(3 + G + x))^2 - d^2 ∉ S ∧
      (3 + σ*(G - 3 - x))^2 - d^2 ∉ S := by
  let bad (σ : ℂ) :=
    {x : ℂ | (x+3)^2-(G+σ*(3+d))^2 ∈ S} ∪
      {x : ℂ | (x+(3+G+3*σ))^2-d^2 ∈ S} ∪
        {x : ℂ | (x+(3-G-3*σ))^2-d^2 ∈ S}
  have hf (σ : ℂ) : (bad σ).Finite :=
    ((finite_square hs 3 (G+σ*(3+d))).union
      (finite_square hs (3+G+3*σ) d)).union (finite_square hs (3-G-3*σ) d)
  have h : ¬ K ⊆ bad 1 ∪ bad (-1) := fun he => hk (((hf 1).union (hf (-1))).subset he)
  obtain ⟨x,hx,hn⟩ := Set.not_subset.mp h
  refine ⟨x,hx,fun σ hσ => ?_⟩
  have he : x ∉ bad σ := by
    rcases hσ with rfl | rfl
    · exact fun ht => hn (Or.inl ht)
    · exact fun ht => hn (Or.inr ht)
  refine ⟨fun t => he (Or.inl (Or.inl ?_)), fun t => he (Or.inl (Or.inr ?_)),
    fun t => he (Or.inr ?_)⟩
  · change (x+3)^2-(G+σ*(3+d))^2 ∈ S
    rwa [show (x+3)^2-(G+σ*(3+d))^2 =
      -(3 + G + x + σ*(3+d)) * (G - 3 - x + σ*(3+d)) by ring]
  · change (x+(3+G+3*σ))^2-d^2 ∈ S
    rwa [show (x+(3+G+3*σ))^2 = (3 + σ*(3 + G + x))^2 by
      rcases hσ with rfl | rfl <;> ring]
  · change (x+(3-G-3*σ))^2-d^2 ∈ S
    rwa [show (x+(3-G-3*σ))^2 = (3 + σ*(G - 3 - x))^2 by
      rcases hσ with rfl | rfl <;> ring]

/-- The large third kick in the co-rotating downstream pair, in the basis
e,w of squares 1 and -1. Write ρ = σ - ν, a = (1-σν)T - 3 - Gν,
b = G + σT. The small kick gives x² - b². -/
def resonanceReflection (μ ρ a b x : ℂ) : ℂ :=
  let c := 2*(a-μ*x)/(μ^2-ρ^2)
  (x+μ*c)^2 - (b+ρ*c)^2

theorem resonance_reflection_monic {μ ρ : ℂ} (hj : μ^2-ρ^2 ≠ 0) (a b x : ℂ) :
    resonanceReflection μ ρ a b x =
      x^2 + (-4*μ*(a-b*ρ)/(μ^2-ρ^2))*x + (4*a*(a-b*ρ)/(μ^2-ρ^2) - b^2) := by
  unfold resonanceReflection
  dsimp only
  field_simp
  ring

theorem resonance_locked_tilt {S K : Set ℂ} (hs : S.Finite) (hk : K.Infinite)
    {μ ρ : ℂ} (hj : μ^2-ρ^2 ≠ 0) (a b : ℂ) :
    ∃ x ∈ K, x^2 - b^2 ∉ S ∧ resonanceReflection μ ρ a b x ∉ S := by
  have hl : {x : ℂ | resonanceReflection μ ρ a b x ∈ S}.Finite := by
    simp_rw [resonance_reflection_monic hj]
    exact resonance_finite_preimage hs _ _
  have hs' : {x : ℂ | x^2 - b^2 ∈ S}.Finite := by
    simpa using finite_square hs 0 b
  by_contra! h
  apply hk
  apply (hs'.union hl).subset
  intro x hx
  exact or_iff_not_imp_left.mpr (h x hx)

/-- In the exceptional incidence H=1, the possible shift λ satisfies the
quadratic below with β = (n₃²-1)/h₂². The imaginary parts of the two
quadratics rule out a nonreal shift, even at a repeated root. -/
theorem resonance_locked_exceptional {C B d μ β r : ℝ} {z : ℂ}
    (hd : B < d) (hμ : 0 < μ) (hm : 2*μ < C+B) (hb : 0 < β) (hr : 0 ≤ r)
    (he : (z - (μ:ℂ))^2 = (μ:ℂ)^2 * (1 - (β:ℂ)))
    (hp : (z - ((C+d:ℝ):ℂ)) * (z + ((d-B:ℝ):ℂ)) = (r:ℂ)) :
    False := by
  have hi := congrArg Complex.im he
  have hj := congrArg Complex.im hp
  have hx := congrArg Complex.re he
  have hy := congrArg Complex.re hp
  simp [pow_two] at hi hj hx hy
  have hz : z.im = 0 := by
    by_contra hn
    have ha : (C+B-2*μ)*z.im = 0 := by nlinarith
    exact (mul_ne_zero (sub_pos.mpr hm).ne' hn) ha
  rw [hz] at hx hy
  have hs : (z.re - μ)^2 < μ^2 := by nlinarith [mul_pos (sq_pos_of_pos hμ) hb]
  have h0 : 0 < z.re := by nlinarith
  have h1 : z.re < 2*μ := by nlinarith
  nlinarith [mul_neg_of_neg_of_pos (show z.re - (C+d) < 0 by linarith)
    (show 0 < z.re + (d-B) by linarith)]

/-- For a real slope ratio s>1 the factored product of the large kick
is strictly negative. This case requires no control over the final radical. -/
theorem resonance_locked_real {d B L s t : ℝ}
    (hB : 0 < B) (hd : B < d) (hL : 0 < L) (hs : 1 < s) (ht : 0 < t) :
    -(d-B-L/(1-s)) * (d+B+L*t/(1+t)) < 0 := by
  have hn : L/(1-s) < 0 := div_neg_of_pos_of_neg hL (sub_neg.mpr hs)
  have hd' := hB.trans hd
  exact mul_neg_of_neg_of_pos (neg_neg_of_pos (by linarith)) (by positivity)

open scoped ComplexConjugate

/-- Positive factor in the imaginary part after clearing both denominators. -/
def resonanceBracket (d B L α δ x : ℝ) : ℝ :=
  (d+B)*(1+α*δ) + (d-B)*(α+δ) + L*α*(δ-1) + (4*B+2*L)*α*x

private theorem bracket_positive {d B L α δ x y : ℝ}
    (hd : 20 ≤ d) (hb : 0 < B) (hb' : B < 9)
    (hl : 0 < L) (hl' : L ≤ 36)
    (ha : 0 < α) (ha' : α < 106/1000) (ht : δ < 106/1000)
    (he : α * (x^2 + y^2) = δ) :
    0 < resonanceBracket d B L α δ x := by
  have hδ : 0 ≤ δ := he ▸ mul_nonneg ha.le (by positivity)
  have hax : -(106/1000) < α*x := by
    have h1 : 0 ≤ α*((x+1)^2+y^2) := by positivity
    nlinarith
  have h1 : 20 < (d+B)*(1+α*δ) := by
    nlinarith [mul_nonneg (show 0 ≤ d+B by linarith) (mul_nonneg ha.le hδ)]
  have h2 := mul_pos (show 0 < d-B by linarith) (show 0 < α+δ by positivity)
  have h3 : -(36*(106/1000)) < L*α*(δ-1) := by
    nlinarith [mul_nonneg (mul_pos hl ha).le hδ]
  have h4 : -(108*(106/1000)) < (4*B+2*L)*α*x := by
    nlinarith [mul_lt_mul_of_pos_left hax (show 0 < 4*B+2*L by positivity)]
  unfold resonanceBracket
  linarith

/-- The numerator of the factored large-kick product. Its denominator
is (1-s)(1+t) with t=α·conj(s). -/
def resonanceNumerator (d B L : ℝ) (s t : ℂ) : ℂ :=
  -(((d-B:ℝ):ℂ)*(1-s) - (L:ℂ)) * (((d+B:ℝ):ℂ)*(1+t) + (L:ℂ)*t)

private theorem imaginary_identity (d B L α : ℝ) (s : ℂ) :
    let t := (α:ℂ)*conj s
    (resonanceNumerator d B L s t * conj ((1-s)*(1+t))).im =
      L*s.im*resonanceBracket d B L α (α*(s.re^2+s.im^2)) s.re := by
  simp only [resonanceNumerator, resonanceBracket, Complex.mul_im, Complex.mul_re,
    Complex.neg_re, Complex.neg_im, Complex.conj_re, Complex.conj_im,
    Complex.add_re, Complex.add_im, Complex.sub_re, Complex.sub_im,
    Complex.ofReal_re, Complex.ofReal_im, Complex.one_re, Complex.one_im]
  ring

/-- No real value, even a negative one, solves the denominator-cleared
product equation for a nonreal ratio. -/
theorem resonance_locked_nonreal {d B L α δ r : ℝ} {s : ℂ}
    (hd : 20 ≤ d) (hb : 0 < B) (hb' : B < 9) (hl : 0 < L) (hl' : L ≤ 36)
    (ha : 0 < α) (ha' : α < 106/1000) (ht : δ < 106/1000)
    (he : α * (s.re^2 + s.im^2) = δ) (hs : s.im ≠ 0)
    (hp : resonanceNumerator d B L s ((α:ℂ)*conj s) =
      (r:ℂ) * ((1-s)*(1+(α:ℂ)*conj s))) : False := by
  have h := imaginary_identity d B L α s
  dsimp only at h
  rw [hp, mul_assoc, he] at h
  have h0 (z : ℂ) : ((r:ℂ)*(z*conj z)).im = 0 := by
    simp only [Complex.mul_im, Complex.conj_im, Complex.conj_re, Complex.ofReal_im]
    ring
  rw [h0] at h
  exact (mul_ne_zero (mul_ne_zero hl.ne' hs)
    (bracket_positive hd hb hb' hl hl' ha ha' ht he).ne') h.symm

open Polynomial Filter Topology

private theorem scale_term {x y : ℂ} (hx : x ≠ 0) (a : ℂ)
    {i j m n w : ℕ} (he : w + (i+n) = j+m) :
    a * (x⁻¹)^w * (x*y)^j * x^m = a*x^i*y^j*x^n := by
  have h : (x⁻¹)^w * (x^j*x^m) = x^i*x^n := by
    rw [← pow_add, ← he, pow_add, inv_pow, inv_mul_cancel_left₀ (pow_ne_zero w hx), pow_add]
  rw [mul_pow]
  calc
    _ = a*y^j*((x⁻¹)^w*(x^j*x^m)) := by ring
    _ = _ := by rw [h]; ring

/-- One fixed nonzero polynomial in two variables allows only finitely many
limits of the product XY along sequences on the curve with 1/X → 0.
The exponent difference can be negative. Terms are indexed by their
distinct exponent pairs. The same argument applies with the axes exchanged. -/
theorem resonance_product_limits (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ)
    (hne : A.Nonempty) (ha : ∀ p ∈ A, a p ≠ 0) :
    ∃ S : Set ℂ, S.Finite ∧ 0 ∈ S ∧
      ∀ (x y : ℕ → ℂ) (z : ℂ), (∀ n, x n ≠ 0) →
        (∀ n, ∑ p ∈ A, a p * (x n)^p.1 * (y n)^p.2 = 0) →
        Tendsto (fun n => (x n)⁻¹) atTop (𝓝 0) →
        Tendsto (fun n => x n*y n) atTop (𝓝 z) → z ∈ S := by
  obtain ⟨q,hq,hm⟩ := A.exists_max_image (fun p => (p.1:ℤ) - p.2) hne
  let w (p : ℕ × ℕ) := p.2 + q.1 - (p.1 + q.2)
  have hw (p) (hp : p ∈ A) : w p + (p.1 + q.2) = p.2 + q.1 := by
    have h := hm p hp
    unfold w
    omega
  let P : Polynomial ℂ := ∑ p ∈ A, C (a p * (0:ℂ)^(w p)) * X^p.2
  have hP : P ≠ 0 := by
    let f : Polynomial ℂ →+ ℂ :=
      ⟨⟨fun g => g.coeff q.2, by simp⟩, fun g h => coeff_add g h q.2⟩
    have hf : f P = a q := by
      unfold P
      rw [map_sum, Finset.sum_eq_single q]
      · have hq' : w q = 0 := by unfold w; omega
        change (C (a q * (0:ℂ)^w q) * X^q.2).coeff q.2 = a q
        simp [hq']
      · intro p hp hne'
        change (C (a p * (0:ℂ)^w p) * X^p.2).coeff q.2 = 0
        rw [coeff_C_mul_X_pow]
        split
        · have hwp := hw p hp
          have h : w p ≠ 0 := by
            intro he
            apply hne'
            ext <;> omega
          rw [zero_pow h, mul_zero]
        · rfl
      · exact fun h => (h hq).elim
    intro h
    rw [h, map_zero] at hf
    exact ha q hq hf.symm
  refine ⟨insert 0 {z | P.IsRoot z}, (finite_setOfPred_isRoot hP).insert 0,
    Or.inl rfl, fun x y z hx hxy ht hz => Or.inr ?_⟩
  change P.eval z = 0
  unfold P
  simp only [eval_finsetSum, eval_mul, eval_C, eval_pow, eval_X]
  have hlim := tendsto_finsetSum (f := fun p n =>
      a p * ((x n)⁻¹)^(w p) * (x n*y n)^p.2)
    (a := fun p => a p * (0:ℂ)^(w p) * z^p.2) A
    (fun p _ => (tendsto_const_nhds.mul (ht.pow (w p))).mul (hz.pow p.2))
  apply tendsto_nhds_unique hlim
  have hzero (n : ℕ) :
      ∑ p ∈ A, a p * ((x n)⁻¹)^(w p) * (x n*y n)^p.2 = 0 := by
    apply mul_right_cancel₀ (pow_ne_zero q.1 (hx n))
    rw [zero_mul]
    calc
      _ = (∑ p ∈ A, a p * (x n)^p.1 * (y n)^p.2) * (x n)^q.2 := by
        rw [Finset.sum_mul, Finset.sum_mul]
        exact Finset.sum_congr rfl fun p hp => scale_term (hx n) (a p) (hw p hp)
      _ = 0 := by rw [hxy, zero_mul]
  simp_rw [hzero]
  exact tendsto_const_nhds

/-- Include cancellations (value zero) and both possible divergent axes.
Each sequence can discard a finite prefix before using this definition. -/
def resonanceEnds (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ) : Set ℂ :=
  {z | z = 0 ∨ ∃ x y : ℕ → ℂ,
    (∀ n, ∑ p ∈ A, a p * (x n)^p.1 * (y n)^p.2 = 0) ∧
    Tendsto (fun n => x n*y n) atTop (𝓝 z) ∧
    (((∀ n, x n ≠ 0) ∧ Tendsto (fun n => (x n)⁻¹) atTop (𝓝 0)) ∨
     ((∀ n, y n ≠ 0) ∧ Tendsto (fun n => (y n)⁻¹) atTop (𝓝 0)))}

theorem resonance_finite_ends (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ)
    (hne : A.Nonempty) (ha : ∀ p ∈ A, a p ≠ 0) :
    (resonanceEnds A a).Finite := by
  let e := (Equiv.prodComm ℕ ℕ).toEmbedding
  let b (p : ℕ × ℕ) := a (p.2,p.1)
  have hb : ∀ p ∈ A.map e, b p ≠ 0 := by
    intro p hp
    obtain ⟨q,hq,rfl⟩ := Finset.mem_map.mp hp
    exact ha q hq
  obtain ⟨S,hs,hz,hu⟩ := resonance_product_limits A a hne ha
  obtain ⟨T,ht,_,hv⟩ := resonance_product_limits (A.map e) b hne.map hb
  apply (hs.union ht).subset
  rintro z (rfl | ⟨x,y,hxy,hlim,⟨hx,hx'⟩ | ⟨hy,hy'⟩⟩)
  · exact Or.inl hz
  · exact Or.inl (hu x y z hx hxy hx' hlim)
  · right
    apply hv y x z hy _ hy'
    · simpa only [mul_comm] using hlim
    intro n
    rw [Finset.sum_map, ← hxy n]
    refine Finset.sum_congr rfl fun p _ => ?_
    change a p * (y n)^p.2 * (x n)^p.1 = _
    ring

/-- Conditional on the continuation output only. Any opposite signs and either
kick size may occur from angle to angle. Such ends cannot be contained in a
single algebraic curve when the incident parameter has infinite range. -/
theorem resonance_tilt_polynomial (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ)
    (hne : A.Nonempty) (ha : ∀ p ∈ A, a p ≠ 0)
    {K : Set ℂ} (hk : K.Infinite) (G d : ℂ)
    (hends : ∀ x ∈ K, ∃ σ : ℂ, (σ = 1 ∨ σ = -1) ∧
      (-(3 + G + x + σ*(3+d)) * (G - 3 - x + σ*(3+d)) ∈ resonanceEnds A a ∨
      (3 + σ*(3 + G + x))^2 - d^2 ∈ resonanceEnds A a ∨
      (3 + σ*(G - 3 - x))^2 - d^2 ∈ resonanceEnds A a)) :
    False := by
  obtain ⟨x,hx,hu⟩ := resonance_tilt_avoid (resonance_finite_ends A a hne ha) hk G d
  obtain ⟨σ,hσ,h⟩ := hends x hx
  obtain ⟨u,v,w⟩ := hu σ hσ
  exact h.elim u (fun h' => h'.elim v w)

/-- All alternatives for the centered axial launch with slots two and
three locked. B and L are the positive lengths K-G and 6+2G. The three
conditional hypotheses are the continuation obligations. They describe
the accessible small kick for real s≤1, the two ordinary kick limits, and
the finite-incidence quadratic, respectively. -/
theorem resonance_locked_axial {d B L α δ β r : ℝ} {s : ℂ}
    (hd : 20 ≤ d) (hb : 0 < B) (hb' : B < 9) (hl : 0 < L) (hl' : L ≤ 36)
    (ha : 0 < α) (ha' : α < 106/1000) (ht : δ < 106/1000)
    (he : α * (s.re^2 + s.im^2) = δ) (hβ : 0 < β) (hr : 0 ≤ r)
    (hsmall : s.im = 0 → s.re ≤ 1 → r = -(B+L+d)*(d-B))
    (hreg : s - (α:ℂ)*conj s ≠ 2 → r = -(B+L+d)*(d-B) ∨
      resonanceNumerator d B L s ((α:ℂ)*conj s) =
        (r:ℂ) * ((1-s)*(1+(α:ℂ)*conj s)))
    (hex : s - (α:ℂ)*conj s = 2 →
      ∃ z : ℂ, (z - ((B+L/2-(L/2)/(s.re-1):ℝ):ℂ))^2 =
        ((B+L/2-(L/2)/(s.re-1):ℝ):ℂ)^2 * (1-(β:ℂ)) ∧
        (z - ((B+L+d:ℝ):ℂ)) * (z + ((d-B:ℝ):ℂ)) = (r:ℂ)) :
    False := by
  have hdb : B < d := by linarith
  have hd' : 0 < d := hb.trans hdb
  have hns : r ≠ -(B+L+d)*(d-B) :=
    ne_of_gt ((mul_neg_of_neg_of_pos (neg_neg_of_pos (by positivity))
      (sub_pos.mpr hdb)).trans_le hr)
  by_cases hp : s - (α:ℂ)*conj s = 2
  · obtain ⟨z,hz,hp'⟩ := hex hp
    have hs := congrArg Complex.re hp
    simp at hs
    have hs0 : 0 < s.re := by nlinarith
    have hs2 : 2 < s.re := by nlinarith
    have hq : L/2/(s.re-1) < L/2 :=
      (div_lt_iff₀ (by linarith : 0 < s.re-1)).mpr (by nlinarith)
    have hq' : 0 < L/2/(s.re-1) :=
      div_pos (by positivity) (by linarith)
    exact resonance_locked_exceptional (μ := B+L/2-(L/2)/(s.re-1)) (C := B+L)
      hdb (by linarith) (by linarith) hβ hr hz hp'
  have hn := (hreg hp).resolve_left hns
  by_cases hi : s.im = 0
  · have hs : 1 < s.re := lt_of_not_ge fun h => hns (hsmall hi h)
    have hn' := congrArg Complex.re hn
    simp [resonanceNumerator, hi] at hn'
    have ht' : 0 < α*s.re := mul_pos ha (by linarith)
    have hn1 : (d-B)*(1-s.re) - L < 0 := by
      have := mul_neg_of_pos_of_neg (sub_pos.mpr hdb) (sub_neg.mpr hs)
      linarith
    have hn2 : 0 < (d+B)*(1+α*s.re)+L*(α*s.re) := by positivity
    have hn3 : r*((1-s.re)*(1+α*s.re)) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos hr
        (mul_nonpos_of_nonpos_of_nonneg (sub_neg.mpr hs).le (by positivity))
    nlinarith [mul_pos (neg_pos.mpr hn1) hn2]
  exact resonance_locked_nonreal hd hb hb' hl hl' ha ha' ht he hi hn

/-- A valid sign exists even for purely imaginary ν. The two denominators
are precisely the incidence and reflection denominators after rescaling. -/
theorem resonance_reflection_sign {μ ν : ℂ} {δ : ℝ}
    (he : μ^2-ν^2 = (δ:ℂ)) (hd : δ < 1) :
    ∃ σ : ℂ, (σ = 1 ∨ σ = -1) ∧ 1-σ*ν ≠ 0 ∧ μ^2-(σ-ν)^2 ≠ 0 := by
  by_cases hn : ν.re ≤ 0
  · refine ⟨1, Or.inl rfl, ?_, ?_⟩
    · intro h
      have hh := congrArg Complex.re h
      simp at hh
      linarith
    · rw [show μ^2-(1-ν)^2 = (δ:ℂ)-1+2*ν by rw [← he]; ring]
      intro h
      have hh := congrArg Complex.re h
      simp at hh
      linarith
  · refine ⟨-1, Or.inr rfl, ?_, ?_⟩
    · intro h
      have hh := congrArg Complex.re h
      simp at hh
      linarith
    · rw [show μ^2-(-1-ν)^2 = (δ:ℂ)-1-2*ν by rw [← he]; ring]
      intro h
      have hh := congrArg Complex.re h
      simp at hh
      linarith

/-- The tilted locked-pair alternatives cannot belong to the ends of
one fixed screen polynomial. The sign may be chosen before the input x. -/
theorem resonance_locked_polynomial (A : Finset (ℕ × ℕ)) (a : ℕ × ℕ → ℂ)
    (hne : A.Nonempty) (ha : ∀ p ∈ A, a p ≠ 0) {K : Set ℂ} (hk : K.Infinite)
    {μ ν : ℂ} {δ : ℝ} (he : μ^2-ν^2 = (δ:ℂ)) (hd : δ < 1) (G T : ℂ)
    (hends : ∀ σ : ℂ, σ = 1 ∨ σ = -1 → 1-σ*ν ≠ 0 → μ^2-(σ-ν)^2 ≠ 0 →
      ∀ x ∈ K, x^2-(G+σ*T)^2 ∈ resonanceEnds A a ∨
        resonanceReflection μ (σ-ν) ((1-σ*ν)*T-3-G*ν) (G+σ*T) x ∈ resonanceEnds A a) :
    False := by
  obtain ⟨σ,hσ,hi,hj⟩ := resonance_reflection_sign he hd
  obtain ⟨x,hx,hu,hv⟩ := resonance_locked_tilt
    (resonance_finite_ends A a hne ha) hk hj ((1-σ*ν)*T-3-G*ν) (G+σ*T)
  exact (hends σ hσ hi hj x hx).elim hu hv

/-- Transfer from displaced to centered axial launch after the Fourier
coefficient identities have been integrated. No division by a spot or a
Fourier coefficient is required. -/
theorem resonance_axial_displacement {x y : ℝ → ℝ} {c₁ c₂ : ℝ}
    (hx : Continuous x) (h1 : ∀ v, x v + 2*y v = c₁)
    (h2 : ∀ v, y v*(x v)^2 = c₂) (u v : ℝ) :
    x u = x v := by
  let P : Polynomial ℝ := X^3 - C c₁ * X^2 + C (2*c₂)
  have hc : P.coeff 3 = 1 := by simp [P, coeff_X_pow]
  have hn : P ≠ 0 := by
    intro h
    simp [h] at hc
  have hf : (range x).Finite := by
    apply (finite_setOfPred_isRoot hn).subset
    rintro _ ⟨t,rfl⟩
    change P.eval (x t) = 0
    simp [P, ← h1 t, ← h2 t]
    ring
  rcases lt_trichotomy (x u) (x v) with h | h | h
  · exact ((Icc_infinite h) (hf.subset (intermediate_value_univ u v hx))).elim
  · exact h
  · exact ((Icc_infinite h) (hf.subset (intermediate_value_univ v u hx))).elim

/-- At either of the positive candidate poles in the free-middle proof,
the opposite rotor cannot make the incident minus coordinate vanish.
The equations in the conclusion are the air-unit constraint when that
coordinate vanishes and the cleared minus-coordinate equation at -U. -/
theorem resonance_middle_opposite {H q r U : ℝ} (hH : 9/10 < H) (hH' : H ≤ 155/100)
    (hq : 0 < q) (hq' : q < 5/100) (hr : 0 < r) (hr' : r ≤ 325/1000)
    (hU : 1 < U)
    (hp : U + 1/U = 2*H/(r*q) ∨ U + 1/U = (1-q^2-r^2*H^2)/(H*r*q)) :
    (H+1)*r < q*U ∧
      ¬ ∃ k : ℂ, ((H:ℂ)-k)^2 = 1 ∧ k*(r:ℂ) = (q:ℂ)*(U:ℂ) := by
  have hH0 : 0 < H := by linarith
  have hU0 : 0 < U := by linarith
  have hi : 1/U < 1 := (div_lt_iff₀ hU0).mpr (by linarith)
  have hr2 : r^2 < 106/1000 := by nlinarith
  have hlo : (H+1)*r < q*U := by
    rcases hp with hp | hp
    · have h1 : (H+1)*r^2 < H := by
        nlinarith [mul_lt_mul_of_pos_left hr2 (show 0 < H+1 by positivity)]
      have h2 : 2*H/(r*q) < 2*U := by linarith
      have h3 := (div_lt_iff₀ (show 0 < r*q by positivity)).mp h2
      apply lt_of_mul_lt_mul_right _ hr.le
      nlinarith
    · have h1 : 2*H^2+H ≤ 64/10 := by nlinarith
      have h2 : r^2*(2*H^2+H) < 68/100 := by
        nlinarith [mul_le_mul_of_nonneg_left h1 (sq_nonneg r)]
      have h3 : H*r*q < 3/100 := by
        have h4 : H*r ≤ 51/100 := by nlinarith
        nlinarith [mul_le_mul_of_nonneg_right h4 hq.le]
      have h4 : (1-q^2-r^2*H^2)/(H*r*q) < U+1 := by linarith
      have h5 := (div_lt_iff₀ (show 0 < H*r*q by positivity)).mp h4
      apply lt_of_mul_lt_mul_right _ (mul_pos hH0 hr).le
      nlinarith
  refine ⟨hlo, ?_⟩
  rintro ⟨k,hk,hk'⟩
  have he := congrArg Complex.re hk'
  simp at he
  have h : k.re ≤ H+1 := by
    rw [← one_pow 2, sq_eq_sq_iff_eq_or_eq_neg] at hk
    rcases hk with h | h <;> have hh := congrArg Complex.re h <;> simp at hh <;> linarith
  nlinarith [mul_le_mul_of_nonneg_right h hr.le]

/-- Cleared norm of the next glass radicand for a pair of conjugate kicks.
Take z = i·sqrt(n_next²-1). This identity is algebraic and does not presuppose
that the radicand is nonsquare in a function field. -/
theorem resonance_glass_norm (a h z i c k l : ℂ)
    (hs : a*(k+l) = 2*i) (hp : a*k*l = c) :
    a^2 * ((h-k)^2-z^2) * ((h-l)^2-z^2) =
      (a*(h+z)^2 - 2*i*(h+z) + c) * (a*(h-z)^2 - 2*i*(h-z) + c) := by
  rw [← hs, ← hp]
  ring

/-- The two levels of incidence in the norm are nonreal. In particular
they avoid the real critical values of the rotor incidence. -/
theorem resonance_glass_level {a h t c : ℝ} {i z : ℂ}
    (ha : 1 ≤ a) (hc : c < h^2) (ht : t ≠ 0)
    (h₁ : z.re = h) (h₂ : z.im = t)
    (he : (a:ℂ)*z^2 - 2*i*z + (c:ℂ) = 0) : i.im ≠ 0 := by
  intro hi
  have hu := congrArg Complex.re he
  have hv := congrArg Complex.im he
  simp [pow_two, h₁, h₂, hi] at hu hv
  have h0 : (a*h-i.re)*t = 0 := by nlinarith
  have hr := (mul_eq_zero.mp h0).resolve_right ht
  have hh : h^2 ≤ a*h^2 := by nlinarith [mul_le_mul_of_nonneg_right ha (sq_nonneg h)]
  have hpos : 0 ≤ a*t^2 := mul_nonneg (by linarith) (sq_nonneg t)
  nlinarith [congrArg (fun u : ℝ => u*h) hr]

end
end PhaseScan

#print axioms PhaseScan.resonance_axial_exclusion
#print axioms PhaseScan.resonance_axial_sheets
#print axioms PhaseScan.resonance_finite_preimage
#print axioms PhaseScan.resonance_tilt_avoid
#print axioms PhaseScan.resonance_reflection_monic
#print axioms PhaseScan.resonance_locked_tilt
#print axioms PhaseScan.resonance_locked_exceptional
#print axioms PhaseScan.resonance_locked_real
#print axioms PhaseScan.resonance_locked_nonreal
#print axioms PhaseScan.resonance_product_limits
#print axioms PhaseScan.resonance_finite_ends
#print axioms PhaseScan.resonance_tilt_polynomial
#print axioms PhaseScan.resonance_locked_axial
#print axioms PhaseScan.resonance_reflection_sign
#print axioms PhaseScan.resonance_locked_polynomial
#print axioms PhaseScan.resonance_axial_displacement
#print axioms PhaseScan.resonance_middle_opposite
#print axioms PhaseScan.resonance_glass_norm
#print axioms PhaseScan.resonance_glass_level
