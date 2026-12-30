import Audit
import Registration

namespace PhaseScan
namespace Gap

def axis (v : Bool) (p : Spot) : ℝ := if v then p.2 else p.1

private theorem projected {s t : Spot} {e : ℝ} (v : Bool) (he : 0 ≤ e)
    (h : Within s t e) : |axis v s-axis v t| ≤ e := by
  unfold Within at h
  apply abs_le_of_sq_le_sq _ he
  cases v <;> simp [axis]
  · exact (le_add_of_nonneg_right (sq_nonneg _)).trans h
  · exact (le_add_of_nonneg_left (sq_nonneg _)).trans h

structure Test where
  count : ℕ
  den : ℤ
  tol : ℤ
  first : ℕ → ℤ
  other : ℕ → ℤ
  vert : Bool
  low : ℕ
  high : ℕ

namespace Test
variable (d : Test)

def check : Bool :=
  decide (0 < d.den) && decide (0 ≤ d.tol) && decide (d.low < d.count) &&
  decide (d.high < d.count) && decide (d.first d.low + 2*d.tol < d.first d.high) &&
  every d.count (fun i => decide (d.first i ≤ d.first d.low ∨ d.first d.high ≤ d.first i))

noncomputable def point (i : Fin d.count) : Spot :=
  let x := (d.first i : ℝ)/d.den
  let y := (d.other i : ℝ)/d.den
  if d.vert then (y,x) else (x,y)

noncomputable def NoFit : Prop :=
  ∀ (T : Type) [TopologicalSpace T] [PreconnectedSpace T] (f : T → Spot)
    (a : Spot), Continuous f → ¬ ScanCovers (anchored d.point a) f ((d.tol:ℝ)/d.den)

theorem sound (h : d.check = true) : d.NoFit := by
  simp only [check,Bool.and_eq_true,decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨hp,he⟩,hl⟩,hr⟩,hg⟩,hall⟩ := h
  intro T inst con f a hf fit
  have hp' : (0:ℝ) < d.den := by exact_mod_cast hp
  have he' : 0 ≤ (d.tol:ℝ)/d.den :=
    div_nonneg (by exact_mod_cast he) hp'.le
  let y := fun i : ℕ => (d.first i:ℝ)/d.den-axis d.vert a
  have hy (i : Fin d.count) : axis d.vert (anchored d.point a i) = y i := by
    cases hv : d.vert <;> simp [axis,anchored,point,hv,y]
  have gap : y d.low+(d.tol:ℝ)/d.den < y d.high-(d.tol:ℝ)/d.den := by
    have aux : (d.first d.low:ℝ)+2*d.tol < d.first d.high := by exact_mod_cast hg
    unfold y
    field_simp
    linarith
  let u := fun x => axis d.vert (f x)
  have hu : Continuous u := by
    cases hv : d.vert
    · simpa only [u,axis,hv,Bool.false_eq_true,if_false] using hf.fst
    · simpa only [u,axis,hv,if_true] using hf.snd
  obtain ⟨s,ls⟩ := fit.1 ⟨d.low,hl⟩
  obtain ⟨t,rt⟩ := fit.1 ⟨d.high,hr⟩
  have l := (abs_le.mp (projected d.vert he' ls)).1
  have r := (abs_le.mp (projected d.vert he' rt)).2
  rw [hy] at l r
  change -(d.tol/d.den:ℝ) ≤ y d.low-u s at l
  change y d.high-u t ≤ (d.tol/d.den:ℝ) at r
  let mid := (y d.low+y d.high)/2
  have hm : mid ∈ Set.Icc (u s) (u t) := by
    unfold mid
    exact ⟨by linarith,by linarith⟩
  obtain ⟨x,hx⟩ := intermediate_value_univ s t hu hm
  obtain ⟨i,hi⟩ := fit.2 x
  have bad := projected d.vert he' hi
  rw [hy] at bad
  change |u x - y i| ≤ _ at bad
  rw [hx] at bad
  unfold mid at bad
  have sides : d.first i ≤ d.first d.low ∨ d.first d.high ≤ d.first i :=
    of_decide_eq_true (every_ok hall i.isLt)
  have mono (i j : ℕ) (hi : d.first i ≤ d.first j) : y i ≤ y j :=
    sub_le_sub (div_le_div_of_nonneg_right (by exact_mod_cast hi) hp'.le) le_rfl
  cases sides with
  | inl h₁ => linarith only [mono _ _ h₁,(abs_le.mp bad).2,gap]
  | inr h₂ => linarith only [mono _ _ h₂,(abs_le.mp bad).1,gap]

end Test
end Gap
end PhaseScan

#print axioms PhaseScan.Gap.Test.sound
