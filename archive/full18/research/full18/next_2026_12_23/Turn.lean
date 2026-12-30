import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Tactic.Linarith

namespace PhaseScan

/-- No openness, slack, or finiteness assumption. Duplicate times impose
all constraints at that time. This includes prescribed endpoints. -/
theorem band_selection {ι : Type*} [Nonempty ι] (t l u : ι → ℝ) {p : ℝ} (hp : 0 ≤ p) :
    (∃ f : ι → ℝ, (∀ i, l i ≤ f i ∧ f i ≤ u i) ∧
      ∀ i j, |f i - f j| ≤ p * |t i - t j|) ↔
    ∀ i j, l i - u j ≤ p * |t i - t j| := by
  constructor
  · rintro ⟨f, h, d⟩ i j
    exact (sub_le_sub (h i).1 (h j).2).trans ((le_abs_self _).trans (d i j))
  intro h
  let g (i k : ι) := l k - p * |t k - t i|
  have upper (i k : ι) : g i k ≤ u i := by
    dsimp [g]
    linarith [h k i]
  have bd (i : ι) : BddAbove (Set.range (g i)) := by
    refine ⟨u i, ?_⟩
    rintro _ ⟨k, rfl⟩
    exact upper i k
  let f (i : ι) := ⨆ k, g i k
  have step (i j : ι) : f i - f j ≤ p * |t i - t j| := by
    rw [sub_le_iff_le_add]
    apply ciSup_le
    intro k
    have hkj : g j k ≤ f j := le_ciSup (bd j) k
    have ht := mul_le_mul_of_nonneg_left (abs_sub_le (t k) (t i) (t j)) hp
    dsimp [g] at hkj ⊢
    linarith
  refine ⟨f, fun i => ⟨?_, ciSup_le (upper i)⟩, ?_⟩
  · have hli : g i i ≤ f i := le_ciSup (bd i) i
    simpa [g] using hli
  · intro i j
    have hji := step j i
    rw [abs_sub_comm (t j)] at hji
    exact abs_le.mpr ⟨by linarith, step i j⟩

/-- Exact elimination of the intermediate height in two consecutive bands. -/
theorem band_join {a b l u v w : ℝ} (hv : 0 ≤ v) (hw : 0 ≤ w) :
    (∃ c, (l ≤ c ∧ c ≤ u) ∧ |a-c| ≤ v ∧ |c-b| ≤ w) ↔
    l ≤ u ∧ l-v ≤ a ∧ a ≤ u+v ∧ l-w ≤ b ∧ b ≤ u+w ∧ |a-b| ≤ v+w := by
  simp only [abs_le]
  constructor
  · rintro ⟨c, ⟨h₁,h₂⟩, ⟨h₃,h₄⟩, h₅,h₆⟩
    exact ⟨by linarith, by linarith, by linarith, by linarith,
      by linarith, by linarith, by linarith⟩
  · rintro ⟨h₁,h₂,h₃,h₄,h₅,h₆,h₇⟩
    let c := max l (max (a-v) (b-w))
    have h₈ : l ≤ c := le_max_left _ _
    have h₉ : a-v ≤ c := le_trans (le_max_left _ _) (le_max_right _ _)
    have h₁₀ : b-w ≤ c := le_trans (le_max_right _ _) (le_max_right _ _)
    have h₁₁ : c ≤ u := max_le h₁ (max_le (by linarith) (by linarith))
    have h₁₂ : c ≤ a+v :=
      max_le (by linarith) (max_le (by linarith) (by linarith))
    have h₁₃ : c ≤ b+w :=
      max_le (by linarith) (max_le (by linarith) (by linarith))
    exact ⟨c, ⟨h₈,h₁₁⟩, ⟨by linarith, by linarith⟩, by linarith, by linarith⟩

/-- A greatest cut below each coordinate, on the infinite periodic lift. -/
structure TurnFloor (p : ℝ) where
  cut : Set ℝ
  down : ℝ → ℝ
  inCut : ∀ x, down x ∈ cut
  below : ∀ x, down x ≤ x
  top : ∀ {x z}, z ∈ cut → z ≤ x → z ≤ down x
  sub : ∀ {x}, x ∈ cut → x-p ∈ cut

theorem turn_floor_zone {p : ℝ} (f : TurnFloor p) {a b l u m n : ℝ}
    (hl : l ∈ f.cut) (hm : m ∈ f.cut) (ha : l ≤ a ∧ a ≤ u)
    (hb : m ≤ b ∧ b ≤ n) (hab : |a-b| ≤ p) :
    (l ≤ f.down a ∧ f.down a ≤ u) ∧ (m ≤ f.down b ∧ f.down b ≤ n) ∧
    |f.down a - f.down b| ≤ p := by
  obtain ⟨h₁,h₂⟩ := abs_le.mp hab
  have h₃ : f.down a - p ≤ f.down b :=
    f.top (f.sub (f.inCut a)) (by linarith [f.below a])
  have h₄ : f.down b - p ≤ f.down a :=
    f.top (f.sub (f.inCut b)) (by linarith [f.below b])
  exact ⟨⟨f.top hl ha.1,(f.below _).trans ha.2⟩,
         ⟨f.top hm hb.1,(f.below _).trans hb.2⟩, abs_le.mpr ⟨by linarith, by linarith⟩⟩

end PhaseScan

#print axioms PhaseScan.band_selection
#print axioms PhaseScan.band_join
#print axioms PhaseScan.turn_floor_zone
