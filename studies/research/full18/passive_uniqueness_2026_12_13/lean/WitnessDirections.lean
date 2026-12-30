import WitnessRank

/-! The 34 real output coordinates before selecting a square minor. -/
noncomputable section
namespace Wedge.Witness

def direction (t : ℝ) (j : ℕ) (i : Fin 34) : ℝ :=
  deriv ((family (i.val/2) j).trace (axis i.val) t) 0 / t^2

def clock (v : Fin 34 → ℝ) (i : Fin 34) : ℝ := ((i.val/2:ℕ):ℝ) * v i

theorem entry_dir (t : ℝ) (n : ℕ) (i j : Fin n) (h : n ≤ 34) :
    measured n t i j = (weight (i.val/2) (source n j.val) : ℝ) *
      direction t (indexU (source n j.val)) (Fin.castLE h i) := rfl

#print axioms entry_dir
end Wedge.Witness
