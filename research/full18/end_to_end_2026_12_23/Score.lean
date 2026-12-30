import PairRay
import Enclose

/- The target coordinates are exact lattice integers. The comparison uses
   the original squared image radius in the same squared lattice units. -/
namespace PhaseScan

def reach (x : IBox) (p : ℤ) := max (p-x.lo) (x.hi-p)

def score (x y : IBox) (p q R : ℤ) : Bool :=
  let dx := reach x p
  let dy := reach y q
  decide (40000*(dx^2+dy^2) ≤ 81*R)

private theorem score_axis {u : ℝ} {x : IBox} (hx : InBox u x) (p : ℤ) :
    ((p:ℝ)-u*iScale)^2 ≤ (reach x p:ℝ)^2 := by
  have h : |(p:ℝ)-u*iScale| ≤ (reach x p:ℝ) := by
    rw [reach,Int.cast_max,Int.cast_sub,Int.cast_sub,abs_le]
    constructor
    · rw [neg_le]
      exact le_trans (by linarith only [hx.2]) (le_max_right _ _)
    · exact le_trans (by linarith only [hx.1]) (le_max_left _ _)
  simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) h 2

theorem score_ok {x y : IBox} {p q R : ℤ} {u v : ℝ}
    (hx : InBox u x) (hy : InBox v y) (h : score x y p q R = true) :
    Within ((p:ℝ)/iScale,(q:ℝ)/iScale) (u,v)
      (Real.sqrt ((R:ℝ)/(iScale:ℝ)^2) * 9 / 200) := by
  have h₀ : 40000*(reach x p^2+reach y q^2) ≤ 81*R := of_decide_eq_true h
  have h₁ : 40000*((reach x p:ℝ)^2+(reach y q:ℝ)^2) ≤ 81*(R:ℝ) := by
    exact_mod_cast h₀
  have h₂ : 40000*(((p:ℝ)-u*iScale)^2+((q:ℝ)-v*iScale)^2) ≤ 81*(R:ℝ) := by
    linarith only [h₁,score_axis hx p,score_axis hy q]
  have hp : (0:ℝ) ≤ R := by
    linarith only [h₁,sq_nonneg (reach x p:ℝ),sq_nonneg (reach y q:ℝ)]
  have hs := scale_pos_real
  unfold Within
  dsimp only
  rw [div_pow,mul_pow, Real.sq_sqrt (div_nonneg hp (sq_nonneg _))]
  field_simp
  linarith only [h₂]

end PhaseScan

#print axioms PhaseScan.score_ok
