import ArbitraryDimension
import ArbitraryImages
import ArbitraryNine

/-! Dimension of singular scanners and their records at every schedule
with a full-rank witness. -/
noncomputable section
namespace Wedge.Dimension
open Set Filter Topology Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Arbitrary Wedge.Fold
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

section Determinant
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] {U : Set E} {n : ℕ}
local notation "Sq" => Matrix (Fin n) (Fin n) ℝ

private theorem detAnalytic (M : E → Sq)
    (entries : ∀ i j, AnalyticOnNhd ℝ (fun z => M z i j) U) :
    AnalyticOnNhd ℝ (fun z => (M z).det) U := by
  let f := fun (σ : Equiv.Perm (Fin n)) (i : Fin n) (z : E) => M z (σ i) i
  let term := fun (σ : Equiv.Perm (Fin n)) (z : E) =>
    ((Equiv.Perm.sign σ : ℤ) : ℝ) * (∏ i : Fin n, f σ i) z
  have a (σ : Equiv.Perm (Fin n)) : AnalyticOnNhd ℝ (term σ) U :=
    analyticOnNhd_const.mul (Finset.analyticOnNhd_prod (f := f σ) Finset.univ
      (fun i _ => entries (σ i) i))
  have e : (fun z => (M z).det) = ∑ σ, term σ := by
    funext z
    simp only [Matrix.det_apply', Finset.sum_apply, term, Finset.prod_apply, f]
  rw [e]
  exact Finset.analyticOnNhd_sum _ (fun σ _ => a σ)


end Determinant

def singular (τ : Fin 9 → ℝ) :=
  {x ∈ openNine τ | ¬ Function.Injective (fderiv ℝ (trace τ) x)}

theorem singular_dimension {τ : Fin 9 → ℝ} (w : RankWitness τ) :
    dimH (singular τ) ≤ 17 := by
  let F := flattened τ
  have a : AnalyticOnNhd ℝ F (openNine τ) := fun x hx => flatAnalytic τ x hx.1
  have ana := detAnalytic (jac F) (jac_analytic a)
  have det (z : Parameters) (hz : z ∈ openNine τ) :
      (jac F z).det ≠ 0 ↔ Function.Injective (fderiv ℝ (trace τ) z) := by
    rw [← flat_regular hz.1,← jac_mulVec,Matrix.mulVec_injective_iff_isUnit,
      Matrix.isUnit_iff_isUnit_det,isUnit_iff_ne_zero]
  obtain ⟨z,hz,reg⟩ := w
  have nz := (det z hz).mpr reg
  apply le_trans (dimH_mono ?_) (analytic_zeros ana preconnected ⟨z,hz,nz⟩)
  rintro x ⟨hx,notreg⟩
  exact ⟨hx,Classical.byContradiction fun ne => notreg ((det x hx).mp ne)⟩

theorem singular_records {τ : Fin 9 → ℝ} (w : RankWitness τ) :
    dimH (trace τ '' singular τ) ≤ 17 :=
  (record_image (fun _ hx => hx.1.1)).trans (singular_dimension w)

#print axioms singular_dimension
#print axioms singular_records
end Wedge.Dimension
