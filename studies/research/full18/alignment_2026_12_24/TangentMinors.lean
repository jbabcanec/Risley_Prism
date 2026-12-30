import TangentAnalytic
import StackGeneric

/-! Transfer the two fixed real minor certificates to the generic
field. Determinants are evaluated before specializing the chart. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.Witness Wedge.AnalyticOptics Wedge.NativeRank
open Matrix
variable {K : Type} [Field K] [Algebra ℂ K] {ι κ : Type}
set_option maxHeartbeats 2000000

def readM (ψ : ChartMap K) (M : Params → Matrix ι κ ℝ) : Matrix ι κ K :=
  Matrix.of fun i j => realEval ψ (fun t => M t.val i j)

theorem read_mul {ρ : Type} [Fintype ρ] (ψ : ChartMap K)
    (M : Params → Matrix ι ρ ℝ) (N : Params → Matrix ρ κ ℝ) :
    readM ψ (fun t => M t * N t) = readM ψ M * readM ψ N := by
  ext i j
  have e : (fun t : ChartPt => (M t.val * N t.val) i j) =
      ∑ k, (fun t : ChartPt => M t.val i k) * (fun t => N t.val k j) := by
    funext t
    simp only [mul_apply,Finset.sum_apply,Pi.mul_apply]
  simp only [readM, of_apply,e,map_sum,map_mul]
  rfl

theorem read_det {n : ℕ} (ψ : ChartMap K) (M : Params → Matrix (Fin n) (Fin n) ℝ) :
    (readM ψ M).det = realEval ψ (fun t => (M t.val).det) := by
  let A : Matrix (Fin n) (Fin n) (ChartPt → ℝ) :=
    Matrix.of fun i j t => M t.val i j
  have e : (fun t : ChartPt => (M t.val).det) = A.det := by
    funext t
    exact ((Pi.evalRingHom (fun _ : ChartPt => ℝ) t).map_det A).symm
  rw [e,RingHom.map_det]
  rfl

theorem read_unit {n : ℕ} {ψ : ChartMap K} (faith : Specialization.Faithful ψ)
    (M : Params → Matrix (Fin n) (Fin n) ℝ)
    (entries : ∀ i j, AnalyticOnNhd ℝ (fun z => M z i j) allowed)
    {x : Params} (hx : x ∈ allowed) (w : Function.Injective (M x).mulVec) :
    IsUnit (readM ψ M) := by
  rw [isUnit_iff_isUnit_det,read_det,isUnit_iff_ne_zero]
  refine analytic_nonzero faith (fun x => (M x).det) ?_ hx
    (isUnit_iff_ne_zero.mp ((M x).isUnit_iff_isUnit_det.mp (mulVec_injective_iff_isUnit.mp w)))
  let f := fun (σ : Equiv.Perm (Fin n)) (i : Fin n) (z : Params) => M z (σ i) i
  let term := fun (σ : Equiv.Perm (Fin n)) (z : Params) =>
    ((Equiv.Perm.sign σ : ℤ) : ℝ) * (∏ i : Fin n, f σ i) z
  have a (σ : Equiv.Perm (Fin n)) : AnalyticOnNhd ℝ (term σ) allowed :=
    analyticOnNhd_const.mul (Finset.analyticOnNhd_prod (f := f σ) Finset.univ
      (fun i _ => entries (σ i) i))
  have e : (fun z => (M z).det) = ∑ σ, term σ := by
    funext z
    simp only [Matrix.det_apply', Finset.sum_apply, term, Finset.prod_apply, f]
  rw [e]
  exact Finset.analyticOnNhd_sum _ (fun σ _ => a σ)

def J (ψ : ChartMap K) := readM ψ jacobian
def pairJ (ψ : ChartMap K) := readM ψ (fun t => Lifted (jacobian t))

theorem minors {ψ : ChartMap K} (faith : Specialization.Faithful ψ) :
    (∀ v : Fin 18 → K, ∃ p, ∀ i : Fin 18,
       (J ψ *ᵥ p) (Fin.castLE (by decide : 18 ≤ 34) i) = v i) ∧
    33 ≤ (pairJ ψ).rank := by
  obtain ⟨t,ht,f,m⟩ := (center_inside.and (center_factors.and both_real)).exists
  obtain ⟨C,e⟩ := factor18 f.2.1 f.2.2
  obtain ⟨D,h⟩ := factor33 f.2.1 f.2.2
  have chart : allowed ⊆ PhysicalDomain := fun _ a => a.1
  have a := read_unit faith (fun z => firstRows 18 * jacobian z * C)
    (square_analytic (M:=jacobian) (by decide) (jacobian_analytic chart) C) ht (e ▸ m.2)
  have b := read_unit faith (fun z => firstRows 33 * Lifted (jacobian z) * D)
    (square_analytic (M:=fun z => Lifted (jacobian z)) (by decide) (lifted_analytic chart) D)
    ht (h ▸ m.1)
  constructor
  · intro v
    let B := readM ψ (fun z => firstRows 18 * jacobian z * C)
    have sur : Function.Surjective B.mulVecLin :=
      LinearMap.surjective_of_injective (mulVec_injective_iff_isUnit.mpr a)
    obtain ⟨u,hu⟩ := sur v
    change readM ψ (fun z => firstRows 18 * jacobian z * C) *ᵥ u = v at hu
    rw [read_mul ψ (fun z => firstRows 18 * jacobian z) (fun _ => C), ← mulVec_mulVec] at hu
    refine ⟨readM ψ (fun _ => C) *ᵥ u,fun i => ?_⟩
    rw [← hu]
    simp only [J,readM,of_apply,mulVec,dotProduct,firstRows_apply (by decide : 18 ≤ 34)]
  · rw [read_mul ψ (fun z => firstRows 33 * Lifted (jacobian z)) (fun _ => D),
      read_mul ψ (fun _ => firstRows 33) (fun z => Lifted (jacobian z))] at b
    have eq := rank_of_isUnit _ b
    rw [Fintype.card_fin] at eq
    exact eq ▸ (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)

#print axioms read_det
#print axioms read_unit
#print axioms minors
end Wedge.Tangent
