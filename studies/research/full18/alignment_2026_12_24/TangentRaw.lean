import TangentPath
import TangentTransfer

/-! Each of the 18 algebraic coordinates depends on just one
native parameter. An independent coordinate disturbance fixes the
other seventeen even in the generic field. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

def index (i : Fin 18) : Fin 18 :=
  if h : i.val < 11 then turnIndex ⟨i.val,h⟩ else linearIndex ⟨i.val-11,by omega⟩

theorem index_inj : Function.Injective index := by
  unfold Function.Injective
  decide

theorem phase_index (i : Fin 3) : index (NativeRank.phase i) = NativeRank.phase i := by
  revert i; decide

theorem Frame.raw_fixed (b : Frame ψ) (j i : Fin 18) (ne : index i ≠ j) :
    (b.D j).D (raw ψ i) = 0 := by
  unfold raw seed
  split
  next h =>
    let k : Fin 11 := ⟨i.val,h⟩
    have n : turnIndex k ≠ j := by simpa only [index,dif_pos h] using ne
    let f (x : Params) := Real.sin (turnAngle k x)
    apply b.frozen j f
    · intro x _
      have a := (analyticAt_pi_iff (f:=fun l (z : Params) => z l) (e:=x) (𝕜:=ℝ)).mp
        analyticAt_id (turnIndex k)
      exact Real.analyticAt_sin.comp (f:=turnAngle k) (analyticAt_const.mul a)
    intro x t
    simp only [f,turnAngle,move_apply,if_neg n,add_zero]
  next h =>
    let k : Fin 7 := ⟨i.val-11,by omega⟩
    have n : linearIndex k ≠ j := by simpa only [index,dif_neg h] using ne
    apply b.frozen j (fun x => x (linearIndex k))
    · intro x _
      exact (analyticAt_pi_iff (f:=fun l (z : Params) => z l) (e:=x) (𝕜:=ℝ)).mp
        analyticAt_id (linearIndex k)
    intro x t
    simp only [move_apply,if_neg n,add_zero]

theorem Frame.raw_motion [CharZero K] (b : Frame ψ) (h : Specialization.Faithful ψ)
    (i : Fin 18) : (b.D (index i)).D (raw ψ i) ≠ 0 := by
  intro z
  have kill (j : Fin 18) : (b.D (index i)).D (raw ψ j) = 0 := by
    by_cases eq : j = i
    · exact eq.symm ▸ z
    · exact b.raw_fixed _ _ (index_inj.ne eq)
  let A : Matrix (Fin 18) (Fin 18) K :=
    (J ψ).submatrix (Fin.castLE (by decide : 18 ≤ 34)) id
  have onto : Function.Surjective A.mulVecLin := by
    intro v
    obtain ⟨p,hp⟩ := (minors h).1 v
    exact ⟨p,funext hp⟩
  have inj := (LinearMap.injective_iff_surjective (f := A.mulVecLin)).mpr onto
  have e : A.mulVecLin (Pi.single (index i) 1) = A.mulVecLin 0 := by
    rw [map_zero]
    funext k
    have eq := fixed_alg _ (generated _ (b.scalar (index i)) kill) (graphAlg ψ (first k))
    have t : J ψ (Fin.castLE (by decide : 18 ≤ 34) k) (index i) = 0 :=
      (b.read (index i) _).symm.trans eq
    simpa [A,Matrix.mulVec,dotProduct,Pi.single_apply] using t
  have n : (1:K) = 0 := by simpa using congrFun (inj e) (index i)
  exact one_ne_zero n

#print axioms index_inj
#print axioms Frame.raw_fixed
#print axioms Frame.raw_motion
end Wedge.Tangent
