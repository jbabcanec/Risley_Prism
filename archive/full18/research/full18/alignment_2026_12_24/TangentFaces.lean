import TangentPath

/-! Native phase shifts act on both components of the rotating exit face. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

def imag (K : Type) [Field K] [Algebra ℂ K] := algebraMap ℂ K Complex.I
theorem isq : imag K * imag K = -1 := by
  rw [imag,← map_mul,Complex.I_mul_I,map_neg,map_one]

def faceVar (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :=
  (stage (tickK ψ k) i).u

theorem Frame.variation (b : Frame ψ) (k : Fin 17) (i j : Fin 3) :
    let P := b.D (NativeRank.phase j)
    let v := faceVar ψ k i
    P.D v.1 = (if i = j then -v.2 else 0) ∧
    P.D v.2 = (if i = j then v.1 else 0) := by
  let t := Record.clock20 17 k
  let f := fun x => (u i t x).1
  let g := fun x => (u i t x).2
  have hf : AnalyticOnNhd ℝ f allowed := fun x h =>
    (analyticAt_fst (p := u i t x) (𝕜:=ℝ)).comp (f:=u i t) (uAt i t x h)
  have hg : AnalyticOnNhd ℝ g allowed := fun x h =>
    (analyticAt_snd (p := u i t x) (𝕜:=ℝ)).comp (f:=u i t) (uAt i t x h)
  dsimp only [faceVar]
  rw [stage_u]
  by_cases e : i = j
  · simp only [if_pos e]
    constructor
    · refine (b.path (NativeRank.phase j) f (fun x => -g x) hf ?_).trans
        ((realEval ψ).map_neg (fun x => g x.val))
      intro x _
      simp only [f,face_shift,if_pos e]
      let r := (Record.unpack x).rotor i
      have a := (hasDerivAt_id (0:ℝ)).const_add (Record.angle r t)
      simpa only [u,g,Record.face,r,id_eq,add_zero,mul_one,mul_neg] using!
        (a.cos.const_mul (Real.tan r.wedge))
    · apply b.path (NativeRank.phase j) g f hg
      intro x _
      simp only [g,face_shift,if_pos e]
      let r := (Record.unpack x).rotor i
      have a := (hasDerivAt_id (0:ℝ)).const_add (Record.angle r t)
      simpa only [u,f,Record.face,r,id_eq,add_zero,mul_one] using!
        (a.sin.const_mul (Real.tan r.wedge))
  · simp only [if_neg e]
    constructor
    · apply b.frozen _ f hf
      intro x s
      simp only [f,face_shift,if_neg e,add_zero]
      rfl
    · apply b.frozen _ g hg
      intro x s
      simp only [g,face_shift,if_neg e,add_zero]
      rfl

def rotor (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :=
  Wedge.Cover.phase (imag K) (faceVar ψ k i)

theorem Frame.rotate (b : Frame ψ) (k : Fin 17) (i j : Fin 3) :
    (b.D (NativeRank.phase j)).D (rotor ψ k i) =
      if i = j then imag K * rotor ψ k i else 0 := by
  obtain ⟨x,y⟩ := b.variation k i j
  let δ := b.D (NativeRank.phase j)
  have z : δ.D (imag K) = 0 := b.scalar _ _
  unfold rotor Wedge.Cover.phase
  rw [δ.add,δ.mul,z,x,y,zero_mul,zero_add]
  split
  · rw [mul_add,← mul_assoc,isq]
    ring
  · ring

theorem Frame.norm (b : Frame ψ) (k : Fin 17) (i j : Fin 3) :
    (b.D (NativeRank.phase j)).D (dot (faceVar ψ k i) (faceVar ψ k i)) = 0 := by
  obtain ⟨x,y⟩ := b.variation k i j
  let δ := b.D (NativeRank.phase j)
  unfold dot
  rw [δ.add,δ.mul,δ.mul,x,y]
  split <;> ring

#print axioms Frame.variation
#print axioms Frame.rotate
#print axioms Frame.norm
end Wedge.Tangent
