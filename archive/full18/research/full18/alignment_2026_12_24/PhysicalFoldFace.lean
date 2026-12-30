import PhysicalFoldContinuity
import PhysicalFoldNormalize
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 1800000
set_option maxRecDepth 5000

def aperture (w : Full) (i : Fin 3) := 1 - (w.1.2 * radial w i)^2

def rotated (w : Full) (i : Fin 3) (τ : ℝ) : Plane :=
  let z := w.1.1 * angular w i * τ
  (horizontal w i * Real.cos z - vertical w i * Real.sin z,
    horizontal w i * Real.sin z + vertical w i * Real.cos z)

def tilt (w : Full) (i : Fin 3) (τ : ℝ) : Plane :=
  let a := w.1.2 / gain w.2 i / Real.sqrt (aperture w i)
  (a * (rotated w i τ).1, a * (rotated w i τ).2)

theorem face_eq (w : Full) (i : Fin 3) (τ : ℝ)
    (hx : 0 < horizontal w i) (hg : 0 < gain w.2 i) (ha : 0 < aperture w i) :
    Record.face ((native w).rotor i) τ = tilt w i τ := by
  have hπ : (2*π : ℝ) ≠ 0 := by positivity
  have angle : Record.angle ((native w).rotor i) τ =
      w.1.1 * angular w i * τ + arctan (ratio w i) := by
    simp only [Record.angle,native,mul_div_cancel₀ _ hπ]
  rw [Record.face,angle]
  have tang : tan ((native w).rotor i).wedge =
      w.1.2 * radial w i / Real.sqrt (aperture w i) := Real.tan_arcsin _
  have nz : 0 < Real.sqrt (1 + ratio w i ^ 2) := by positivity
  have np := Real.sqrt_pos.mpr ha
  have slope : horizontal w i * ratio w i = vertical w i := mul_div_cancel₀ _ hx.ne'
  rw [tang,Real.cos_add,Real.sin_add,Real.cos_arctan,Real.sin_arctan]
  apply Prod.ext
  · change w.1.2 * (horizontal w i * Real.sqrt (1 + ratio w i ^ 2) / gain w.2 i) /
      Real.sqrt (aperture w i) * _ = _
    simp only [tilt,rotated]
    rw [← slope]
    field_simp
  · change w.1.2 * (horizontal w i * Real.sqrt (1 + ratio w i ^ 2) / gain w.2 i) /
      Real.sqrt (aperture w i) * _ = _
    simp only [tilt,rotated]
    rw [← slope]
    field_simp

variable (t : ℝ)
theorem aperture_pos (i : Fin 3) : 0 < aperture (center t) i := by simp [aperture,center]

theorem face_near (i : Fin 3) (τ : ℝ) :
    (fun w => tilt w i τ) =ᶠ[𝓝 (center t)] (fun w => Record.face ((native w).rotor i) τ) := by
  have ch : Continuous (fun w => horizontal w i) := by unfold horizontal; fun_prop
  have ca : ContinuousAt (fun w => aperture w i) (center t) := by
    have cr := radial_cont t i
    unfold aperture
    fun_prop
  filter_upwards [ch.continuousAt.eventually (lt_mem_nhds (horiz_pos t i)),
      (gain_cont t i).eventually (lt_mem_nhds (gain_pos t i)),
      ca.eventually (lt_mem_nhds (aperture_pos t i))] with w h g a
  exact (face_eq w i τ h g a).symm

theorem speed_analytic : AnalyticAt ℝ (fun w : Full => w.1.1) (center t) :=
  analyticAt_fst.comp analyticAt_fst
theorem scale_analytic : AnalyticAt ℝ (fun w : Full => w.1.2) (center t) :=
  analyticAt_snd.comp analyticAt_fst
theorem coordinate (i : Fin 18) : AnalyticAt ℝ (fun w : Full => w.2 i) (center t) := by
  apply (analyticAt_pi_iff (f := fun (j : Fin 18) (w : Full) => w.2 j)).mp
  exact analyticAt_snd

theorem const_analytic (a : ℝ) : AnalyticAt ℝ (fun _ : Full => a) (center t) := analyticAt_const

theorem gain_analytic (i : Fin 3) :
    AnalyticAt ℝ (fun w : Full => gain w.2 i) (center t) := by
  have h₁ : (center t).2 12 ≠ 0 := show (7/5:ℝ) ≠ 0 by norm_num
  have h₂ : (center t).2 13 ≠ 0 := show (3/2:ℝ) ≠ 0 by norm_num
  have a := (const_analytic t 3).div (coordinate t 12) h₁
  have b := (const_analytic t 3).div (coordinate t 13) h₂
  have ell : AnalyticAt ℝ (fun w : Full => lever w.2 i) (center t) := by
    unfold lever
    split_ifs
    · exact (coordinate t 15).add ((((const_analytic t 2).mul (coordinate t 14)).add a).add b)
    · exact (coordinate t 15).add ((coordinate t 14).add b)
    · exact (coordinate t 15).add (const_analytic t 0)
  exact ((coordinate t (idx i 11)).sub (const_analytic t 1)).mul ell

theorem face_analytic (i : Fin 3) (τ : ℝ) :
    AnalyticAt ℝ (fun w => Record.face ((native w).rotor i) τ) (center t) := by
  have x : AnalyticAt ℝ (fun w => horizontal w i) (center t) :=
    (const_analytic t 1).add ((scale_analytic t).mul (coordinate t (idx i 2)))
  have y : AnalyticAt ℝ (fun w => vertical w i) (center t) :=
    (const_analytic t _).add ((scale_analytic t).mul (coordinate t (idx i 5)))
  have r : AnalyticAt ℝ (fun w => ratio w i) (center t) := y.div x (horiz_pos t i).ne'
  have m : AnalyticAt ℝ (fun w => 1 + ratio w i ^ 2) (center t) :=
    (const_analytic t 1).add (r.pow 2)
  have rad : AnalyticAt ℝ (fun w => radial w i) (center t) :=
    (x.mul (sqrtAnalytic m (by positivity))).div (gain_analytic t i) (gain_pos t i).ne'
  have a : AnalyticAt ℝ (fun w => aperture w i) (center t) :=
    (const_analytic t 1).sub (((scale_analytic t).mul rad).pow 2)
  have b := ((scale_analytic t).div (gain_analytic t i) (gain_pos t i).ne').div
    (sqrtAnalytic a (aperture_pos t i)) (Real.sqrt_pos.mpr (aperture_pos t i)).ne'
  have z : AnalyticAt ℝ (fun w => w.1.1 * angular w i * τ) (center t) :=
    ((speed_analytic t).mul ((const_analytic t (freq i)).add
      ((scale_analytic t).mul (coordinate t (idx i 8))))).mul (const_analytic t τ)
  have c := Real.analyticAt_cos.comp z
  have s := Real.analyticAt_sin.comp z
  exact ((b.mul ((x.mul c).sub (y.mul s))).prod
    (b.mul ((x.mul s).add (y.mul c)))).congr (face_near t i τ)

#print axioms face_eq
#print axioms face_near
#print axioms face_analytic
end Wedge.Fold.Physical
