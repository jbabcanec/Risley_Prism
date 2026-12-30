import PhysicalFoldVelocity
import Mathlib.Analysis.SpecialFunctions.Sqrt
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal
set_option maxHeartbeats 1600000

def Second (f : ℝ → Plane) (b x y : Plane) : Prop :=
  ∃ g : ℝ → Plane, g 0 = x ∧ HasDerivAt g y 0 ∧
    ∀ᶠ e in 𝓝 (0:ℝ), f e = b + e • g e

namespace Second
variable {f g : ℝ → Plane} {b x y c u v : Plane}

theorem val (h : Second f b x y) : f 0 = b := by
  obtain ⟨_,_,_,e⟩ := h
  simpa using e.self_of_nhds

theorem deriv (h : Second f b x y) : HasDerivAt f x 0 := by
  obtain ⟨r,r0,d,e⟩ := h
  have a := (hasDerivAt_const (0:ℝ) b).add (axis_slope d.continuousAt)
  rw [r0,zero_add] at a
  exact a.congr_of_eventuallyEq e

theorem add (h : Second f b x y) (k : Second g c u v) :
    Second (fun e => f e + g e) (b+c) (x+u) (y+v) := by
  obtain ⟨r,r0,dr,er⟩ := h
  obtain ⟨s,s0,ds,es⟩ := k
  refine ⟨fun e => r e + s e,congrArg₂ _ r0 s0,dr.add ds,?_⟩
  filter_upwards [er,es] with e hr hs
  rw [hr,hs,smul_add]
  abel

theorem congr (h : Second f b x y) (eq : g =ᶠ[𝓝 (0:ℝ)] f) : Second g b x y := by
  obtain ⟨r,hr,d,e⟩ := h
  exact ⟨r,hr,d,eq.trans e⟩

theorem mul {a : ℝ → ℝ} {r : ℝ} (h : Second f 0 x y)
    (da : HasDerivAt a r 0) :
    Second (fun e => a e • f e) 0 (a 0 • x) (a 0 • y + r • x) := by
  obtain ⟨s,s0,ds,es⟩ := h
  refine ⟨fun e => a e • s e,by simp only [s0],?_,?_⟩
  · have d := da.fun_smul ds
    rw [s0] at d
    exact d
  · filter_upwards [es] with e he
    rw [he,zero_add,zero_add,smul_comm]

theorem inside {a : ℝ → ℝ} (h : Second f 0 x y)
    (da : HasDerivAt a 0 0) (nz : a 0 ≠ 0) :
    Second (fun e => Terminal.inside (f e) (a e)) 0 ((a 0)⁻¹ • x) ((a 0)⁻¹ • y) := by
  have d := h.mul (da.fun_inv nz)
  simp only [neg_zero,zero_div,zero_smul,add_zero] at d
  apply d.congr
  apply Filter.Eventually.of_forall
  intro e
  ext <;> simp [Terminal.inside,div_eq_inv_mul]

theorem advance {a : ℝ → ℝ} {r : ℝ} (h : Second f b x y) (k : Second g 0 u v)
    (d : HasDerivAt a r 0) :
    Second (fun e => Terminal.advance (f e) (a e) (g e)) b
      (x + a 0 • u) (y + (a 0 • v + r • u)) := by
  have j := h.add (k.mul d)
  rw [add_zero] at j
  exact j
end Second

theorem dot_deriv {p q : ℝ → Plane} {x y : Plane}
    (dp : HasDerivAt p x 0) (dq : HasDerivAt q y 0) :
    HasDerivAt (fun e => dot (p e) (q e)) (dot x (q 0) + dot (p 0) y) 0 := by
  have fst {p : ℝ → Plane} {x : Plane} (d : HasDerivAt p x 0) :
      HasDerivAt (fun e => (p e).1) x.1 0 :=
    (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt.comp_hasDerivAt _ d
  have snd {p : ℝ → Plane} {x : Plane} (d : HasDerivAt p x 0) :
      HasDerivAt (fun e => (p e).2) x.2 0 :=
    (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt.comp_hasDerivAt _ d
  have h := ((fst dp).fun_mul (fst dq)).fun_add ((snd dp).fun_mul (snd dq))
  rw [add_add_add_comm] at h
  exact h

theorem axial_dot {p q : ℝ → Plane} {x y : Plane} (h : p 0 = 0) (k : q 0 = 0)
    (dp : HasDerivAt p x 0) (dq : HasDerivAt q y 0) :
    HasDerivAt (fun e => dot (p e) (q e)) 0 0 := by
  have d := dot_deriv dp dq
  simpa [dot,h,k] using d

#print axioms Second.deriv
#print axioms Second.advance
#print axioms Second.inside
#print axioms axial_dot
end Wedge.Fold.Physical
