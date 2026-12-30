import GraphOptics
import FiniteChart

noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
variable {T F K : Type} [Field F] [Field K] [Algebra F K]
variable {ρ : (T → ℝ) →+* K} {x y : T → ℝ}

def Trig (F : Type) [Field F] [Algebra F K] (ρ : (T → ℝ) →+* K) (x : T → ℝ) :=
  A F ρ (fun t => Real.sin (x t)) ∧ A F ρ (fun t => Real.cos (x t))

theorem trig (h : A F ρ (fun t => Real.sin (x t))) : Trig F ρ x := by
  refine ⟨h,?_⟩
  apply IsAlgebraic.of_pow (n := 2) (by decide)
  let u := fun t => Real.cos (x t)
  let v := fun t => Real.sin (x t)
  have eq : u ^ 2 = 1 - v ^ 2 := by
    funext t
    exact eq_sub_of_add_eq (Real.cos_sq_add_sin_sq (x t))
  change IsAlgebraic F (ρ u ^ 2)
  rw [← map_pow,eq,map_sub,map_pow,map_one]
  exact IsAlgebraic.sub isAlgebraic_one (IsAlgebraic.pow h 2)

theorem Trig.add (h : Trig F ρ x) (k : Trig F ρ y) : Trig F ρ (fun t => x t + y t) := by
  apply trig
  simp only [Real.sin_add]
  exact (h.1.mul k.2).add (h.2.mul k.1)

theorem Trig.tan (h : Trig F ρ x) : A F ρ (fun t => Real.tan (x t)) := by
  simp only [Real.tan_eq_sin_div_cos]
  exact h.1.div h.2

theorem spin (r : T → Rotor)
    (w : Trig F ρ (fun t => (r t).wedge))
    (p : Trig F ρ (fun t => (r t).phase))
    (s : Trig F ρ (fun t => 2 * Real.pi / 20 * (r t).speed))
    (k : ℕ) : V F ρ (fun t => face (r t) (k/20)) := by
  have a : Trig F ρ (fun t => angle (r t) (k/20)) := by
    induction k with
    | zero => simpa only [angle,Nat.cast_zero,zero_div,mul_zero,zero_add] using p
    | succ k ih =>
      have eq : (fun t => angle (r t) ((↑(k+1 : ℕ) : ℝ)/20)) =
          fun t => angle (r t) (k/20) + 2 * Real.pi / 20 * (r t).speed := by
        funext t
        simp only [angle,Nat.cast_add,Nat.cast_one]
        ring
      rw [eq]
      exact ih.add s
  exact ⟨w.tan.mul a.2,w.tan.mul a.1⟩

set_option maxHeartbeats 1000000 in
theorem clockScreen (x : T → Native) (c : ∀ b : ℝ, A F ρ (fun _ => b))
    (w : ∀ i, Trig F ρ (fun t => ((x t).rotor i).wedge))
    (p : ∀ i, Trig F ρ (fun t => ((x t).rotor i).phase))
    (s : ∀ i, Trig F ρ (fun t => 2 * Real.pi / 20 * ((x t).rotor i).speed))
    (g : ∀ i, A F ρ (fun t => ((x t).rotor i).glass))
    (d : A F ρ (fun t => (x t).distance)) (gap : A F ρ (fun t => (x t).gap))
    (ax : Trig F ρ (fun t => (x t).beam.1)) (ay : Trig F ρ (fun t => (x t).beam.2))
    (off : V F ρ (fun t => (x t).offset)) (k : ℕ) :
    V F ρ (fun t => (snapshot (x t) (k/20)).screen) := by
  have u (i : Fin 3) := spin (fun t => (x t).rotor i) (w i) (p i) (s i) k
  have sl : V F ρ (fun t => slope (x t)) := ⟨ax.tan,ay.tan⟩
  exact algebraicScreen (s := fun t => snapshot (x t) (k/20)) c
    (off.advance (c 6) sl) (sl.inside ((c 1).add (sl.dot sl)).sqrt)
    (u 0) (u 1) (u 2) (g 0) (g 1) (g 2) gap d

#print axioms clockScreen
end Wedge.Graph
end

