import AnalyticStage
import Mathlib.RingTheory.AlgebraicIndependent.AlgebraicClosure

/-! Algebraicity of the transmitted spot. A field-valued evaluation of real
functions need not be point evaluation. The proof therefore uses identities
of functions, including the identities for total inverse and real square root. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Terminal

variable {T F K : Type} [Field F] [Field K] [Algebra F K]

def A (F : Type) [Field F] [Algebra F K] (ρ : (T → ℝ) →+* K) (x : T → ℝ) :=
  IsAlgebraic F (ρ x)

variable {ρ : (T → ℝ) →+* K} {x y : T → ℝ}

theorem A.add (h : A F ρ x) (k : A F ρ y) : A F ρ (fun t => x t + y t) := by
  change IsAlgebraic F (ρ (x + y))
  rw [map_add]
  exact IsAlgebraic.add h k

theorem A.mul (h : A F ρ x) (k : A F ρ y) : A F ρ (fun t => x t * y t) := by
  change IsAlgebraic F (ρ (x * y))
  rw [map_mul]
  exact IsAlgebraic.mul h k

theorem A.sub (h : A F ρ x) (k : A F ρ y) : A F ρ (fun t => x t - y t) := by
  change IsAlgebraic F (ρ (x - y))
  rw [map_sub]
  exact IsAlgebraic.sub h k

theorem evalInv (ρ : (T → ℝ) →+* K) (x : T → ℝ) : ρ x⁻¹ = (ρ x)⁻¹ := by
  have e (f : T → ℝ) : ρ f * ρ f⁻¹ * ρ f = ρ f := by
    rw [← map_mul, ← map_mul]
    congr 1
    funext t
    change f t * (f t)⁻¹ * f t = f t
    by_cases h : f t = 0
    · simp [h]
    · rw [mul_inv_cancel₀ h,one_mul]
  by_cases h : ρ x = 0
  · have eq := e x⁻¹
    rw [inv_inv,h,mul_zero,zero_mul] at eq
    rw [h,inv_zero,eq]
  · exact eq_inv_of_mul_eq_one_right (mul_right_cancel₀ h ((e x).trans (one_mul _).symm))

theorem A.div (h : A F ρ x) (k : A F ρ y) : A F ρ (fun t => x t / y t) := by
  change IsAlgebraic F (ρ (x / y))
  rw [div_eq_mul_inv,map_mul,evalInv,← div_eq_mul_inv]
  exact mem_algebraicClosure_iff.mp ((algebraicClosure F K).div_mem (mem_algebraicClosure_iff.mpr h) (mem_algebraicClosure_iff.mpr k))

theorem A.sqrt (h : A F ρ x) : A F ρ (fun t => Real.sqrt (x t)) := by
  let u := fun t => Real.sqrt (x t)
  have eq : (u ^ 2 - x) * u = 0 := by
    funext t
    change (Real.sqrt (x t) ^ 2 - x t) * Real.sqrt (x t) = 0
    rcases le_total 0 (x t) with h | h
    · rw [Real.sq_sqrt h,sub_self,zero_mul]
    · rw [Real.sqrt_eq_zero_of_nonpos h,mul_zero]
  have ev := congrArg ρ eq
  simp only [map_mul,map_sub,map_pow,map_zero,mul_eq_zero,sub_eq_zero] at ev
  change IsAlgebraic F (ρ u)
  rcases ev with e | e
  · apply IsAlgebraic.of_pow (n := 2) (by decide)
    rw [e]
    exact h
  · rw [e]
    exact isAlgebraic_zero

def V (F : Type) [Field F] [Algebra F K] (ρ : (T → ℝ) →+* K) (v : T → Plane) :=
  A F ρ (fun t => (v t).1) ∧ A F ρ (fun t => (v t).2)

variable {p q : T → Plane}

theorem V.dot (h : V F ρ p) (k : V F ρ q) :
    A F ρ (fun t => Wedge.Terminal.dot (p t) (q t)) :=
  (h.1.mul k.1).add (h.2.mul k.2)

theorem V.advance (h : V F ρ p) (d : A F ρ x) (k : V F ρ q) :
    V F ρ (fun t => Wedge.Terminal.advance (p t) (x t) (q t)) :=
  ⟨h.1.add (d.mul k.1), h.2.add (d.mul k.2)⟩

theorem V.inside (h : V F ρ p) (d : A F ρ x) :
    V F ρ (fun t => Wedge.Terminal.inside (p t) (x t)) :=
  ⟨h.1.div d,h.2.div d⟩

structure Inputs (F : Type) [Field F] [Algebra F K] (ρ : (T → ℝ) →+* K)
    (s : T → StageInput) : Prop where
  p : V F ρ (fun t => (s t).p)
  q : V F ρ (fun t => (s t).q)
  u : V F ρ (fun t => (s t).u)
  n : A F ρ (fun t => (s t).n)
  d : A F ρ (fun t => (s t).ell)

theorem algebraicStage {s : T → StageInput} (c : ∀ b : ℝ, A F ρ (fun _ => b))
    (h : Inputs F ρ s) : V F ρ (fun t => (s t).y) ∧ V F ρ (fun t => (s t).Q) := by
  have H : A F ρ (fun t => (s t).H) := ((h.n.mul h.n).sub (h.q.dot h.q)).sqrt
  have D : A F ρ (fun t => (s t).D) := (c 1).add (h.u.dot h.u)
  have P : A F ρ (fun t => (s t).P) := H.sub (h.u.dot h.q)
  have E : A F ρ (fun t => (s t).E) :=
    ((P.mul P).sub (D.mul ((h.n.mul h.n).sub (c 1)))).sqrt
  have Z : A F ρ (fun t => (s t).Z) := H.sub ((P.sub E).div D)
  have Q : V F ρ (fun t => (s t).Q) := h.q.advance (H.sub Z) h.u
  have r : V F ρ (fun t => (s t).r) := h.q.inside H
  have t : A F ρ (fun t => (s t).t) :=
    (h.u.dot (h.p.advance (c 3) r)).div ((c 1).sub (h.u.dot r))
  exact ⟨(h.p.advance ((c 3).add t) r).advance (h.d.sub t) (Q.inside Z),Q⟩

theorem algebraicScreen {s : T → Scanner} (c : ∀ b : ℝ, A F ρ (fun _ => b))
    (p : V F ρ (fun t => (s t).p)) (q : V F ρ (fun t => (s t).q))
    (u : V F ρ (fun t => (s t).u₁)) (v : V F ρ (fun t => (s t).u₂))
    (w : V F ρ (fun t => (s t).u₃)) (a : A F ρ (fun t => (s t).n₁))
    (b : A F ρ (fun t => (s t).n₂)) (e : A F ρ (fun t => (s t).n₃))
    (g : A F ρ (fun t => (s t).g)) (d : A F ρ (fun t => (s t).d)) :
    V F ρ (fun t => (s t).screen) := by
  have i := algebraicStage (s:=fun t => (s t).one) c ⟨p,q,u,a,g⟩
  have j := algebraicStage (s:=fun t => (s t).two) c ⟨i.1,i.2,v,b,g⟩
  exact (algebraicStage (s:=fun t => (s t).three) c ⟨j.1,j.2,w,e,d⟩).1

#print axioms algebraicStage
#print axioms algebraicScreen
end Wedge.Graph
end

