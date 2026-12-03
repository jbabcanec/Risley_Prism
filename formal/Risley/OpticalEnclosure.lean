import Risley.OpticalExpr
import Risley.TrigTrace

/-! Proof-carrying interval evaluation of the optical expression language.
The producer supplies rational balls and elementary arithmetic proofs.
The soundness theorem checks both value containment and strict branch guards.
No floating-point or elementary-function oracle is used in this theorem. -/

namespace Risley.OpticalEnclosure
open Risley.OpticalExpr
open Risley.RationalEnclosure
open Risley.UniformRecovery

def WidenOK (a b : Ball) : Prop := |a.mid-b.mid|+a.rad ≤ b.rad
instance (a b : Ball) : Decidable (WidenOK a b) := by unfold WidenOK; infer_instance

theorem widen_sound (a b : Ball) (x : ℝ) (ha : a.Mem x) (h : WidenOK a b) : b.Mem x := by
  have hc : |(a.mid : ℝ)-b.mid|+a.rad ≤ b.rad := by exact_mod_cast h
  have ht := abs_sub_le x (a.mid : ℝ) (b.mid : ℝ)
  unfold Ball.Mem at *
  linarith

inductive Certified {n : ℕ} (box : Fin n → Ball) : Expr n → Ball → Prop where
  | input (i : Fin n) : Certified box (.var i) (box i)
  | rational (q : ℚ) : Certified box (.rat q) ⟨q,0⟩
  | pi : Certified box .pi piBall
  | widen {e a} (b : Ball) : Certified box e a → WidenOK a b → Certified box e b
  | add {e f a b} (c : Ball) : Certified box e a → Certified box f b →
      AddOK a b c → Certified box (.add e f) c
  | neg {e a} (c : Ball) : Certified box e a → NegOK a c → Certified box (.neg e) c
  | mul {e f a b} (c : Ball) : Certified box e a → Certified box f b →
      MulOK a b c → Certified box (.mul e f) c
  | inv {e a} (c : Ball) : Certified box e a → InvOK a c → Certified box (.inv e) c
  | sqrt {e a} (c : Ball) : Certified box e a → SqrtOK a c →
      0 < a.mid-a.rad → Certified box (.sqrt e) c
  | sin {e a} (c : Ball) (t : TrigCertificate) : Certified box e a →
      t.check a.mid = true → LiftOK a t.result.1 c → Certified box (.sin e) c
  | cos {e a} (c : Ball) (t : TrigCertificate) : Certified box e a →
      t.check a.mid = true → LiftOK a t.result.2 c → Certified box (.cos e) c

theorem Certified.sound {n : ℕ} {box : Fin n → Ball} {e : Expr n} {b : Ball}
    (cert : Certified box e b) (x : Vec n) (hx : ∀ i, (box i).Mem (x i)) :
    e.Guard x ∧ b.Mem (e.eval x) := by
  induction cert with
  | input i => exact ⟨trivial,hx i⟩
  | rational q => exact ⟨trivial,by simp [Ball.Mem, Expr.eval]⟩
  | pi => exact ⟨trivial,pi_sound⟩
  | widen b _ h ih => exact ⟨ih.1,widen_sound _ _ _ ih.2 h⟩
  | add c _ _ h ih₁ ih₂ => exact ⟨⟨ih₁.1,ih₂.1⟩,add_sound _ _ _ _ _ ih₁.2 ih₂.2 h⟩
  | neg c _ h ih => exact ⟨ih.1,neg_sound _ _ _ ih.2 h⟩
  | mul c _ _ h ih₁ ih₂ => exact ⟨⟨ih₁.1,ih₂.1⟩,mul_sound _ _ _ _ _ ih₁.2 ih₂.2 h⟩
  | @inv e a c _ h ih =>
    have hlo : (0 : ℝ) < (a.mid : ℝ)-a.rad := by exact_mod_cast h.1
    have hv := abs_le.mp ih.2
    exact ⟨⟨ih.1,by linarith⟩,inv_sound a c _ ih.2 h⟩
  | @sqrt e a c _ h hp ih =>
    have hlo : (0 : ℝ) < (a.mid : ℝ)-a.rad := by exact_mod_cast hp
    have hv := abs_le.mp ih.2
    exact ⟨⟨ih.1,by linarith⟩,sqrt_sound a c _ ih.2 h⟩
  | sin c t _ ht h ih =>
    exact ⟨ih.1,sin_lift_sound _ _ _ _ ih.2 (t.sound _ ht).1 h⟩
  | cos c t _ ht h ih =>
    exact ⟨ih.1,cos_lift_sound _ _ _ _ ih.2 (t.sound _ ht).2 h⟩

/-- Optical smoothness follows from a checked enclosure, including its guards. -/
theorem Certified.hasFDerivAt {n : ℕ} {box : Fin n → Ball} {e : Expr n} {b : Ball}
    (cert : Certified box e b) (x : Vec n) (hx : ∀ i, (box i).Mem (x i)) :
    HasFDerivAt e.eval (e.derivative x) x :=
  e.hasFDerivAt x (cert.sound x hx).1

end Risley.OpticalEnclosure
