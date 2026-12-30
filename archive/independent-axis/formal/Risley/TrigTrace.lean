import Risley.RationalEnclosure
import Mathlib.Tactic.FieldSimp

namespace Risley.RationalEnclosure

instance (a b c : Ball) : Decidable (AddOK a b c) := by unfold AddOK; infer_instance
instance (a b c : Ball) : Decidable (MulOK a b c) := by unfold MulOK; infer_instance
instance (a c : Ball) : Decidable (NegOK a c) := by unfold NegOK; infer_instance
instance (a c : Ball) : Decidable (InvOK a c) := by unfold InvOK; infer_instance
instance (a c : Ball) : Decidable (SqrtOK a c) := by unfold SqrtOK; infer_instance
instance (a b c : Ball) : Decidable (LiftOK a b c) := by unfold LiftOK; infer_instance
instance (x : ℚ) (c : Ball) : Decidable (SinSmallOK x c) := by
  unfold SinSmallOK; infer_instance
instance (x : ℚ) (c : Ball) : Decidable (CosSmallOK x c) := by
  unfold CosSmallOK; infer_instance

/-- One certified double-angle operation, with explicit intermediate balls. -/
structure DoubleStep where
  ss : Ball
  cc : Ball
  sc : Ball
  negativeSS : Ball
  sine : Ball
  cosine : Ball
  deriving Repr

def DoubleStep.Valid (d : DoubleStep) (s c : Ball) : Prop :=
  MulOK s s d.ss ∧ MulOK c c d.cc ∧ MulOK s c d.sc ∧
  NegOK d.ss d.negativeSS ∧ AddOK d.sc d.sc d.sine ∧
  AddOK d.cc d.negativeSS d.cosine

instance (d : DoubleStep) (s c : Ball) : Decidable (d.Valid s c) := by
  unfold DoubleStep.Valid
  infer_instance

theorem DoubleStep.sound (d : DoubleStep) (s c : Ball) (x : ℝ)
    (hs : s.Mem (Real.sin x)) (hc : c.Mem (Real.cos x)) (h : d.Valid s c) :
    d.sine.Mem (Real.sin (2*x)) ∧ d.cosine.Mem (Real.cos (2*x)) := by
  have hss := mul_sound s s d.ss _ _ hs hs h.1
  have hcc := mul_sound c c d.cc _ _ hc hc h.2.1
  have hsc := mul_sound s c d.sc _ _ hs hc h.2.2.1
  have hneg := neg_sound d.ss d.negativeSS _ hss h.2.2.2.1
  have hsout := add_sound d.sc d.sc d.sine _ _ hsc hsc h.2.2.2.2.1
  have hcout := add_sound d.cc d.negativeSS d.cosine _ _ hcc hneg h.2.2.2.2.2
  constructor
  · convert hsout using 1
    rw [Real.sin_two_mul]
    ring
  · convert hcout using 1
    rw [Real.cos_two_mul']
    ring

def traceCheck (s c : Ball) : List DoubleStep → Bool
  | [] => true
  | d :: tail => decide (d.Valid s c) && traceCheck d.sine d.cosine tail

def traceResult (s c : Ball) : List DoubleStep → Ball × Ball
  | [] => (s,c)
  | d :: tail => traceResult d.sine d.cosine tail

theorem trace_sound (steps : List DoubleStep) (s c : Ball) (x : ℝ)
    (hs : s.Mem (Real.sin x)) (hc : c.Mem (Real.cos x))
    (h : traceCheck s c steps = true) :
    (traceResult s c steps).1.Mem (Real.sin ((2:ℝ)^steps.length*x)) ∧
    (traceResult s c steps).2.Mem (Real.cos ((2:ℝ)^steps.length*x)) := by
  induction steps generalizing s c x with
  | nil => simpa [traceResult] using And.intro hs hc
  | cons d tail ih =>
    have hh : d.Valid s c ∧ traceCheck d.sine d.cosine tail = true := by
      simpa [traceCheck] using h
    have hd := d.sound s c x hs hc hh.1
    have ht := ih d.sine d.cosine (2*x) hd.1 hd.2 hh.2
    simpa [traceResult, pow_succ, mul_assoc, mul_comm, mul_left_comm] using ht

structure TrigCertificate where
  seedSine : Ball
  seedCosine : Ball
  steps : List DoubleStep
  deriving Repr

def TrigCertificate.seed (t : TrigCertificate) (x : ℚ) : ℚ := x / 2^t.steps.length

def TrigCertificate.check (t : TrigCertificate) (x : ℚ) : Bool :=
  decide (SinSmallOK (t.seed x) t.seedSine) &&
  decide (CosSmallOK (t.seed x) t.seedCosine) &&
  traceCheck t.seedSine t.seedCosine t.steps

def TrigCertificate.result (t : TrigCertificate) : Ball × Ball :=
  traceResult t.seedSine t.seedCosine t.steps

theorem TrigCertificate.sound (t : TrigCertificate) (x : ℚ)
    (h : t.check x = true) :
    t.result.1.Mem (Real.sin (x:ℝ)) ∧ t.result.2.Mem (Real.cos (x:ℝ)) := by
  have hh : (SinSmallOK (t.seed x) t.seedSine ∧ CosSmallOK (t.seed x) t.seedCosine) ∧
      traceCheck t.seedSine t.seedCosine t.steps = true := by simpa [check] using h
  have hs := sin_small_sound (t.seed x) t.seedSine hh.1.1
  have hc := cos_small_sound (t.seed x) t.seedCosine hh.1.2
  have ht := trace_sound t.steps t.seedSine t.seedCosine (t.seed x : ℝ) hs hc hh.2
  have he : (2:ℝ)^t.steps.length * (t.seed x : ℝ) = (x:ℝ) := by
    simp only [seed, Rat.cast_div, Rat.cast_pow, Rat.cast_ofNat]
    field_simp
  simpa only [he, result] using ht

end Risley.RationalEnclosure
