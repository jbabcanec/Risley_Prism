import StackWitness

/-! Generic nonvanishing in the embedded optical table follows by testing
a single real scanner at each tick and using faithfulness on analytic
functions. Neither the generic evaluation nor the embeddings are ordered. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Terminal Wedge.LastAxis Wedge.OpticalDescent Wedge.Witness
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000

variable {K : Type} [Field K]

structure StageGeneric (a : Stage K) : Prop where
  q2 : dot a.q a.q ≠ 0
  u2 : dot a.u a.u ≠ 0
  rq : dot a.r a.r ≠ dot a.u a.u
  qu : det a.q a.u ≠ 0

theorem generic_map_iff {F G L : Type} [Field F] [Field G] [Field L]
    [Algebra F G] [Algebra F L] (f : G →ₐ[F] L) (a : Stage G) :
    StageGeneric (mapStage f a) ↔ StageGeneric a := by
  have nz (x : G) : f x ≠ 0 ↔ x ≠ 0 := map_ne_zero_iff f f.injective
  have inj (x y : G) : f x ≠ f y ↔ x ≠ y := not_congr f.injective.eq_iff
  have eq : dot (mapStage f a).q (mapStage f a).q = f (dot a.q a.q) := by
    simp [mapStage,dot]
  have eu : dot (mapStage f a).u (mapStage f a).u = f (dot a.u a.u) := by
    simp [mapStage,dot]
  have er : dot (mapStage f a).r (mapStage f a).r = f (dot a.r a.r) := by
    simp [mapStage,Stage.r,inside,dot]
  have ed : det (mapStage f a).q (mapStage f a).u = f (det a.q a.u) := by
    simp [mapStage,det]
  constructor
  · rintro ⟨k,h,b,c⟩
    rw [eq,nz] at k
    rw [eu,nz] at h
    rw [er,eu,inj] at b
    rw [ed,nz] at c
    exact ⟨k,h,b,c⟩
  · intro h
    exact ⟨by rw [eq,nz]; exact h.q2,by rw [eu,nz]; exact h.u2,
      by rw [er,eu,inj]; exact h.rq,by rw [ed,nz]; exact h.qu⟩

theorem det_map_iff {F G L : Type} [Field F] [Field G] [Field L]
    [Algebra F G] [Algebra F L] (f : G →ₐ[F] L) (a b : Stage G) :
    det (mapStage f a).u (mapStage f b).u ≠ 0 ↔ det a.u b.u ≠ 0 := by
  have e : det (mapStage f a).u (mapStage f b).u = f (det a.u b.u) := by
    simp [mapStage,det]
  rw [e,map_ne_zero_iff f f.injective]

variable [Algebra ℂ K] {ψ : (ChartPt → ℂ) →ₐ[ℂ] K}

theorem analytic_nonzero (faith : Specialization.Faithful ψ)
    (v : Record.Parameters → ℝ) (a : AnalyticOnNhd ℝ v allowed)
    {x : Record.Parameters} (hx : x ∈ allowed) (nz : v x ≠ 0) :
    realEval ψ (fun t => v t.val) ≠ 0 := by
  intro vanish
  have cast : AnalyticOnNhd ℝ (fun y => (v y : ℂ)) allowed :=
    fun y hy => (Complex.ofRealCLM.analyticAt (v y)).comp (f := v) (a y hy)
  exact nz (Complex.ofReal_eq_zero.mp (faith _ cast vanish x hx))

theorem det_analytic {u v : Record.Parameters → Plane} {y : Record.Parameters}
    (hu : AnalyticAt ℝ u y) (hv : AnalyticAt ℝ v y) :
    AnalyticAt ℝ (fun z => det (u z) (v z)) y := by
  exact ((analyticAt_fst.comp hu).mul (analyticAt_snd.comp hv)).sub
    ((analyticAt_snd.comp hu).mul (analyticAt_fst.comp hv))

theorem evaluated_generic (faith : Specialization.Faithful ψ)
    (s : Record.Parameters → StageInput)
    (a : ∀ y ∈ allowed, StageInput.Inputs s y)
    (v : ∀ y ∈ allowed, (s y).Strict)
    {x : Record.Parameters} (hx : x ∈ allowed) (test : Probe.Regular (s x)) :
    StageGeneric (evalStage ψ (fun t => s t.val)) := by
  let ρ := realEval ψ
  have add (x y : ChartPt → ℝ) : ρ (fun t => x t + y t) = ρ x + ρ y := map_add ρ x y
  have sub (x y : ChartPt → ℝ) : ρ (fun t => x t - y t) = ρ x - ρ y := map_sub ρ x y
  have mul (x y : ChartPt → ℝ) : ρ (fun t => x t * y t) = ρ x * ρ y := map_mul ρ x y
  have nn (g : Record.Parameters → ℝ) (ag : AnalyticOnNhd ℝ g allowed)
      (n : g x ≠ 0) : ρ (fun t => g t.val) ≠ 0 := analytic_nonzero faith _ ag hx n
  have q2 := nn (fun y => dot (s y).q (s y).q)
    (fun y hy => dotAnalytic (a y hy).q (a y hy).q) test.q2
  have u2 := nn (fun y => dot (s y).u (s y).u)
    (fun y hy => dotAnalytic (a y hy).u (a y hy).u) test.u2
  have qu := nn (fun y => det (s y).q (s y).u)
    (fun y hy => det_analytic (a y hy).q (a y hy).u) test.qu
  have rq := nn (fun y => dot (s y).r (s y).r - dot (s y).u (s y).u)
    (fun y hy => by
      have hr := (StageInput.components (a y hy) (v y hy)).r
      exact (dotAnalytic hr hr).sub (dotAnalytic (a y hy).u (a y hy).u))
    (sub_ne_zero.mpr test.rq)
  simp only [dot,det,add,sub,mul] at q2 u2 rq qu
  refine ⟨q2,u2,?_,qu⟩
  rw [evalSlope]
  exact sub_ne_zero.mp rq

theorem embedded_generic (faith : Specialization.Faithful ψ)
    {L : Type} [Field L] [Algebra (observations ψ) L]
    (f : (liftField ψ) →ₐ[observations ψ] L) (k : Fin 17) :
    StageGeneric (liftTick f (lifted ψ k)).a ∧ StageGeneric (liftTick f (lifted ψ k)).b ∧
    StageGeneric (liftTick f (lifted ψ k)).c ∧
    det (liftTick f (lifted ψ k)).a.u (liftTick f (lifted ψ k)).b.u ≠ 0 := by
  obtain ⟨x,hx,ta,tb,tc,td⟩ := Probe.test k
  have cvt (a : Stage (liftField ψ)) (h : StageGeneric (mapStage (liftField ψ).val a)) :
      StageGeneric (mapStage f a) :=
    (generic_map_iff f a).mpr ((generic_map_iff (liftField ψ).val a).mp h)
  refine ⟨cvt (lifted ψ k).a ?_,cvt (lifted ψ k).b ?_,cvt (lifted ψ k).c ?_,?_⟩
  · exact evaluated_generic faith (fun y => (Probe.sample k y).one)
      (fun _ h => (Probe.input k h).1) (fun _ h => (h.1.strict k).v₁) hx ta
  · exact evaluated_generic faith (fun y => (Probe.sample k y).two)
      (fun _ h => (Probe.input k h).2.1) (fun _ h => (h.1.strict k).v₂) hx tb
  · exact evaluated_generic faith (fun y => (Probe.sample k y).three)
      (fun _ h => (Probe.input k h).2.2) (fun _ h => (h.1.strict k).v₃) hx tc
  · apply (det_map_iff f (lifted ψ k).a (lifted ψ k).b).mpr
    apply (det_map_iff (liftField ψ).val (lifted ψ k).a (lifted ψ k).b).mp
    have e := analytic_nonzero faith
      (fun y => det (Probe.sample k y).one.u (Probe.sample k y).two.u)
      (fun _ h => det_analytic (Probe.input k h).1.u (Probe.input k h).2.1.u) hx td
    have sub (x y : ChartPt → ℝ) :
        realEval ψ (fun t => x t - y t) = realEval ψ x - realEval ψ y :=
      map_sub (realEval ψ) x y
    have mul (x y : ChartPt → ℝ) :
        realEval ψ (fun t => x t * y t) = realEval ψ x * realEval ψ y :=
      map_mul (realEval ψ) x y
    simp only [det,sub,mul] at e
    exact e

#print axioms generic_map_iff
#print axioms det_map_iff
#print axioms analytic_nonzero
#print axioms det_analytic
#print axioms evaluated_generic
#print axioms embedded_generic
end Wedge.Graph
