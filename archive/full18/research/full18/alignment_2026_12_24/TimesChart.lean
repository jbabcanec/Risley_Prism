import ArbitraryConnected
import NineLocal

/-! Joint variation of sample times and native parameters. Each slice
at fixed times is connected and contains the same flat scanners. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Filter Topology Real Wedge.Terminal Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000
set_option maxRecDepth 3500

section Snapshot
variable {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] {x : X}
variable {v : X → Record.Native}

private theorem tangent {f : X → ℝ} (h : AnalyticAt ℝ f x) (p : Principal (f x)) :
    AnalyticAt ℝ (fun y => tan (f y)) x := by
  have hs := Real.analyticAt_sin.comp h
  have hc := Real.analyticAt_cos.comp h
  have e : (fun y => tan (f y)) = ((Real.sin ∘ f)/(Real.cos ∘ f)) := by
    funext y
    exact Real.tan_eq_sin_div_cos _
  rw [e]
  exact hs.div hc (Real.cos_pos_of_mem_Ioo p).ne'

theorem movingSnapshot (h : Inputs v x) (p : Chart (v x)) {t : X → ℝ} (ht : AnalyticAt ℝ t x) :
    Scanner.Inputs (fun y => snapshot (v y) (t y)) x := by
  have k (c : ℝ) : AnalyticAt ℝ (fun _ : X => c) x := analyticAt_const
  have hs : AnalyticAt ℝ (fun y => slope (v y)) x :=
    (tangent h.ax p.ax).prod (tangent h.ay p.ay)
  have hl : AnalyticAt ℝ (fun y => lengthSq (v y)) x := (k 1).add (dotAnalytic hs hs)
  have hm : AnalyticAt ℝ (fun y => momentum (v y)) x :=
    insideAnalytic hs (sqrtAnalytic hl (lengthPos (v x))) (Real.sqrt_pos.2 (lengthPos (v x))).ne'
  have hu (i : Fin 3) : AnalyticAt ℝ (fun y => face ((v y).rotor i) (t y)) x := by
    have a : AnalyticAt ℝ (fun y => angle ((v y).rotor i) (t y)) x :=
      (((k (2*π)).mul (h.speed i)).mul ht).add (h.phase i)
    have w := tangent (h.tilt i) (p.wedge i)
    exact (w.mul (Real.analyticAt_cos.comp a)).prod (w.mul (Real.analyticAt_sin.comp a))
  exact ⟨advanceAnalytic h.offset (k 6) hs,hm, hu 0,hu 1,hu 2,
    h.index 0,h.index 1,h.index 2,h.spacing,h.distance⟩


end Snapshot

abbrev Times := Fin 9 → ℝ
abbrev Joint := Times × Parameters
def jointDomain : Set Joint := {p | p.2 ∈ openNine p.1}
def jointTrace (p : Joint) := trace p.1 p.2

theorem joint_chart (p : Joint) (hp : p ∈ jointDomain) :
    AnalyticAt ℝ jointTrace p ∧ ∀ᶠ q in 𝓝 p, q ∈ jointDomain := by
  let v := unpack ∘ (Prod.snd : Joint → Parameters)
  have c : Inputs v p := by
    have h := unpackAnalytic p.2
    exact ⟨fun i => (h.speed i).comp analyticAt_snd,fun i => (h.tilt i).comp analyticAt_snd,
      fun i => (h.phase i).comp analyticAt_snd,fun i => (h.index i).comp analyticAt_snd,
      h.distance.comp analyticAt_snd,h.spacing.comp analyticAt_snd,h.ax.comp analyticAt_snd,
      h.ay.comp analyticAt_snd,h.offset.comp analyticAt_snd⟩
  have time (i : Fin 9) : AnalyticAt ℝ (fun q : Joint => q.1 i) p :=
    (analyticAt_pi_iff (f := fun (k : Fin 9) (q : Joint) => q.1 k)).mp analyticAt_fst i
  have a (i : Fin 9) := movingSnapshot c hp.1.chart (time i)
  constructor
  · exact AnalyticAt.pi (f := fun i q => (snapshot (v q) (q.1 i)).screen)
      (fun i => Scanner.screenAnalytic (a i) (hp.1.strict i))
  · have strict : ∀ᶠ q in 𝓝 p, ∀ i, (snapshot (v q) (q.1 i)).Strict :=
      Filter.eventually_all.mpr fun i => (Scanner.tripleAnalytic (a i) (hp.1.strict i)).2
    have index : ∀ᶠ q in 𝓝 p, ∀ i, 1 < ((v q).rotor i).glass :=
      Filter.eventually_all.mpr fun i => continuousAt_const.eventually_lt
        (c.index i).continuousAt (hp.2 i)
    filter_upwards [chartNear c hp.1.chart,strict,index] with q w r n
    exact ⟨⟨w,r⟩,n⟩

theorem joint_open : IsOpen jointDomain :=
  isOpen_iff_mem_nhds.mpr fun p hp => (joint_chart p hp).2

theorem flat_center : ∃ z : Parameters, ∀ τ : Times, z ∈ openNine τ := by
  obtain ⟨t,h⟩ := Wedge.Witness.center_inside.exists
  have q : Wedge.Witness.center t ∈ openNine (clock20 9) := Wedge.Nine.subsetNine h
  obtain ⟨z,hz,_⟩ := reaches_flat (fun {_} => shrink_openNine) q
  exact ⟨z,fun _ => flat_subset (fun {_} => flat_openNine) hz⟩

theorem joint_connected : IsPreconnected jointDomain := by
  obtain ⟨z,hz⟩ := flat_center
  let S : Set Joint := univ ×ˢ {z}
  have a : IsPreconnected S := isPreconnected_univ.prod isPreconnected_singleton
  apply isPreconnected_of_forall ((0:Times),z)
  rintro ⟨τ,x⟩ hx
  let T : Set Joint := {τ} ×ˢ openNine τ
  have b : IsPreconnected T := isPreconnected_singleton.prod preconnected
  refine ⟨S ∪ T,?_,Or.inl ⟨mem_univ _,rfl⟩,Or.inr ⟨rfl,hx⟩,
    IsPreconnected.union (τ,z) ⟨mem_univ _,rfl⟩ ⟨rfl,hz τ⟩ a b⟩
  rintro ⟨σ,y⟩ (⟨_,h⟩|⟨h,g⟩)
  · change y = z at h
    subst y
    exact hz σ
  · change σ = τ at h
    subst σ
    exact g

#print axioms joint_chart
#print axioms joint_open
#print axioms joint_connected
end Wedge.Arbitrary
