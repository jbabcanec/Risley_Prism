import StackStage
import SpecLink

/-! A family of static scanners testing nondegeneracy of each internal
ray. At zero tilt all three incident momenta agree, with two nonzero
components. Small tilts in perpendicular azimuths preserve strictness. -/
noncomputable section
namespace Wedge.Graph.Probe
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
open Filter Topology
set_option maxHeartbeats 2600000
set_option maxRecDepth 5000

def src (t : ℝ) : Record.Parameters :=
  ![0,0,0,t,t,t,0,Real.pi/2,0,2,2,2,1,1,Real.pi/4,Real.pi/4,0,0]

def sample (k : Fin 17) (x : Record.Parameters) :=
  Record.snapshot (Record.unpack x) (Record.clock20 17 k)

def q : Plane := (1 / Real.sqrt 3,1 / Real.sqrt 3)

theorem norm_q : dot q q = 2 / 3 := by
  have e : Real.sqrt 3 * Real.sqrt 3 = 3 := by
    rw [← pow_two,Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 3)]
  simp only [dot,q,div_mul_div_comm,e]
  norm_num

theorem faces (k : Fin 17) (t : ℝ) :
    (sample k (src t)).u₁ = (Real.tan t,0) ∧
    (sample k (src t)).u₂ = (0,Real.tan t) ∧
    (sample k (src t)).u₃ = (Real.tan t,0) := by
  change Record.face ⟨0,t,0,2⟩ _ = _ ∧ Record.face ⟨0,t,Real.pi/2,2⟩ _ = _ ∧
    Record.face ⟨0,t,0,2⟩ _ = _
  simp [Record.face,Record.angle]

theorem flat (p : Plane) :
    let a : StageInput := ⟨p,q,(0,0),2,1⟩
    a.Strict ∧ a.Q = q := by
  let a : StageInput := ⟨p,q,(0,0),2,1⟩
  have air : 0 < a.air := by change 0 < 1 - dot q q; rw [norm_q]; norm_num
  have inside : 0 < a.glass := by change 0 < 2*2 - dot q q; rw [norm_q]; norm_num
  have hp : 0 < a.H := Real.sqrt_pos.mpr inside
  have entry : a.P = a.H := by simp [StageInput.P,a,dot]
  have D : a.D = 1 := by simp [StageInput.D,a,dot]
  have discr : a.discr = 1 / 3 := by
    rw [StageInput.discr,entry,D,StageInput.H,← pow_two,Real.sq_sqrt inside.le]
    change 2*2-dot q q-1*(2*2-1) = (1:ℝ)/3
    rw [norm_q]; norm_num
  have disc : 0 < a.discr := by rw [discr]; norm_num
  have z : a.Z = a.E := by rw [StageInput.Z,entry,D,div_one,sub_sub_cancel]
  have t : a.t = 0 := by simp [StageInput.t,a,dot]
  have h : a.Strict :=
    ⟨by change (0:ℝ) < 2; norm_num,zero_lt_one,air,inside,entry.symm ▸ hp,disc,
      z.symm ▸ Real.sqrt_pos.mpr disc,by rw [StageInput.innerLength,t]; norm_num,
      by rw [StageInput.outerLength,t,sub_zero]; exact zero_lt_one⟩
  exact ⟨h,by change a.Q = q; simp [StageInput.Q,a,advance]⟩

theorem origin (k : Fin 17) :
    let S := sample k (src 0)
    S.Strict ∧ S.one.q = q ∧ S.two.q = q ∧ S.three.q = q := by
  let S := sample k (src 0)
  have qi : S.q = q := by
    have v : Record.slope (Record.unpack (src 0)) = (1,1) := by
      change (Real.tan (Real.pi/4),Real.tan (Real.pi/4)) = _
      rw [Real.tan_pi_div_four]
    change Record.momentum (Record.unpack (src 0)) = q
    rw [Record.momentum,Record.lengthSq,v]
    norm_num [dot,inside,q]
  have fu : S.u₁ = (0,0) ∧ S.u₂ = (0,0) ∧ S.u₃ = (0,0) := by
    simpa only [Real.tan_zero] using faces k 0
  have a : S.one.Strict ∧ S.one.Q = q := by
    rw [Scanner.one,qi,fu.1]
    exact flat _
  have b : S.two.Strict ∧ S.two.Q = q := by
    rw [Scanner.two,a.2,fu.2.1]
    exact flat _
  have c : S.three.Strict ∧ S.three.Q = q := by
    rw [Scanner.three,b.2,fu.2.2]
    exact flat _
  exact ⟨⟨a.1,b.1,c.1⟩,qi,a.2,b.2⟩

theorem src_allowed : src 0 ∈ allowed := by
  have wp : Record.Principal 0 := ⟨by linarith [Real.pi_pos],by positivity⟩
  have bp : Record.Principal (Real.pi/4) := ⟨by linarith [Real.pi_pos],by linarith [Real.pi_pos]⟩
  refine ⟨⟨⟨?_,bp,bp⟩,fun k => (origin k).1⟩,?_⟩
  · intro i
    fin_cases i <;> exact wp
  · intro i
    fin_cases i <;> exact (by norm_num : (1:ℝ) < 2)

theorem src_continuous : Continuous src := by
  apply continuous_pi
  intro i
  fin_cases i <;> first | exact continuous_id | exact continuous_const

theorem input (k : Fin 17) {x : Record.Parameters} (h : x ∈ allowed) :
    StageInput.Inputs (fun z => (sample k z).one) x ∧
    StageInput.Inputs (fun z => (sample k z).two) x ∧
    StageInput.Inputs (fun z => (sample k z).three) x := by
  have a := Record.snapshotAnalytic (Record.unpackAnalytic x) h.1.chart (Record.clock20 17 k)
  have h₁ : StageInput.Inputs (fun z => (sample k z).one) x :=
    ⟨a.p,a.q,a.u₁,a.n₁,a.g⟩
  have u := StageInput.components h₁ (h.1.strict k).v₁
  have h₂ : StageInput.Inputs (fun z => (sample k z).two) x :=
    ⟨u.spot,u.Q,a.u₂,a.n₂,a.g⟩
  have v := StageInput.components h₂ (h.1.strict k).v₂
  exact ⟨h₁,h₂,v.spot,v.Q,a.u₃,a.n₃,a.d⟩

#print axioms norm_q
#print axioms faces
#print axioms flat
#print axioms origin
#print axioms src_allowed
#print axioms src_continuous
#print axioms input
end Wedge.Graph.Probe

noncomputable section
namespace Wedge.Graph.Probe
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
open Filter Topology
set_option maxHeartbeats 2600000
set_option maxRecDepth 5000

structure Regular (s : StageInput) : Prop where
  q2 : dot s.q s.q ≠ 0
  u2 : dot s.u s.u ≠ 0
  rq : dot s.r s.r ≠ dot s.u s.u
  qu : det s.q s.u ≠ 0

theorem tilts : ∀ᶠ t in 𝓝[>] (0:ℝ), Real.tan t ≠ 0 := by
  filter_upwards [self_mem_nhdsWithin,mem_nhdsWithin_of_mem_nhds
    (gt_mem_nhds (show (0:ℝ) < Real.pi/2 by positivity))] with t h lo
  exact (Real.tan_pos_of_pos_of_lt_pi_div_two h lo).ne'

theorem regular {s : Record.Parameters → StageInput}
    (a : StageInput.Inputs s (src 0)) (v : (s (src 0)).Strict) (eq : (s (src 0)).q = q)
    (face : (∀ t, (s (src t)).u = (Real.tan t,0)) ∨ (∀ t, (s (src t)).u = (0,Real.tan t))) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), Regular (s (src t)) := by
  have eq0 : (s (src 0)).u = (0,0) := by
    rcases face with h|h <;> simpa only [Real.tan_zero] using h 0
  have aq : AnalyticAt ℝ (fun x => dot (s x).q (s x).q) (src 0) := dotAnalytic a.q a.q
  have ar := (StageInput.components a v).r
  have diff := (dotAnalytic ar ar).sub (dotAnalytic a.u a.u)
  have xq : (s (src 0)).q.1 ≠ 0 := by rw [eq]; exact (by dsimp [q]; positivity)
  have yq : (s (src 0)).q.2 ≠ 0 := by rw [eq]; exact (by dsimp [q]; positivity)
  have x : ContinuousAt (fun t => (s (src t)).q.1) 0 :=
    (continuous_fst.continuousAt.comp a.q.continuousAt).comp src_continuous.continuousAt
  have y : ContinuousAt (fun t => (s (src t)).q.2) 0 :=
    (continuous_snd.continuousAt.comp a.q.continuousAt).comp src_continuous.continuousAt
  have nz : dot (s (src 0)).q (s (src 0)).q ≠ 0 := by rw [eq,norm_q]; norm_num
  have dr : dot (s (src 0)).r (s (src 0)).r - dot (s (src 0)).u (s (src 0)).u ≠ 0 := by
    rw [eq0,StageInput.r,eq]
    have h := (s (src 0)).Hpos v
    simp only [dot,inside,q,zero_mul,add_zero,sub_zero]
    positivity
  have ct : Tendsto src (𝓝[>] (0:ℝ)) (𝓝 (src 0)) :=
    src_continuous.continuousAt.continuousWithinAt
  filter_upwards [tilts,ct.eventually (aq.continuousAt.eventually_ne nz),
    ct.eventually (diff.continuousAt.eventually_ne dr),
    (x.eventually_ne xq).filter_mono nhdsWithin_le_nhds,
    (y.eventually_ne yq).filter_mono nhdsWithin_le_nhds] with t ht h1 h2 h3 h4
  refine ⟨h1,?_,sub_ne_zero.mp h2,?_⟩
  · rcases face with h|h <;> simp [h t,dot,ht]
  · rcases face with h|h <;> simp [h t,det,ht,h3,h4]

theorem test (k : Fin 17) :
    ∃ x ∈ allowed, Regular (sample k x).one ∧ Regular (sample k x).two ∧
      Regular (sample k x).three ∧ det (sample k x).one.u (sample k x).two.u ≠ 0 := by
  obtain ⟨h,a,b,c⟩ := origin k
  obtain ⟨A,B,C⟩ := input k src_allowed
  have u := regular A h.v₁ a (.inl fun t => (faces k t).1)
  have v := regular B h.v₂ b (.inr fun t => (faces k t).2.1)
  have w := regular C h.v₃ c (.inl fun t => (faces k t).2.2)
  have ok : ∀ᶠ t in 𝓝[>] (0:ℝ), src t ∈ allowed :=
    src_continuous.continuousAt.continuousWithinAt (allowed_open.mem_nhds src_allowed)
  obtain ⟨t,ha,hb,hc,hd,ht⟩ := (ok.and (u.and (v.and (w.and tilts)))).exists
  refine ⟨src t,ha,hb,hc,hd,?_⟩
  change det (sample k (src t)).u₁ (sample k (src t)).u₂ ≠ 0
  simp [(faces k t).1,(faces k t).2.1,det,ht]

#print axioms tilts
#print axioms regular
#print axioms test
end Wedge.Graph.Probe
