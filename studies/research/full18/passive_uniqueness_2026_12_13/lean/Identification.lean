import RankPersistence
import PhysicalReadout

/-!
Pass local readout identities to the entire connected domain. The input
is an analytic representation of each recovered quantity on one open
patch, with a common denominator. A competitor can be singular and can
initially have flat rotors. No assumption of local injectivity there.
This theorem does not construct the local identities.
-/
namespace Wedge.Identification
open Wedge.Readout Filter Topology

inductive Coordinate
  | first (i : Fin 3) (y : Bool)
  | following (i : Fin 3) (y : Bool)
  | index (i : Fin 3)
  | point (y : Bool)
  | slope (y : Bool)
  | distance
  | gap

abbrev Record17 := Fin 17 → ℝ × ℝ

variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {U : Set E}

structure ScannerMap (X : Type) where
  native : X → Native ℝ
  beam : X → Beam ℝ
  record : X → Record17

noncomputable section
def component (p : ℝ × ℝ) (y : Bool) := if y then p.2 else p.1

def read (C : Chart ℝ) (S : ScannerMap E) (x : E) : Coordinate → ℝ
  | .first i y => component (face C ((S.native x).rotor i)) y
  | .following i y => component (nextFace C ((S.native x).rotor i)) y
  | .index i => ((S.native x).rotor i).glass * ((S.native x).rotor i).glass
  | .point y => component (entry (S.native x) (S.beam x)) y
  | .slope y => component (S.beam x).r y
  | .distance => (S.native x).distance
  | .gap => (S.native x).gap

structure Admitted (C : Chart ℝ) (a : Native ℝ) (r : Beam ℝ) : Prop where
  speed : ∀ i, C.speedOK (a.rotor i).speed
  wedge : ∀ i, C.wedgeOK (a.rotor i).wedge
  phase : ∀ i, C.phaseOK (a.rotor i).phase
  positive : ∀ i, 0 < (a.rotor i).glass
  ray : ValidBeam r (a.rotor 0).glass
  x : C.beamOK a.beam.1
  y : C.beamOK a.beam.2
  tangent : (C.launch a.beam.1,C.launch a.beam.2) = r.s

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
theorem identify (S : ScannerMap E) (C : Chart ℝ) {a b : E}
    (ha : Physical C (S.native a) (S.beam a)) (hb : Admitted C (S.native b) (S.beam b))
    (equal : ∀ i, read C S a i = read C S b i) :
    S.native a = S.native b ∧ S.beam a = S.beam b := by
  have optics : SameOptics C (S.native a) (S.native b) (S.beam a) (S.beam b) :=
    ⟨fun i => Prod.ext (equal (.first i false)) (equal (.first i true)),
     fun i => Prod.ext (equal (.following i false)) (equal (.following i true)),
     fun i => equal (.index i),
     Prod.ext (equal (.point false)) (equal (.point true)),
     Prod.ext (equal (.slope false)) (equal (.slope true)),
     equal .distance, equal .gap⟩
  apply physicalReadout ha _ optics
  refine ⟨fun i => ⟨hb.speed i, hb.wedge i, hb.phase i, hb.positive i, ?_⟩,
    hb.ray, hb.x, hb.y, hb.tangent⟩
  rw [← optics.initial i]
  exact (ha.rotors i).active

/-- The patch hypotheses are explicit. No inverse polynomial or proof of
its identity on the passive record variety is silently supplied. -/
structure LocalFormulas (U : Set E) (S : ScannerMap E) (C : Chart ℝ) where
  P : Coordinate → Record17 → ℝ
  Q : Record17 → ℝ
  z : E
  hz : z ∈ U
  nz : Q (S.record z) ≠ 0
  analyticP : ∀ i, AnalyticOnNhd ℝ (P i ∘ S.record) U
  analyticQ : AnalyticOnNhd ℝ (Q ∘ S.record) U
  quantity : ∀ i, AnalyticOnNhd ℝ (fun x => read C S x i) U
  patch : ∀ i, ∀ᶠ x in 𝓝 z, P i (S.record x) = Q (S.record x) * read C S x i

theorem from_local_formulas (S : ScannerMap E) (C : Chart ℝ)
    (op : IsOpen U) (conn : IsPreconnected U) (h : LocalFormulas U S C) :
    let G := {x ∈ U | h.Q (S.record x) ≠ 0}
    IsOpen G ∧ U ⊆ closure G ∧
    ∀ a ∈ G, ∀ b ∈ U,
      Physical C (S.native a) (S.beam a) → Admitted C (S.native b) (S.beam b) →
      S.record a = S.record b → S.native a = S.native b ∧ S.beam a = S.beam b := by
  refine ⟨?_, ?_, ?_⟩
  · apply isOpen_iff_mem_nhds.mpr
    intro x hx
    have lim := (h.analyticQ x hx.1).continuousAt.tendsto
    exact (eventually_mem_set.mpr (op.mem_nhds hx.1)).and (lim.eventually_ne hx.2)
  · intro x hx
    rw [mem_closure_iff_frequently]
    by_contra bad
    have eq : (h.Q ∘ S.record) =ᶠ[𝓝 x] (fun _ => (0 : ℝ)) := by
      filter_upwards [op.mem_nhds hx, not_frequently.mp bad] with y hy no
      exact Classical.byContradiction fun ne => no ⟨hy,ne⟩
    exact h.nz (h.analyticQ.eqOn_of_preconnected_of_eventuallyEq
      analyticOnNhd_const conn hx eq h.hz)
  · intro a ha b hb pa pb e
    apply identify S C pa pb
    intro i
    exact Persistence.continue_readout S.record (fun x => read C S x i) (h.P i) h.Q
      conn (h.analyticP i) h.analyticQ (h.quantity i) h.hz (h.patch i) ha.1 hb e ha.2

#print axioms identify
#print axioms from_local_formulas
end
end Wedge.Identification
