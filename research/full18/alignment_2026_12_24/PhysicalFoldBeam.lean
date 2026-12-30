import PhysicalFoldExpansion

/-! Preserve the distinction in incident momentum when passing
from the two fold branches to two open inverse charts. -/
noncomputable section
open Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000
set_option maxRecDepth 5000

def incident (x : Parameters) := (momentum (unpack x)).1

def SplitBeams (time : Fin 9 → ℝ) (B : ℝ) (regular : Parameters → Prop) : Prop :=
  ∃ V : Set Nine, IsOpen V ∧ V.Nonempty ∧ ∀ z ∈ V,
    ∃ x ∈ prior B ∩ domain time, ∃ y ∈ prior B ∩ domain time,
      incident x ≠ incident y ∧ Record.trace time x = z ∧ Record.trace time y = z ∧
      regular x ∧ regular y

variable {time : Fin 9 → ℝ} {B t : ℝ}

theorem incident_cont {x : Parameters} (hx : x ∈ domain time) :
    ContinuousAt incident x := by
  have a := Record.snapshotAnalytic (Record.unpackAnalytic x) hx.1 0
  exact a.q.continuousAt.fst

theorem split_beams (d : Function.Injective time) (hB : 0 < B)
    (ht : t*t = (disc:ℝ)) (h : Expansion time t) : SplitBeams time B (fun _ => True) := by
  obtain ⟨C,R,P,hc,hr,eq,h₁,h₂⟩ := h
  let ok := fun w : Full => allowed time B w ∧ residual time w =
    outputLinear time w.1.1 w.1.2 (C w) + (w.1.2^2 * w.1.1^9) • R w
  have valid : ∀ᶠ w in 𝓝 (center t), ok w := (allowed_near t time hB).and eq
  have pairs : ∀ᶠ p : Scales in 𝓝 0, Double (repaired d C R) ok p :=
    open_pairs ht valid (analytic_repaired d hc hr).hasStrictFDerivAt
      (repaired_spatial d hc hr h₁)
      (raw_to_projected ht (repaired_taylor d (series_taylor hc h₁ h₂)))
  have diag : Tendsto (fun v : ℝ => (v,v)) (𝓝[>] 0) (𝓝 (0:Scales)) :=
    (continuous_id.prodMk continuous_id).continuousAt.continuousWithinAt
  obtain ⟨e,⟨U,o,n,m⟩,he⟩ := ((diag.eventually pairs).and self_mem_nhdsWithin).exists
  have pe : 0 < e := he
  let decode := fun x => outputLinear time e e x + base time (e,e)
  have o' : IsOpenMap decode := output_open d pe.ne' pe.ne' _
  refine ⟨decode '' U,o' U o,n.image decode,?_⟩
  rintro z ⟨u,hu,rfl⟩
  obtain ⟨x,y,hx,hy,ne,ex,ey⟩ := m u hu
  have link (w : Coord) (hw : ok ((e,e),w)) :
      Record.trace time (pack ((e,e),w)) = decode (repaired d C R ((e,e),w)) := by
    unfold decode repaired
    rw [map_add,pad_inverse]
    exact sub_eq_iff_eq_add.mp hw.2
  refine ⟨pack ((e,e),x),⟨hx.1.2 pe pe,hx.1.1.1⟩,pack ((e,e),y),⟨hy.1.2 pe pe,hy.1.1.1⟩,
    ?_,(link _ hx).trans (congrArg decode ex),(link _ hy).trans (congrArg decode ey),
    trivial,trivial⟩
  unfold incident
  rw [beam hx.1.1.2,beam hy.1.1.2]
  exact fun a => ne (mul_left_cancel₀ pe.ne' a)

theorem regular_beams (h : SplitBeams time B (fun _ => True)) :
    SplitBeams time B (fun x => Function.Injective (fderiv ℝ (Record.trace time) x)) := by
  obtain ⟨U,ou,nu,m⟩ := h
  let T := Record.trace time '' {x ∈ domain time |
      ¬ Function.Injective (fderiv ℝ (Record.trace time) x)}
  have ns : ¬ U ⊆ T := by
    intro s
    have e := interior_maximal s ou
    rw [show interior T = ∅ from trace_critical_empty time] at e
    exact nu.ne_empty (eq_empty_of_subset_empty e)
  obtain ⟨z,hz,r⟩ := not_subset.mp ns
  obtain ⟨x,hx,y,hy,ne,ex,ey,_⟩ := m z hz
  have ix : Function.Injective (fderiv ℝ (Record.trace time) x) :=
    Classical.byContradiction fun bad => r ⟨x,⟨hx.2,bad⟩,ex⟩
  have iy : Function.Injective (fderiv ℝ (Record.trace time) y) :=
    Classical.byContradiction fun bad => r ⟨y,⟨hy.2,bad⟩,ey⟩
  obtain ⟨X,Y,ox,oy,ux,vy,dis⟩ := t2_separation ne
  have od := (prior_open B).inter (finiteChart time).1
  have first := regular_image (flatAnalytic time x hx.2) ((flat_regular hx.2).mpr ix)
    (inter_mem (od.mem_nhds hx) ((incident_cont hx.2).preimage_mem_nhds (ox.mem_nhds ux)))
  have last := regular_image (flatAnalytic time y hy.2) ((flat_regular hy.2).mpr iy)
    (inter_mem (od.mem_nhds hy) ((incident_cont hy.2).preimage_mem_nhds (oy.mem_nhds vy)))
  have same : flattened time x = flattened time y := congrArg coord (ex.trans ey.symm)
  rw [← same] at last
  have both := (coord.continuous.continuousAt (x := Record.trace time x)).eventually (first.and last)
  obtain ⟨W,sub,op,mem⟩ := mem_nhds_iff.mp both
  refine ⟨W,op,⟨_,mem⟩,?_⟩
  intro v wv
  obtain ⟨⟨a,⟨ha,ua⟩,ea,ra⟩,⟨b,⟨hb,vb⟩,eb,rb⟩⟩ := sub wv
  exact ⟨a,ha,b,hb,fun e => disjoint_left.mp dis ua (e.symm ▸ (show incident b ∈ Y from vb)),
    coord.injective ea,coord.injective eb,(flat_regular ha.2).mp ra,(flat_regular hb.2).mp rb⟩

#print axioms incident_cont
#print axioms split_beams
#print axioms regular_beams
end Wedge.Fold.Physical
