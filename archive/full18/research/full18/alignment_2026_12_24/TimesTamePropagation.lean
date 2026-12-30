import TimesTameChart
import TimesTameLocus

/-! A patch that is constant in time propagates through the analytic
nine-position branch. No analyticity of the prior boundary is needed. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

variable {x y : Parameters} {t s : ℝ} {I : Set ℝ}

def Window.box (a : Window τ x y t) := a.U ×ˢ a.V ×ˢ a.J

theorem Window.box_open (a : Window τ x y t) : IsOpen a.box :=
  a.ou.prod (a.ov.prod a.oj)

theorem Window.spread (a : Window τ x y t)
    (h : (interior (fiber (incidence P τ I) a.box s)).Nonempty) :
    s ∈ I ∩ a.J ∧ ∀ u ∈ a.U, s ∈ matchAt u (a.g u) := by
  let f := fun u => posn u s
  let g := fun u => posn (a.g u) s
  obtain ⟨z,hz⟩ := h
  obtain ⟨r,hE,hB⟩ := interior_subset hz
  have hj : s ∈ a.J := hB.2.2
  have af : AnalyticOnNhd ℝ f a.U := fun _ m => posn_analytic (a.rays _ m _ hj).1
  have ag : AnalyticOnNhd ℝ g a.U := fun z m =>
    (posn_analytic (a.rays z m _ hj).2).comp (a.analytic z m)
  have near : f =ᶠ[𝓝 z] g := by
    filter_upwards [mem_interior_iff_mem_nhds.mp hz] with u hu
    obtain ⟨v,e,b⟩ := hu
    have eq := a.right v b.2.1 u e.2.1.2.2.2.2.2
    change posn u s = posn (a.g u) s
    rw [eq]
    exact e.2.2.2.2
  have all := af.eqOn_of_preconnected_of_eventuallyEq ag a.connected hB.1 near
  exact ⟨⟨hE.1,hj⟩,fun u m => ⟨(a.rays _ m _ hj).1,(a.rays _ m _ hj).2,all m⟩⟩

theorem carrier_open {p : Trials} (ph : p ∈ locus τ (incidence P τ I))
    (pt : p ∈ carrier (incidence P τ I) t) :
    ∀ᶠ q in 𝓝 p, q ∈ locus τ (incidence P τ I) → q ∈ carrier (incidence P τ I) t := by
  let E := incidence P τ I
  have v := ph.1.2.2
  have h := ph.1.2.1
  obtain ⟨a⟩ := window h.2.2.2.1 h.2.2.2.2.1 h.2.2.2.2.2 ph.2.1.2 v.1 v.2.1
  have label := a.spread (P := P) (I := I) (pt a.box a.box_open a.near)
  obtain ⟨W,ow,m,inj⟩ := ph.2.2.1
  let tau (r : Trials) : Trials := (r.1,r.2.1,t)
  have ot : IsOpen (tau ⁻¹' W) := ow.preimage
    (continuous_fst.prodMk (continuous_snd.fst.prodMk continuous_const))
  let Z := a.box ∩ W ∩ tau ⁻¹' W
  have o : IsOpen Z := (a.box_open.inter ow).inter ot
  have tp : tau p = p := Prod.ext rfl (Prod.ext rfl (carrier_time pt).symm)
  have z : p ∈ Z := ⟨⟨a.near,m⟩,show tau p ∈ W by rwa [tp]⟩
  have force (r : Trials) (e : r ∈ E) (b : r ∈ Z) : r.2.2 = t := by
    have eq := a.right r.2.1 b.1.1.2.1 r.1 e.2.1.2.2.2.2.2
    have tie : t ∈ matchAt r.1 r.2.1 := by rw [← eq]; exact label.2 _ b.1.1.1
    have er : tau r ∈ E := ⟨label.1.1,e.2.1,tie⟩
    exact congrArg (fun u : Trials => u.2.2) (inj ⟨e,b.1.2⟩ ⟨er,b.2⟩ rfl)
  filter_upwards [o.eventually_mem z] with q hq
  intro l V ov mv
  apply (l.2.2.2 (Z ∩ V) (o.inter ov) ⟨hq,mv⟩).mono
  apply interior_mono
  rintro _ ⟨r,⟨e,b,d⟩,rfl⟩
  have eq := force r e b
  exact ⟨r.2.1,by rw [← eq]; exact ⟨e,d⟩⟩

#print axioms Window.spread
#print axioms carrier_open
end Wedge.Tame
