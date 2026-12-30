import Mathlib.Analysis.Real.Sqrt
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.Linarith

/-! Open ambiguity in coordinates with seventeen independent outputs.
The two graph heights need to straddle the center at the limiting
parameter only. Uniform derivative estimates away from it are unnecessary.
The last output may be negated when the center is a maximum. -/
open Set Filter Topology
namespace Wedge.Fold

variable {P Y : Type} [TopologicalSpace P] [TopologicalSpace Y]
variable (F : P → Y → ℝ → ℝ) {p : P} {y : Y} {r : ℝ}

def Ambiguous (p : P) (r : ℝ) : Prop :=
  ∃ U : Set (Y × ℝ), IsOpen U ∧ U.Nonempty ∧ ∀ z ∈ U,
    ∃ a ∈ Ioo (-r) 0, ∃ b ∈ Ioo 0 r, F p z.1 a = z.2 ∧ F p z.1 b = z.2

theorem persistence (hr : 0 < r)
    (h : F p y 0 < min (F p y (-r)) (F p y r))
    (ct : ∀ t ∈ Icc (-r) r, ContinuousAt (fun q : P × Y => F q.1 q.2 t) (p,y))
    (rays : ∀ᶠ q : P × Y in 𝓝 (p,y), ContinuousOn (F q.1 q.2) (Icc (-r) r)) :
    ∀ᶠ q in 𝓝 p, Ambiguous F q r := by
  obtain ⟨a,ha,am⟩ := exists_between h
  obtain ⟨b,ab,bm⟩ := exists_between am
  have mn : -r < 0 := neg_neg_of_pos hr
  have low := (ct 0 ⟨mn.le,hr.le⟩).eventually (gt_mem_nhds ha)
  have high1 := (ct (-r) ⟨le_rfl,mn.le.trans hr.le⟩).eventually
    (lt_mem_nhds (lt_min_iff.mp bm).1)
  have high2 := (ct r ⟨mn.le.trans hr.le,le_rfl⟩).eventually
    (lt_mem_nhds (lt_min_iff.mp bm).2)
  have all := low.and (high1.and (high2.and rays))
  obtain ⟨S,hs,V,hv,hprod⟩ := mem_nhds_prod_iff.mp all
  filter_upwards [hs] with q hq
  refine ⟨interior V ×ˢ Ioo a b,isOpen_interior.prod isOpen_Ioo,
    ⟨(y,(a+b)/2),mem_interior_iff_mem_nhds.mpr hv,by constructor <;> linarith⟩,?_⟩
  rintro ⟨u,v⟩ ⟨hu,hl,hh⟩
  have ⟨l,h₁,h₂,c⟩ := hprod (show (q,u) ∈ S ×ˢ V from ⟨hq,interior_subset hu⟩)
  have lt : F q u 0 < v := lt_trans l hl
  have gl : v < F q u (-r) := lt_trans hh h₁
  have gr : v < F q u r := lt_trans hh h₂
  have cl : ContinuousOn (F q u) (Icc (-r) 0) :=
    c.mono (Icc_subset_Icc le_rfl hr.le)
  have cr : ContinuousOn (F q u) (Icc 0 r) :=
    c.mono (Icc_subset_Icc mn.le le_rfl)
  obtain ⟨s,⟨sl,sr⟩,es⟩ := intermediate_value_Icc' mn.le cl (show v ∈ Icc _ _ from ⟨lt.le,gl.le⟩)
  obtain ⟨t,⟨tl,tr⟩,et⟩ := intermediate_value_Icc hr.le cr (show v ∈ Icc _ _ from ⟨lt.le,gr.le⟩)
  refine ⟨s,⟨sl.lt_of_ne ?_,sr.lt_of_ne ?_⟩,t,⟨tl.lt_of_ne ?_,tr.lt_of_ne ?_⟩,es,et⟩
  · intro e; rw [← e] at es; exact gl.ne es.symm
  · intro e; rw [e] at es; exact lt.ne es
  · intro e; rw [← e] at et; exact lt.ne et
  · intro e; rw [e] at et; exact gr.ne et.symm

/-- A quadratic remainder with positive coefficient at the center gives
the two strict endpoint comparisons on some smaller interval. -/
theorem quadratic {R : ℝ} (hr : 0 < R) (g : ℝ → ℝ)
    (positive : 0 < g 0) (cg : ContinuousAt g 0)
    (form : ∀ᶠ t in 𝓝 (0:ℝ), F p y t - F p y 0 = t^2*g t)
    (ct : ∀ t ∈ Icc (-R) R, ContinuousAt (fun q : P × Y => F q.1 q.2 t) (p,y))
    (rays : ∀ᶠ q : P × Y in 𝓝 (p,y), ContinuousOn (F q.1 q.2) (Icc (-R) R)) :
    ∃ r ∈ Ioo 0 R, ∀ᶠ q in 𝓝 p, Ambiguous F q r := by
  have conditions := form.and (cg.eventually (lt_mem_nhds positive))
  obtain ⟨ε,ep,good⟩ := Metric.mem_nhds_iff.mp conditions
  obtain ⟨r,rp,rb⟩ := exists_between (lt_min hr ep)
  obtain ⟨small,near⟩ := lt_min_iff.mp rb
  have sub : Icc (-r) r ⊆ Icc (-R) R := Icc_subset_Icc (neg_le_neg small.le) small.le
  have greater (t : ℝ) (h : |t| = r) : F p y 0 < F p y t := by
    have mem : t ∈ Metric.ball (0:ℝ) ε := by
      rwa [Metric.mem_ball,Real.dist_eq,sub_zero,h]
    obtain ⟨eq,pos⟩ := good mem
    have tn : t ≠ 0 := abs_pos.mp (h.symm ▸ rp)
    exact sub_pos.mp (eq.symm ▸ mul_pos (sq_pos_of_ne_zero tn) pos)
  refine ⟨r,⟨rp,small⟩,persistence F rp ?_ (fun t ht => ct t (sub ht))
    (rays.mono fun _ h => h.mono sub)⟩
  exact lt_min (greater _ (by rw [abs_neg,abs_of_pos rp])) (greater _ (abs_of_pos rp))

omit [TopologicalSpace P] in
/-- Undo the chart and output normalizations. The interpretation of
admission and the quantity distinguishing preimages is left to the
caller. Only the coordinates in the two open half intervals are used. -/
theorem physical_pair {X Z : Type} [TopologicalSpace Z]
    (step : Ambiguous F p r) (readout : X → Z)
    (admissible : X → Prop) (beam : X → ℝ)
    (lift : Y → ℝ → X) (decode : Y × ℝ → Z) (op : IsOpenMap decode)
    (good : ∀ u t, t ∈ Ioo (-r) r →
      admissible (lift u t) ∧ readout (lift u t) = decode (u,F p u t))
    (dist : ∀ u a b, a ∈ Ioo (-r) 0 → b ∈ Ioo 0 r → beam (lift u a) ≠ beam (lift u b)) :
    ∃ V : Set Z, IsOpen V ∧ V.Nonempty ∧ ∀ z ∈ V, ∃ x y,
      admissible x ∧ admissible y ∧ x ≠ y ∧ beam x ≠ beam y ∧
      readout x = z ∧ readout y = z := by
  obtain ⟨U,ou,nu,pre⟩ := step
  refine ⟨decode '' U,op U ou,nu.image decode,?_⟩
  rintro _ ⟨⟨u,v⟩,mem,rfl⟩
  obtain ⟨a,ha,b,hb,ea,eb⟩ := pre (u,v) mem
  have ne := dist u a b ha hb
  obtain ⟨ga,ra⟩ := good u a ⟨ha.1,ha.2.trans (hb.1.trans hb.2)⟩
  obtain ⟨gb,rb⟩ := good u b ⟨(ha.1.trans ha.2).trans hb.1,hb.2⟩
  refine ⟨_,_,ga,gb,fun eq => ne (congrArg beam eq),ne,?_,?_⟩
  · exact ra.trans (congrArg (fun k => decode (u,k)) ea)
  · exact rb.trans (congrArg (fun k => decode (u,k)) eb)

#print axioms quadratic
#print axioms persistence
#print axioms physical_pair
end Wedge.Fold
