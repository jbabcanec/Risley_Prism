import FoldHeight

/-! Local chart conditions imply open ambiguity as soon as a single
central fiber has a strict extremum. The other inputs need no specified
second derivatives. -/
noncomputable section
open Set Filter Topology
namespace Wedge.Fold

variable {P : Type} [TopologicalSpace P]
variable (F : P × Coord → Coord) (allowed : P × Coord → Prop)
    (g : P × Coord → Coord) (s : ℝ)

theorem from_extremum {w : P × Coord} (nz : s ≠ 0)
    (good : ∀ᶠ v in 𝓝 w, chartGood F allowed g v ∧ ContinuousAt g v)
    (crit : ∀ᶠ t in 𝓝 (0:ℝ), t ≠ 0 → height g s w 0 < height g s w t) :
    ∀ᶠ p in 𝓝 w.1, Double F allowed p := by
  let add : ((P × Coord) × ℝ) → P × Coord := fun z => (z.1.1,z.1.2 + z.2 • axis)
  have ad : Continuous add :=
    continuous_fst.fst.prodMk (continuous_fst.snd.add (continuous_snd.smul continuous_const))
  have h : ∀ᶠ z in 𝓝 (w,(0:ℝ)), chartGood F allowed g (add z) ∧ ContinuousAt g (add z) := by
    have u : ∀ᶠ v in 𝓝 (add (w,0)), chartGood F allowed g v ∧ ContinuousAt g v := by
      simpa only [add,zero_smul,add_zero] using good
    exact (ad.continuousAt (x := (w,(0:ℝ)))).eventually u
  obtain ⟨S,hs,V,hv,all⟩ := mem_nhds_prod_iff.mp h
  obtain ⟨ε,ep,b⟩ := Metric.mem_nhds_iff.mp (inter_mem hv crit)
  obtain ⟨r,rp,rb⟩ := exists_between ep
  have loc (t : ℝ) (ht : t ∈ Icc (-r) r) : t ∈ Metric.ball (0:ℝ) ε := by
    rw [Metric.mem_ball,Real.dist_eq,sub_zero]
    exact (abs_le.mpr ht).trans_lt rb
  have mn : -r < 0 := neg_neg_of_pos rp
  have q (v : P × Coord) (vs : v ∈ S) (t : ℝ) (ht : t ∈ Icc (-r) r) :=
    all (show (v,t) ∈ S ×ˢ V from ⟨vs,(b (loc t ht)).1⟩)
  have tcont (v : P × Coord) (vs : v ∈ S) (t : ℝ) (ht : t ∈ Icc (-r) r) :
      ContinuousAt (fun z : (P × Coord) × ℝ => height g s z.1 z.2) (v,t) := by
    have ct := (q v vs t ht).2.comp (ad.continuousAt (x := (v,t)))
    exact continuousAt_const.mul
      (continuous_snd.continuousAt.sub ((continuous_apply (16:Idx)).continuousAt.comp ct))
  apply endpoint F allowed g s rp nz
  · exact lt_min ((b (loc (-r) ⟨le_rfl,mn.le.trans rp.le⟩)).2 mn.ne)
      ((b (loc r ⟨mn.le.trans rp.le,le_rfl⟩)).2 rp.ne')
  · intro t ht
    exact (tcont w (mem_of_mem_nhds hs) t ht).comp (f := fun v : P × Coord => (v,t))
      (continuousAt_id.prodMk continuousAt_const)
  · filter_upwards [hs] with v vs
    refine ⟨?_,fun t ht => (q v vs t ht).1⟩
    intro t ht
    exact ((tcont v vs t ht).comp (f := fun u : ℝ => (v,u))
      (continuousAt_const.prodMk continuousAt_id)).continuousWithinAt

#print axioms from_extremum
end Wedge.Fold
