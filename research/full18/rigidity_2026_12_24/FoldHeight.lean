import FoldChart

/-! An open target set for the perturbed family in the original eighteen
output coordinates. The sign multiplier handles either fold orientation. -/
noncomputable section
open Set Filter Topology
namespace Wedge.Fold

variable {P : Type} [TopologicalSpace P]
variable (F : P × Coord → Coord) (allowed : P × Coord → Prop)
    (g : P × Coord → Coord) (s : ℝ)

def Double (p : P) : Prop :=
  ∃ V : Set Coord, IsOpen V ∧ V.Nonempty ∧ ∀ z ∈ V, ∃ x y,
    allowed (p,x) ∧ allowed (p,y) ∧ x 16 ≠ y 16 ∧ F (p,x) = z ∧ F (p,y) = z

def height (g : P × Coord → Coord) (s : ℝ) (w : P × Coord) (t : ℝ) : ℝ := s * (t - g (w.1,w.2 + t • axis) 16)

def chartGood (w : P × Coord) :=
  allowed (w.1,g w) ∧ F (w.1,g w) + shift (g w) = w.2

theorem endpoint {w : P × Coord} {r : ℝ} (hr : 0 < r) (nz : s ≠ 0)
    (ls : height g s w 0 < min (height g s w (-r)) (height g s w r))
    (ct : ∀ t ∈ Icc (-r) r, ContinuousAt (fun v => height g s v t) w)
    (ok : ∀ᶠ v in 𝓝 w, ContinuousOn (height g s v) (Icc (-r) r) ∧
      ∀ t ∈ Icc (-r) r, chartGood F allowed g (v.1,v.2+t • axis)) :
    ∀ᶠ p in 𝓝 w.1, Double F allowed p := by
  obtain ⟨k,a,b⟩ := exists_between ls
  have mn : -r < 0 := neg_neg_of_pos hr
  have low := (ct 0 ⟨mn.le,hr.le⟩).eventually (gt_mem_nhds a)
  have high1 := (ct (-r) ⟨le_rfl,mn.le.trans hr.le⟩).eventually
    (lt_mem_nhds (lt_min_iff.mp b).1)
  have high2 := (ct r ⟨mn.le.trans hr.le,le_rfl⟩).eventually
    (lt_mem_nhds (lt_min_iff.mp b).2)
  have h := low.and (high1.and (high2.and ok))
  obtain ⟨S,hs,V,hv,hprod⟩ := mem_nhds_prod_iff.mp h
  let offset := (k/s) • axis
  filter_upwards [hs] with p hp
  refine ⟨(fun z : Coord => z-offset) ⁻¹' interior V,
    isOpen_interior.preimage (continuous_id.sub continuous_const),⟨w.2+offset,?_⟩,?_⟩
  · change w.2+offset-offset ∈ interior V
    rw [add_sub_cancel_right]
    exact mem_interior_iff_mem_nhds.mpr hv
  intro z hz
  let u := z-offset
  have ⟨lt,gl,gr,c,good⟩ := hprod (show (p,u) ∈ S ×ˢ V from ⟨hp,interior_subset hz⟩)
  have cl : ContinuousOn (height g s (p,u)) (Icc (-r) 0) :=
    c.mono (Icc_subset_Icc le_rfl hr.le)
  have cr : ContinuousOn (height g s (p,u)) (Icc 0 r) :=
    c.mono (Icc_subset_Icc mn.le le_rfl)
  obtain ⟨a,⟨al,ar⟩,ea⟩ := intermediate_value_Icc' mn.le cl
    (show k ∈ Icc _ _ from ⟨lt.le,gl.le⟩)
  obtain ⟨b,⟨bl,br⟩,eb⟩ := intermediate_value_Icc hr.le cr
    (show k ∈ Icc _ _ from ⟨lt.le,gr.le⟩)
  let x (t : ℝ) := g (p,u+t • axis)
  have use (t : ℝ) (h : t ∈ Icc (-r) r) (e : height g s (p,u) t = k) :
      allowed (p,x t) ∧ F (p,x t) = z ∧ t - x t 16 = k/s := by
    obtain ⟨ga,ge⟩ := good t h
    change F (p,x t) + (x t 16) • axis = u + t • axis at ge
    have zz : t - x t 16 = k/s := (eq_div_iff nz).mpr ((mul_comm _ s).trans e)
    refine ⟨ga,?_,zz⟩
    rw [eq_sub_iff_add_eq.mpr ge,add_sub_assoc,← sub_smul,zz]
    exact sub_add_cancel _ _
  obtain ⟨ax,ay,az⟩ := use a ⟨al,ar.trans hr.le⟩ ea
  obtain ⟨bx,by',bz⟩ := use b ⟨mn.le.trans bl,br⟩ eb
  have ar' : a < 0 := ar.lt_of_ne (fun h => lt.ne (h ▸ ea))
  exact ⟨x a,x b,ax,bx,fun h => by linarith,ay,by'⟩

#print axioms endpoint
end Wedge.Fold
