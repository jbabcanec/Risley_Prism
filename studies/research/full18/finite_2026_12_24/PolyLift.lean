import PolyBase

/-! A simple real root persists in every neighborhood. Only continuity
in the parameter and openness in the scalar variable at the root are used. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology
open scoped BigOperators
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {p : E} {T : E → ℝ}


namespace Vertical

def slope (a : ℕ → E → ℝ) (i : ℕ) (x : E) := a (i+1) x * ((i+1 : ℕ) : ℝ)

omit [NormedAddCommGroup E] [NormedSpace ℝ E] in
theorem deriv_poly (a : ℕ → E → ℝ) (d : ℕ) (x : E) (z : ℝ) :
    HasStrictDerivAt (poly a (d+1) x) (poly (slope a) d x z) z := by
  have h : HasStrictDerivAt (poly a (d+1) x)
      (∑ i ∈ Finset.range (d+1), a i x * ((i : ℝ) * z ^ (i-1))) z :=
    HasStrictDerivAt.fun_sum (A:=fun i (w : ℝ) => a i x * w ^ i)
      (fun i _ => (hasStrictDerivAt_pow i z).const_mul (a i x))
  rw [Finset.sum_range_succ'] at h
  simp only [Nat.cast_zero,zero_mul,mul_zero,add_zero,Nat.add_sub_cancel] at h
  simpa only [poly,slope,mul_assoc] using h

theorem lift {x : E} {z : ℝ} {a : ℕ → E → ℝ} {d : ℕ}
    (ha : ∀ i ∈ Finset.range (d+1), AnalyticAt ℝ (a i) x)
    (root : poly a (d+1) x z = 0) (nz : poly (slope a) d x z ≠ 0)
    {S : Set (E × ℝ)} (s : S ∈ 𝓝 (x,z)) :
    ∀ᶠ y in 𝓝 x, ∃ w, (y,w) ∈ S ∧ poly a (d+1) y w = 0 := by
  obtain ⟨U,hu,V,hv,e⟩ := mem_nhds_prod_iff.mp s
  obtain ⟨l,r,hz,b⟩ := mem_nhds_iff_exists_Ioo_subset.mp hv
  let f := poly a (d+1)
  have opens : f x '' Ioo l r ∈ 𝓝 (0:ℝ) := by
    change poly a (d+1) x '' Ioo l r ∈ 𝓝 (0:ℝ)
    rw [← root, ← (deriv_poly a d x z).map_nhds_eq nz]
    exact image_mem_map (isOpen_Ioo.mem_nhds hz)
  obtain ⟨l',r',h0,g⟩ := mem_nhds_iff_exists_Ioo_subset.mp opens
  obtain ⟨u,lu,u0⟩ := exists_between h0.1
  obtain ⟨v,v0,vr⟩ := exists_between h0.2
  obtain ⟨w,hw,rfl⟩ := g (show u ∈ Ioo l' r' from ⟨lu,u0.trans h0.2⟩)
  obtain ⟨w',hw',rfl⟩ := g (show v ∈ Ioo l' r' from ⟨h0.1.trans v0,vr⟩)
  have cont (t : ℝ) : ContinuousAt (fun y => f y t) x := by
    apply AnalyticAt.continuousAt (𝕜:=ℝ)
    exact Finset.analyticAt_fun_sum (f:=fun i y => a i y * t ^ i) _
      (fun i hi => (ha i hi).mul analyticAt_const)
  filter_upwards [hu, (cont w).eventually_lt continuousAt_const u0,
    continuousAt_const.eventually_lt (cont w') v0] with y hy lo hi
  have c : Continuous (f y) := by unfold f poly; fun_prop
  obtain ⟨q,hq,eq⟩ := isPreconnected_Ioo.intermediate_value hw hw' c.continuousOn
    (show (0:ℝ) ∈ Icc (f y w) (f y w') from ⟨lo.le, hi.le⟩)
  exact ⟨q,e (show (y,q) ∈ U ×ˢ V from ⟨hy,b hq⟩),eq⟩

#print axioms deriv_poly
#print axioms lift
end Vertical
end Wedge.Local
