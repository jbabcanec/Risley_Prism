import PhasePlanes

/-!
Two active angles on a real strip. The second strip parameter is unrestricted.
All angle coordinates are in radians. The proof constructs an open set of
active coordinates, with the passive coordinate free to change.
-/
namespace PhaseScan
open Set
noncomputable section

/-- Exactly two active slots, with independent projected velocities. -/
def TwoActiveRank (a b c : Glass) (u v : Motor) : Prop :=
  (a.active ∧ b.active ∧ ¬c.active ∧ u.1 * v.2.1 - v.1 * u.2.1 ≠ 0) ∨
  (a.active ∧ c.active ∧ ¬b.active ∧ u.1 * v.2.2 - v.1 * u.2.2 ≠ 0) ∨
  (b.active ∧ c.active ∧ ¬a.active ∧ u.2.1 * v.2.2 - v.2.1 * u.2.2 ≠ 0)

/-- Cramer's rule for the projection of the strip. Only its bounded
coordinate needs an open restriction on the inverse. -/
theorem strip_open_pair (s t a b c d : ℝ) (h : a * d - b * c ≠ 0) :
    ∃ B : Set XY, (interior B).Nonempty ∧
      ∀ w ∈ B, ∃ z : XY, z.1 ∈ Icc (0:ℝ) 1 ∧
        w.1 = s + z.1 * a + z.2 * b ∧ w.2 = t + z.1 * c + z.2 * d := by
  let f := fun w : XY => ((w.1 - s) * d - b * (w.2 - t)) / (a * d - b * c)
  let g := fun w : XY => (a * (w.2 - t) - (w.1 - s) * c) / (a * d - b * c)
  let B := f ⁻¹' Ioo (0:ℝ) 1
  have cf : Continuous f :=
    (((continuous_fst.sub continuous_const).mul continuous_const).sub
      (continuous_const.mul (continuous_snd.sub continuous_const))).div_const _
  have ho : IsOpen B := isOpen_Ioo.preimage cf
  refine ⟨B, ?_, ?_⟩
  · rw [ho.interior_eq]
    refine ⟨(s + a / 2, t + c / 2), ?_⟩
    have hm : f (s + a / 2, t + c / 2) = 1 / 2 := by
      dsimp [f]
      rw [div_eq_iff h]
      ring
    change f (s + a / 2, t + c / 2) ∈ Ioo (0:ℝ) 1
    rw [hm]
    norm_num
  · intro w hw
    change f w ∈ Ioo (0:ℝ) 1 at hw
    have hf : f w * (a * d - b * c) = (w.1 - s) * d - b * (w.2 - t) :=
      div_mul_cancel₀ _ h
    have hg : g w * (a * d - b * c) = a * (w.2 - t) - (w.1 - s) * c :=
      div_mul_cancel₀ _ h
    refine ⟨(f w, g w), ⟨hw.1.le, hw.2.le⟩, ?_, ?_⟩
    · change w.1 = s + f w * a + g w * b
      apply mul_right_cancel₀ h
      linear_combination -a * hf - b * hg
    · change w.2 = t + f w * c + g w * d
      apply mul_right_cancel₀ h
      linear_combination -c * hf - d * hg

private theorem strip_restrict {θ : Motor → ℝ} {J : Motor → XY} (h : Follows θ J)
    {i j : Motor} {f : XY → ℝ} (he : ∀ w, θ (phaseChart 0 i j w) = f w) :
    Follows f (fun w => J (phaseChart 0 i j w)) := by
  have hc : Continuous (phaseChart 0 i j) := continuous_iff_continuousAt.mpr
    fun x => (phaseChart_analytic _ _ _ x (mem_univ x)).continuousAt
  obtain ⟨A, K, hA, hK, H⟩ := h
  exact ⟨A ∘ phaseChart 0 i j, K, hA.comp hc, fun w => hK _, fun w => by
    simpa only [Function.comp_apply, he] using H (phaseChart 0 i j w)⟩

private theorem strip_pair {F : Motor → XY} (hF : AnalyticOnNhd ℝ F univ)
    {U : Set Motor} {s u v i j : Motor} {θ ψ : Motor → ℝ}
    (hi : Follows θ (fun t => fderiv ℝ F t i))
    (hj : Follows ψ (fun t => fderiv ℝ F t j))
    (ei : ∀ w, θ (phaseChart 0 i j w) = w.1)
    (ej : ∀ w, ψ (phaseChart 0 i j w) = w.2)
    (hs : ∀ z : XY, z.1 ∈ Icc (0:ℝ) 1 → phaseChart s u v z ∈ U)
    (hr : θ u * ψ v - θ v * ψ u ≠ 0)
    (hm : ∀ w z : XY, w.1 = θ s + z.1 * θ u + z.2 * θ v →
      w.2 = ψ s + z.1 * ψ u + z.2 * ψ v →
      F (phaseChart 0 i j w) = F (phaseChart s u v z)) :
    interior (F '' U) ≠ ∅ := by
  obtain ⟨B, hB, hpre⟩ := strip_open_pair (θ s) (ψ s) (θ u) (θ v) (ψ u) (ψ v) hr
  have hchart := two_angle_chart hF hB (strip_restrict hi ei) (strip_restrict hj ej)
  have sub : (F ∘ phaseChart 0 i j) '' B ⊆ F '' U := by
    rintro _ ⟨w, hw, rfl⟩
    obtain ⟨z, hz, h₁, h₂⟩ := hpre w hw
    exact ⟨_, hs z hz, (hm w z h₁ h₂).symm⟩
  exact fun he => hchart (Set.eq_empty_of_subset_empty ((interior_mono sub).trans_eq he))

/-- Independent projected velocities in the two active slots force an
open screen patch. The other slot may still impose clearance conditions. -/
theorem snell_strip_interior {a b c : Glass}
    (ha : a.admissible) (hb : b.admissible) (hc : c.admissible)
    {x : BeamState} (hx : len x.q ≤ 0.05)
    (cols : (a.active → Follows (fun t : Motor => t.1)
        (fun t => fderiv ℝ (rayScreen a b c x) t e₁)) ∧
      (b.active → Follows (fun t : Motor => t.2.1)
        (fun t => fderiv ℝ (rayScreen a b c x) t e₂)) ∧
      (c.active → Follows (fun t : Motor => t.2.2)
        (fun t => fderiv ℝ (rayScreen a b c x) t e₃)))
    {s u v : Motor} {U : Set Motor}
    (hs : ∀ z : XY, z.1 ∈ Icc (0:ℝ) 1 → phaseChart s u v z ∈ U)
    (hr : TwoActiveRank a b c u v) :
    interior (rayScreen a b c x '' U) ≠ ∅ := by
  have hF := snell_analytic ha hb hc hx
  rcases hr with ⟨h₁,h₂,hn,h⟩ | ⟨h₁,h₃,hn,h⟩ | ⟨h₂,h₃,hn,h⟩
  · refine strip_pair hF (cols.1 h₁) (cols.2.1 h₂) ?_ ?_ hs h ?_
    · intro w
      simp [phaseChart,e₁,e₂]
    · intro w
      simp [phaseChart,e₁,e₂]
    · intro w z hw hz
      refine active_coordinates ha hb hc hx _ _ ?_ ?_ (fun hc' => (hn hc').elim)
      · intro _
        simpa [phaseChart,e₁,e₂] using hw
      · intro _
        simpa [phaseChart,e₁,e₂] using hz
  · refine strip_pair hF (cols.1 h₁) (cols.2.2 h₃) ?_ ?_ hs h ?_
    · intro w
      simp [phaseChart,e₁,e₃]
    · intro w
      simp [phaseChart,e₁,e₃]
    · intro w z hw hz
      refine active_coordinates ha hb hc hx _ _ ?_ (fun hb' => (hn hb').elim) ?_
      · intro _
        simpa [phaseChart,e₁,e₃] using hw
      · intro _
        simpa [phaseChart,e₁,e₃] using hz
  · refine strip_pair hF (cols.2.1 h₂) (cols.2.2 h₃) ?_ ?_ hs h ?_
    · intro w
      simp [phaseChart,e₂,e₃]
    · intro w
      simp [phaseChart,e₂,e₃]
    · intro w z hw hz
      refine active_coordinates ha hb hc hx _ _ (fun ha' => (hn ha').elim) ?_ ?_
      · intro _
        simpa [phaseChart,e₂,e₃] using hw
      · intro _
        simpa [phaseChart,e₂,e₃] using hz

end
end PhaseScan

#print axioms PhaseScan.strip_open_pair
#print axioms PhaseScan.snell_strip_interior
