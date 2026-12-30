import SnellDerivative
import PhasePlanes

/-! Identification of the three angular columns as Fréchet derivatives. -/
namespace PhaseScan
open Real Set
noncomputable section

theorem snell_frechet_columns {a b c : Glass} (ha : a.admissible)
    (hb : b.admissible) (hc : c.admissible) {v : BeamState} (hv : len v.q ≤ 0.05)
    (w : Motor) :
    let y := a.trace v w.1
    let z := b.trace y w.2.1
    let P := a.startP v w.1
    let T := a.startT v.q w.1
    let J := fderiv ℝ (rayScreen a b c v) w
    J e₁ = (a.r * a.k v.q w.1) • c.propP z w.2.2 (b.propP y w.2.1 P T) (b.propT y.q w.2.1 T) ∧
    J e₂ = (b.r * b.k y.q w.2.1) • c.propP z w.2.2 (b.startP y w.2.1) (b.startT y.q w.2.1) ∧
    J e₃ = (c.r * c.k z.q w.2.2) • c.startP z w.2.2 := by
  obtain ⟨s,t,u⟩ := w
  have h := fun w => (snell_analytic ha hb hc hv w (mem_univ w)).differentiableAt.hasFDerivAt
  obtain ⟨a₁,a₂,a₃⟩ := snell_screen_columns ha hb hc hv s t u
  have d₁ : HasDerivAt (fun x => (x,t,u)) e₁ s :=
    (hasDerivAt_id' s).prodMk (hasDerivAt_const s (t,u))
  have d₂ : HasDerivAt (fun x => (s,x,u)) e₂ t :=
    (hasDerivAt_const t s).prodMk ((hasDerivAt_id' t).prodMk (hasDerivAt_const t u))
  have d₃ : HasDerivAt (fun x => (s,t,x)) e₃ u :=
    (hasDerivAt_const u s).prodMk ((hasDerivAt_const u t).prodMk (hasDerivAt_id' u))
  have b₁ := ((h ((fun x => (x,t,u)) s)).comp_hasDerivAt s d₁)
  have b₂ := ((h ((fun x => (s,x,u)) t)).comp_hasDerivAt t d₂)
  have b₃ := ((h ((fun x => (s,t,x)) u)).comp_hasDerivAt u d₃)
  exact ⟨b₁.unique a₁,b₂.unique a₂,b₃.unique a₃⟩

theorem follows_column {F : Motor → XY} (hf : AnalyticOnNhd ℝ F univ)
    {θ : Motor → ℝ} {V : Motor → XY} (h : Follows θ V) (c : Continuous V)
    (e : Motor) (pos : ∀ x, 0 < dp (fderiv ℝ F x e) (V x)) :
    Follows θ (fun x => fderiv ℝ F x e) := by
  have cf : Continuous (fderiv ℝ F) := continuous_iff_continuousAt.mpr
    (fun x => (hf x (mem_univ _)).fderiv.continuousAt)
  refine follows_step h c (cf.clm_apply continuous_const) ?_
  intro x
  have y := pos x
  dsimp only [dp] at y ⊢
  linarith only [y]

theorem positive_scale {P T : XY} {k : ℝ} (hk : 0 < k) (h : 0 < dp P T) :
    0 < dp (k • P) T := by
  change 0 < k*P.1*T.1 + k*P.2*T.2
  unfold dp at h
  linarith only [mul_pos hk h]

end
end PhaseScan

#print axioms PhaseScan.snell_frechet_columns
#print axioms PhaseScan.follows_column
#print axioms PhaseScan.positive_scale
