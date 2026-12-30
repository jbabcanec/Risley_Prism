import SnellAnalytic
import AngleDegree

/-! Rank reduction for real phase planes. A translated plane transverse to
the diagonal is parametrized by its two angular differences. -/
namespace PhaseScan
open Real Set Filter Topology
noncomputable section

def e₁ : Motor := (1,0,0)
def e₂ : Motor := (0,1,0)
def e₃ : Motor := (0,0,1)
def diagonal : Motor := (1,1,1)
def direction₁ (p : ℝ) : Motor := e₁+p • diagonal
def direction₂ (q : ℝ) : Motor := e₂+q • diagonal

def phaseChart (s u v : Motor) (x : XY) : Motor := s+x.1 • u+x.2 • v

theorem phaseChart_analytic (s u v : Motor) :
    AnalyticOnNhd ℝ (phaseChart s u v) univ := by
  intro x _
  exact ((analyticAt_const (v := s)).add
      ((analyticAt_fst (𝕜 := ℝ)).smul (analyticAt_const (v := u)))).add
    ((analyticAt_snd (𝕜 := ℝ)).smul (analyticAt_const (v := v)))

theorem chart_minors {F : Motor → XY} (hF : AnalyticOnNhd ℝ F univ) {s u v : Motor}
    {B : Set XY} (hi : (interior B).Nonempty)
    (thin : interior ((F ∘ phaseChart s u v) '' B) = ∅) (x : XY) :
    wedge2 (fderiv ℝ F (phaseChart s u v x) u) (fderiv ℝ F (phaseChart s u v x) v) = 0 := by
  let φ := phaseChart s u v
  have hp := phaseChart_analytic s u v
  have hc : AnalyticOnNhd ℝ (F ∘ φ) univ := fun z hz => (hF _ (mem_univ _)).comp (hp z hz)
  have d (y : XY) : fderiv ℝ (F ∘ φ) x y = fderiv ℝ F (φ x) (y.1 • u+y.2 • v) := by
    let g : ℝ → XY := fun t => x+t • y
    have h : HasDerivAt g y 0 := by
      simpa only [one_smul] using ((hasDerivAt_id' (0:ℝ)).smul_const y).const_add x
    have h0 : g 0 = x := by simp [g]
    have A := ((hc _ (mem_univ (g 0))).differentiableAt.hasFDerivAt.comp_hasDerivAt 0 h)
    have B' : HasDerivAt (φ ∘ g) (y.1 • u+y.2 • v) 0 := by
      have a : HasDerivAt (fun t => x.1+t*y.1) y.1 (0:ℝ) := by
        simpa using ((hasDerivAt_id' (0:ℝ)).mul_const y.1).const_add x.1
      have b : HasDerivAt (fun t => x.2+t*y.2) y.2 (0:ℝ) := by
        simpa using ((hasDerivAt_id' (0:ℝ)).mul_const y.2).const_add x.2
      exact ((a.smul_const u).const_add s).add (b.smul_const v)
    have C := ((hF _ (mem_univ ((φ ∘ g) 0))).differentiableAt.hasFDerivAt.comp_hasDerivAt 0 B')
    have eq := A.unique C
    simp only [Function.comp_apply,h0] at eq
    exact eq
  have h := planeMinor_zero hc isPreconnected_univ (subset_univ _) hi thin (1,0) (0,1) (mem_univ x)
  change wedge2 (fderiv ℝ (F ∘ φ) x (1,0)) (fderiv ℝ (F ∘ φ) x (0,1)) = 0 at h
  rw [d,d] at h
  simpa only [one_smul,zero_smul,add_zero,zero_add] using h

private theorem angular_mix (L : Motor →L[ℝ] XY) (p q : ℝ) :
    wedge2 (L (direction₁ p)) (L (direction₂ q)) =
       (-p)*wedge2 (L e₂) (L e₃) + (-q)*wedge2 (L e₃) (L e₁)
          + (1+p+q)*wedge2 (L e₁) (L e₂) := by
  have diag : diagonal = e₁ + e₂ + e₃ := by
    simp [diagonal,e₁,e₂,e₃,Prod.mk_add_mk]
  simp only [direction₁,direction₂,diag,map_add,map_smul,wedge2,Prod.fst_add,
    Prod.snd_add,Prod.smul_fst,Prod.smul_snd,smul_eq_mul]
  ring

def AngularColumns (F : Motor → XY) : Prop :=
    Follows (fun t : Motor => t.1) (fun t => fderiv ℝ F t e₁) ∧
    Follows (fun t : Motor => t.2.1) (fun t => fderiv ℝ F t e₂) ∧
    Follows (fun t : Motor => t.2.2) (fun t => fderiv ℝ F t e₃)

private theorem follows_chart {θ : Motor → ℝ} {J : Motor → XY} (h : Follows θ J)
    {f : XY → Motor} (cf : Continuous f) {g : XY → ℝ} (hg : ∀ x, θ (f x) = g x) :
    Follows g (fun x => J (f x)) := by
  obtain ⟨a,K,ca,hK,H⟩ := h
  exact ⟨a ∘ f,K,ca.comp cf,fun x => hK (f x),fun x => by
    simpa only [Function.comp_apply, hg] using H (f x)⟩

/-- Every plane with normal of nonzero coordinate sum has this chart.
Its basepoint is (s,s,s), and the normal with sum 1 is (-p,-q,1+p+q). -/
theorem transverse_chart_interior {F : Motor → XY} (hF : AnalyticOnNhd ℝ F univ)
    (cols : AngularColumns F) (s p q : ℝ) {B : Set XY} (hi : (interior B).Nonempty) :
    interior ((F ∘ phaseChart (s,s,s) (direction₁ p) (direction₂ q)) '' B) ≠ ∅ := by
  let φ := phaseChart (s,s,s) (direction₁ p) (direction₂ q)
  have cf : Continuous φ := continuous_iff_continuousAt.mpr
    fun x => (phaseChart_analytic _ _ _ x (mem_univ x)).continuousAt
  let t := fun x : XY => (φ x).2.2
  have h1 : ∀ x : XY, (φ x).1 = t x + x.1 := by
    intro x
    simp [φ,t,phaseChart,direction₁,direction₂,e₁,e₂,diagonal]
    ring
  have h2 : ∀ x : XY, (φ x).2.1 = t x + x.2 := by
    intro x
    simp [φ,t,phaseChart,direction₁,direction₂,e₁,e₂,diagonal]
    ring
  have A := follows_chart cols.1 cf h1
  have B' := follows_chart cols.2.1 cf h2
  have C := follows_chart cols.2.2 cf (g := t) (fun _ => rfl)
  obtain ⟨x,hx⟩ := angular_separation A B' C
    (show -p + -q + (1+p+q) ≠ 0 by linarith)
  intro thin
  have h := chart_minors hF hi thin x
  rw [angular_mix] at h
  exact hx h

theorem snell_transverse {a b c : Glass} (ha : a.admissible) (hb : b.admissible)
    (hc : c.admissible) {x : BeamState} (hx : len x.q ≤ 0.05)
    (cols : AngularColumns (rayScreen a b c x)) (s p q : ℝ)
    {B : Set XY} (hi : (interior B).Nonempty) :
    interior ((rayScreen a b c x ∘ phaseChart (s,s,s) (direction₁ p) (direction₂ q)) '' B) ≠ ∅ :=
  transverse_chart_interior (snell_analytic ha hb hc hx) cols s p q hi

theorem two_angle_chart {F : Motor → XY} (hF : AnalyticOnNhd ℝ F univ)
    {s u v : Motor} {B : Set XY} (hi : (interior B).Nonempty)
    (a : Follows (fun x : XY => x.1) (fun x => fderiv ℝ F (phaseChart s u v x) u))
    (b : Follows (fun x : XY => x.2) (fun x => fderiv ℝ F (phaseChart s u v x) v)) :
    interior ((F ∘ phaseChart s u v) '' B) ≠ ∅ := by
  intro thin
  obtain ⟨f,P,cf,p,fa⟩ := a
  obtain ⟨g,Q,cg,q,fb⟩ := b
  obtain ⟨x,u₁,v₁⟩ := bounded_hit f g cf cg (K := max P Q)
    (fun x => (p x).trans (le_max_left _ _)) (fun x => (q x).trans (le_max_right _ _)) 0 (π/2)
  obtain ⟨r,hr,e⟩ := fa x
  obtain ⟨t,ht,d⟩ := fb x
  have h := chart_minors hF hi thin x
  dsimp only at e d
  rw [e,d,wedge_faces,u₁,v₁,sub_zero,Real.sin_pi_div_two,mul_one] at h
  exact (mul_pos hr ht).ne' h

theorem physical_two_angle_chart {a b c : Glass}
    (ha : a.admissible) (hb : b.admissible) (hc : c.admissible)
    {x : BeamState} (hx : len x.q ≤ 0.05) {s u v : Motor} {B : Set XY}
    (hi : (interior B).Nonempty)
    (j₁ : Follows (fun z : XY => z.1)
      (fun z => fderiv ℝ (rayScreen a b c x) (phaseChart s u v z) u))
    (j₂ : Follows (fun z : XY => z.2)
      (fun z => fderiv ℝ (rayScreen a b c x) (phaseChart s u v z) v)) :
    interior ((rayScreen a b c x ∘ phaseChart s u v) '' B) ≠ ∅ :=
  two_angle_chart (snell_analytic ha hb hc hx) hi j₁ j₂

end
end PhaseScan

#print axioms PhaseScan.phaseChart_analytic
#print axioms PhaseScan.chart_minors
#print axioms PhaseScan.transverse_chart_interior
#print axioms PhaseScan.snell_transverse
#print axioms PhaseScan.two_angle_chart
#print axioms PhaseScan.physical_two_angle_chart
