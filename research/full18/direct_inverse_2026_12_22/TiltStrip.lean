import PhasePlanes

/-! A plane transverse to common rotation admits global coordinates given
by its two relative angles. Even an open patch in that plane forces an
open patch on the screen. All angles are lifted to real radians. -/
namespace PhaseScan
open Set
noncomputable section

def diffAngles (x : Motor) : XY := (x.1 - x.2.2, x.2.1 - x.2.2)

private def recoverXY (s a b : XY) (x : XY) : XY :=
  (wedge2 (x-s) b / wedge2 a b, wedge2 a (x-s) / wedge2 a b)

private theorem recover_continuous (s a b : XY) : Continuous (recoverXY s a b) := by
  unfold recoverXY wedge2
  fun_prop

private theorem recover_left (s a b : XY) (h : wedge2 a b ≠ 0) (y : XY) :
    recoverXY s a b (s + y.1 • a + y.2 • b) = y := by
  apply Prod.ext
  · change wedge2 _ b / wedge2 a b = y.1
    rw [div_eq_iff h]
    simp [wedge2]
    ring
  · change wedge2 a _ / wedge2 a b = y.2
    rw [div_eq_iff h]
    simp [wedge2]
    ring

private theorem recover_right (s a b : XY) (h : wedge2 a b ≠ 0) (x : XY) :
    let y := recoverXY s a b x
    s.1 + y.1*a.1 + y.2*b.1 = x.1 ∧ s.2 + y.1*a.2 + y.2*b.2 = x.2 := by
  dsimp only [recoverXY]
  constructor <;> field_simp <;> simp only [wedge2,Prod.fst_sub,Prod.snd_sub] <;> ring

private theorem recover_last (s a b : XY) (h : wedge2 a b ≠ 0)
    (S U V : ℝ) (x : XY) :
    let y := recoverXY s a b x
    let p := (U*b.2-V*a.2) / wedge2 a b
    let q := (V*a.1-U*b.1) / wedge2 a b
    S + y.1*U + y.2*V = (S-s.1*p-s.2*q) + x.1*p + x.2*q := by
  dsimp only [recoverXY]
  field_simp
  simp only [wedge2,Prod.fst_sub,Prod.snd_sub]
  ring

private theorem chart_eq (s u v : Motor) (x y : XY) (d p q : ℝ)
    (hx : (diffAngles s).1 + y.1*(diffAngles u).1 + y.2*(diffAngles v).1 = x.1)
    (hy : (diffAngles s).2 + y.1*(diffAngles u).2 + y.2*(diffAngles v).2 = x.2)
    (hz : s.2.2 + y.1*u.2.2 + y.2*v.2.2 = d + x.1*p + x.2*q) :
    phaseChart (d,d,d) (direction₁ p) (direction₂ q) x = phaseChart s u v y := by
  simp only [diffAngles] at hx hy
  ext <;> simp [phaseChart,direction₁,direction₂,e₁,e₂,diagonal] <;>
    linarith only [hx,hy,hz]

/-- An interior patch in any affine two-plane whose two directions have
independent angle differences suffices. There is no rationality hypothesis. -/
theorem transverse_patch_interior {F : Motor → XY} (hF : AnalyticOnNhd ℝ F univ)
    (cols : AngularColumns F) {s u v : Motor} {A : Set XY} {U : Set Motor}
    (hdet : wedge2 (diffAngles u) (diffAngles v) ≠ 0)
    (hi : (interior A).Nonempty) (hU : ∀ y ∈ A, phaseChart s u v y ∈ U) :
    interior (F '' U) ≠ ∅ := by
  let w := diffAngles s
  let a := diffAngles u
  let b := diffAngles v
  let p := (u.2.2*b.2-v.2.2*a.2) / wedge2 a b
  let q := (v.2.2*a.1-u.2.2*b.1) / wedge2 a b
  let d := s.2.2-w.1*p-w.2*q
  let B := recoverXY w a b ⁻¹' (interior A)
  have ho : IsOpen B := isOpen_interior.preimage (recover_continuous w a b)
  have hb : (interior B).Nonempty := by
    rw [ho.interior_eq]
    obtain ⟨y,hy⟩ := hi
    refine ⟨w + y.1 • a + y.2 • b, ?_⟩
    change recoverXY w a b (w + y.1 • a + y.2 • b) ∈ interior A
    rwa [recover_left w a b hdet]
  have sub : (F ∘ phaseChart (d,d,d) (direction₁ p) (direction₂ q)) '' B ⊆ F '' U := by
    rintro _ ⟨x,hx,rfl⟩
    obtain ⟨hx₁,hx₂⟩ := recover_right w a b hdet x
    have hz := recover_last w a b hdet s.2.2 u.2.2 v.2.2 x
    refine ⟨phaseChart s u v (recoverXY w a b x), hU _ (interior_subset hx), ?_⟩
    exact congrArg F (chart_eq s u v x (recoverXY w a b x) d p q hx₁ hx₂ hz).symm
  exact ((Set.nonempty_iff_ne_empty.mpr
    (transverse_chart_interior hF cols d p q hb)).mono (interior_mono sub)).ne_empty

/-- A nontrivial finite traverse in u together with a free line in v. -/
theorem transverse_strip_interior {F : Motor → XY} (hF : AnalyticOnNhd ℝ F univ)
    (cols : AngularColumns F) {s u v : Motor} {U : Set Motor}
    (hdet : wedge2 (diffAngles u) (diffAngles v) ≠ 0)
    (hU : ∀ t ∈ Icc (0:ℝ) 1, ∀ r : ℝ, s + t • u + r • v ∈ U) :
    interior (F '' U) ≠ ∅ := by
  let A : Set XY := Prod.fst ⁻¹' Ioo (0:ℝ) 1
  have ho : IsOpen A := isOpen_Ioo.preimage continuous_fst
  apply transverse_patch_interior hF cols (s := s) (A := A) hdet
  · rw [ho.interior_eq]
    exact ⟨(1/2,0),show (1/2:ℝ) ∈ Ioo 0 1 from ⟨by norm_num,by norm_num⟩⟩
  · intro y hy
    change y.1 ∈ Ioo (0:ℝ) 1 at hy
    exact hU y.1 ⟨hy.1.le,hy.2.le⟩ y.2

end
end PhaseScan

#print axioms PhaseScan.transverse_patch_interior
#print axioms PhaseScan.transverse_strip_interior
