import SnellLaw
import LineAnalytic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan

/-! An elementary replacement for degree on a two-torus.
No periodicity is required of the bounded angular corrections. -/
namespace PhaseScan
open Real Set Filter Topology
noncomputable section

def wedge2 (a b : XY) := a.1*b.2-a.2*b.1

theorem wedge_faces (r s θ φ : ℝ) :
    wedge2 (face r θ) (face s φ) = r*s*sin (φ-θ) := by
  rw [Real.sin_sub]
  simp only [face,wedge2]
  ring

def Follows {E : Type} [TopologicalSpace E] (θ : E → ℝ) (J : E → XY) : Prop :=
  ∃ (f : E → ℝ) (K : ℝ), Continuous f ∧ (∀ x, |f x| ≤ K) ∧
    ∀ x, ∃ r : ℝ, 0 < r ∧ J x = face r (θ x+f x)

theorem follows_tangent {E : Type} [TopologicalSpace E] (θ : E → ℝ) :
    Follows θ (fun x => (-sin (θ x),cos (θ x))) := by
  refine ⟨fun _ => π/2,π/2,continuous_const,
    fun _ => le_of_eq (abs_of_pos (by positivity : 0 < π/2)),?_⟩
  intro x
  exact ⟨1,one_pos,by simp [face,Real.cos_add,Real.sin_add]⟩

private theorem turn_pos {r θ : ℝ} (b : XY) (hr : 0 < r) (pos : 0 < dp (face r θ) b) :
    ∃ s : ℝ, 0 < s ∧ b = face s (θ+arctan (wedge2 (face r θ) b / dp (face r θ) b)) := by
  have h : r ≠ 0 := hr.ne'
  let D := dp (face r θ) b
  let C := wedge2 (face r θ) b
  have hD : D ≠ 0 := pos.ne'
  have w : 0 < √(1+(C/D)^2) := by positivity
  refine ⟨D/r * √(1+(C/D)^2),?_,?_⟩
  · exact mul_pos (div_pos pos hr) w
  · change b = face _ (θ+arctan (C/D))
    unfold face
    rw [Real.cos_add,Real.sin_add,Real.sin_arctan,Real.cos_arctan]
    apply Prod.ext
    · simp only
      field_simp
      unfold C D wedge2 dp face
      simp only
      linear_combination r*b.1 * (Real.sin_sq_add_cos_sq θ).symm
    · simp only
      field_simp
      unfold C D wedge2 dp face
      simp only
      linear_combination r*b.2 * (Real.sin_sq_add_cos_sq θ).symm

theorem follows_step {E : Type} [TopologicalSpace E] {θ : E → ℝ} {A B : E → XY}
    (fa : Follows θ A) (ca : Continuous A) (cb : Continuous B)
    (h : ∀ x, 0 < dp (A x) (B x)) : Follows θ B := by
  obtain ⟨f,K,hf,hK,H⟩ := fa
  let a := fun x => arctan (wedge2 (A x) (B x) / dp (A x) (B x))
  have c : Continuous a := by
    apply Real.continuous_arctan.comp
    exact ((ca.fst.mul cb.snd).sub (ca.snd.mul cb.fst)).div
      ((ca.fst.mul cb.fst).add (ca.snd.mul cb.snd)) (fun x => (h x).ne')
  refine ⟨fun x => f x+a x,K+π/2,hf.add c,?_,?_⟩
  · intro x
    have ha : |a x| ≤ π/2 := abs_le.mpr
      ⟨(Real.neg_pi_div_two_lt_arctan _).le,(Real.arctan_lt_pi_div_two _).le⟩
    exact le_trans (abs_add_le _ _) (add_le_add (hK x) ha)
  · intro x
    obtain ⟨r,hr,he⟩ := H x
    have pos := h x
    rw [he] at pos
    dsimp only [a]
    rw [he,← add_assoc]
    exact turn_pos (B x) hr pos

theorem bounded_hit (f g : XY → ℝ) (cf : Continuous f) (cg : Continuous g)
    {K : ℝ} (hf : ∀ x, |f x| ≤ K) (hg : ∀ x, |g x| ≤ K) (a b : ℝ) :
    ∃ x : XY, x.1+f x=a ∧ x.2+g x=b := by
  have hk := (abs_nonneg (f 0)).trans (hf 0)
  obtain ⟨x,_,A,B⟩ := rectangle_hit
    (show a-K-1 ≤ a+K+1 by linarith) (show b-K-1 ≤ b+K+1 by linarith)
    (fun x => x.1+f x-a) (fun x => x.2+g x-b)
    ((continuous_fst.add cf).sub continuous_const).continuousOn
    ((continuous_snd.add cg).sub continuous_const).continuousOn
    (fun v _ => by linarith [(abs_le.mp (hf (a-K-1,v))).2])
    (fun v _ => by linarith [(abs_le.mp (hf (a+K+1,v))).1])
    (fun u _ => by linarith [(abs_le.mp (hg (u,b-K-1))).2])
    (fun u _ => by linarith [(abs_le.mp (hg (u,b+K+1))).1])
  exact ⟨x,sub_eq_zero.mp A,sub_eq_zero.mp B⟩

private theorem sign_adjust {θ : XY → ℝ} {J : XY → XY} (h : Follows θ J) (m : ℝ) :
    ∃ (f : XY → ℝ) (K : ℝ), Continuous f ∧ (∀ x, |f x| ≤ K) ∧
      ∀ x, ∃ r : ℝ, r ≠ 0 ∧ 0 ≤ m/r ∧ J x = face r (θ x+f x) := by
  obtain ⟨f,K,cf,bf,e⟩ := h
  by_cases hm : 0 ≤ m
  · refine ⟨f,K,cf,bf,fun x => ?_⟩
    obtain ⟨r,hr,H⟩ := e x
    exact ⟨r,hr.ne',div_nonneg hm hr.le,H⟩
  · refine ⟨fun x => f x+π,K+π,cf.add continuous_const,fun x =>
      (abs_add_le _ _).trans (add_le_add (bf x) (abs_of_pos Real.pi_pos).le),fun x => ?_⟩
    obtain ⟨r,hr,H⟩ := e x
    refine ⟨-r,neg_ne_zero.mpr hr.ne',?_,?_⟩
    · exact div_nonneg_of_nonpos (le_of_not_ge hm) (neg_nonpos.mpr hr.le)
    · rw [H,← add_assoc]
      simp [face,Real.sin_add_pi,Real.cos_add_pi]

theorem angular_separation {A B C : XY → XY} {θ : XY → ℝ} {m n l : ℝ}
    (ha : Follows (fun x => θ x+x.1) A) (hb : Follows (fun x => θ x+x.2) B)
    (hc : Follows θ C) (hm : m+n+l ≠ 0) :
    ∃ x, m*wedge2 (B x) (C x)+n*wedge2 (C x) (A x)+l*wedge2 (A x) (B x) ≠ 0 := by
  obtain ⟨f,P,cf,p,fa⟩ := sign_adjust ha m
  obtain ⟨g,Q,cg,q,fb⟩ := sign_adjust hb n
  obtain ⟨h,R,ch,r,fc⟩ := sign_adjust hc l
  obtain ⟨x,u,v⟩ := bounded_hit (fun x => f x-h x) (fun x => g x-h x)
    (cf.sub ch) (cg.sub ch) (K := max P Q+R)
    (fun x => (abs_sub _ _).trans (add_le_add ((p x).trans (le_max_left _ _)) (r x)))
    (fun x => (abs_sub _ _).trans (add_le_add ((q x).trans (le_max_right _ _)) (r x)))
    (2*π/3) (-2*π/3)
  obtain ⟨a,an,ap,ae⟩ := fa x
  obtain ⟨b,bn,bp,be⟩ := fb x
  obtain ⟨c,cn,cp,ce⟩ := fc x
  have S : 0 < sin (2*π/3) := Real.sin_pos_of_pos_of_lt_pi (by positivity) (by linarith [pi_pos])
  have hk : 0 < m/a+n/b+l/c := by
    by_contra! hn
    have e : m/a=0 := by linarith
    have d : n/b=0 := by linarith
    have i : l/c=0 := by linarith
    field_simp at e d i
    exact hm (by rw [e,d,i]; ring)
  refine ⟨x,?_⟩
  rw [ae,be,ce,wedge_faces,wedge_faces,wedge_faces,
    show θ x+h x-(θ x+x.2+g x) = 2*π/3 by linarith,
    show θ x+x.1+f x-(θ x+h x) = 2*π/3 by linarith,
    show θ x+x.2+g x-(θ x+x.1+f x) = 2*π/3-2*π by linarith, Real.sin_sub_two_pi]
  have he : m*(b*c*sin (2*π/3))+n*(c*a*sin (2*π/3))+l*(a*b*sin (2*π/3)) =
      (m/a+n/b+l/c)*(a*b*c)*sin (2*π/3) := by
    field_simp
  rw [he]
  exact mul_ne_zero (mul_ne_zero hk.ne' (mul_ne_zero (mul_ne_zero an bn) cn)) S.ne'

end
end PhaseScan

#print axioms PhaseScan.wedge_faces
#print axioms PhaseScan.follows_tangent
#print axioms PhaseScan.follows_step
#print axioms PhaseScan.bounded_hit
#print axioms PhaseScan.angular_separation
