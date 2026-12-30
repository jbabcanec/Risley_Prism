import FoldContinuation
import FiniteChart

/-! Transfer normalized ambiguity back to the actual nine-pair Snell
record through an open output change. This statement isolates the
remaining normalization, derivative and jet obligations. -/
noncomputable section
namespace Wedge.Fold
open Filter Topology Set Wedge.AnalyticOptics

abbrev Nine := Fin 9 → Plane
def Multiple (time : Fin 9 → ℝ) (A : Set Record.Parameters) :=
  ∃ V : Set Nine, IsOpen V ∧ V.Nonempty ∧ ∀ z ∈ V,
    ∃ x ∈ A ∩ Record.domain time, ∃ y ∈ A ∩ Record.domain time,
      x ≠ y ∧ Record.trace time x = z ∧ Record.trace time y = z

def Realizes (time : Fin 9 → ℝ) (A : Set Record.Parameters)
    (F : Full → Coord) (allowed : Full → Prop) (p : Scales) : Prop :=
  ∃ (encode : Coord → Record.Parameters) (decode : Coord → Nine),
    IsOpenMap decode ∧
    (∀ x, allowed (p,x) → encode x ∈ A ∩ Record.domain time ∧
      Record.trace time (encode x) = decode (F (p,x))) ∧
    ∀ x y, allowed (p,x) → allowed (p,y) → x 16 ≠ y 16 → encode x ≠ encode y

variable {time : Fin 9 → ℝ} {A : Set Record.Parameters}
variable {F : Full → Coord} {allowed : Full → Prop}

theorem physical {p : Scales}
    (h : Double F allowed p) (r : Realizes time A F allowed p) : Multiple time A := by
  obtain ⟨U,ou,nu,amb⟩ := h
  obtain ⟨i,d,od,ok,ne⟩ := r
  refine ⟨d '' U,od U ou,nu.image d,?_⟩
  rintro z ⟨v,uv,rfl⟩
  obtain ⟨x,y,hx,hy,b,ex,ey⟩ := amb v uv
  exact ⟨i x,(ok _ hx).1,i y,(ok _ hy).1,ne _ _ hx hy b,
    (ok _ hx).2.trans (congrArg d ex),(ok _ hy).2.trans (congrArg d ey)⟩

theorem obstruction {t : ℝ} {x : Coord} {D : Full →L[ℝ] Coord}
    (ht : t*t = (disc:ℝ))
    (admissible : ∀ᶠ y in 𝓝 ((0:Scales),x), allowed y)
    (derivative : HasStrictFDerivAt F D (0,x))
    (spatial : ∀ v : Coord, D (0,v) = direction t v)
    (jet : SecondJet F (0,x) t)
    (link : ∀ᶠ p : Scales in 𝓝 0, 0 < p.1 → 0 < p.2 → Realizes time A F allowed p) :
    Multiple time A := by
  have h : ∀ᶠ p : Scales in 𝓝 0, Double F allowed p :=
    open_pairs ht admissible derivative spatial jet
  have diag : Tendsto (fun v : ℝ => (v,v)) (𝓝[>] 0) (𝓝 (0:Scales)) :=
    (continuous_id.prodMk continuous_id).continuousAt.continuousWithinAt
  obtain ⟨v,⟨hv,lv⟩,vp⟩ := ((diag.eventually (h.and link)).and self_mem_nhdsWithin).exists
  exact physical hv (lv vp vp)

#print axioms physical
#print axioms obstruction
end Wedge.Fold
