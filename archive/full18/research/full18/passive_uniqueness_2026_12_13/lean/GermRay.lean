import GermJet
import SnellJet

/-!
Lift real ray identities, valid on a neighborhood, to the truncated
analytic ring. The unit guards only require tests at the central ray.
-/

open Filter Topology
noncomputable section
namespace Wedge.GermJet
open Wedge.Jet
set_option maxHeartbeats 800000

def ev (v : T) : A →+* ℝ where
  toFun f := f.val v
  map_zero' := rfl
  map_one' := rfl
  map_add' _ _ := rfl
  map_mul' _ _ := rfl

section Maps
variable {R : Type} [CommRing R] (φ : A →+* R)

def vec (p : Vec A) : Vec R := (φ p.1, φ p.2)
def stage (a : Stage A) : Stage R :=
  ⟨φ a.n, φ a.ell, vec φ a.U, φ a.H, φ a.Z, vec φ a.v, vec φ a.w, φ a.t⟩

theorem vec_zero : vec φ (0,0) = (0,0) := by simp [vec]
theorem vec_add (x y : Vec A) : vec φ (add x y) = add (vec φ x) (vec φ y) := by
  simp only [vec, add, map_add]
theorem vec_sub (x y : Vec A) : vec φ (sub x y) = sub (vec φ x) (vec φ y) := by
  simp only [vec, sub, map_sub]
theorem vec_scale (t : A) (x : Vec A) : vec φ (scale t x) = scale (φ t) (vec φ x) := by
  simp only [vec, scale, map_mul]
theorem map_dot (x y : Vec A) : φ (dot x y) = dot (vec φ x) (vec φ y) := by
  simp only [vec, dot, map_add, map_mul]
theorem vec_exitQ (a : Stage A) (e : A) (q : Vec A) :
    vec φ (a.exitQ e q) = (stage φ a).exitQ (φ e) (vec φ q) := by
  simp only [Stage.exitQ, vec_add, vec_scale, map_mul, map_sub, stage]
theorem vec_exitP (a : Stage A) (p : Vec A) :
    vec φ (a.exitP p) = (stage φ a).exitP (vec φ p) := by
  simp only [Stage.exitP, vec_add, vec_scale, map_add, map_ofNat, stage]
theorem vec_next (a : Stage A) (p : Vec A) :
    vec φ (a.next p) = (stage φ a).next (vec φ p) := by
  simp only [Stage.next, vec_add, vec_scale, vec_exitP, map_sub, stage]
theorem vec_term (b v x y : Vec A) (r m k : A) :
    vec φ (subtractTerm b v x y r m k) =
    subtractTerm (vec φ b) (vec φ v) (vec φ x) (vec φ y) (φ r) (φ m) (φ k) := by
  simp only [subtractTerm, vec_sub, vec_add, vec_scale, map_dot, map_mul]
end Maps

theorem vec_same {a b : Vec A}
    (h : ∀ᶠ v in 𝓝 (0:T), vec (ev v) a = vec (ev v) b) :
    vec πj a = vec πj b :=
  Prod.ext (same (h.mono fun _ hv => congrArg Prod.fst hv))
    (same (h.mono fun _ hv => congrArg Prod.snd hv))

theorem unit_at {a : A} (h : UnitAt (ev 0 a)) : UnitAt (πj a) := by
  obtain ⟨c,hc⟩ := h
  exact unit (left_ne_zero_of_mul (ne_zero_of_eq_one hc))

/-- Exact identities in real numbers imply the truncated stage equations. -/
theorem project_stage {a : Stage A} {p q : Vec A}
    (h : ∀ᶠ v in 𝓝 (0:T), (stage (ev v) a).Valid (ev v eps) (vec (ev v) p) (vec (ev v) q)) :
    (stage πj a).Valid (πj eps) (vec πj p) (vec πj q) := by
  have at0 := h.self_of_nhds
  have hh : πj (a.H*a.H) = πj (a.n*a.n - dot q q) := by
    apply same
    filter_upwards [h] with v hv
    exact hv.glass
  have hz : πj (a.Z*a.Z) = πj (1 - dot (a.exitQ eps q) (a.exitQ eps q)) := by
    apply same
    filter_upwards [h] with v hv
    exact hv.air
  have hi : vec πj (scale a.H a.v) = vec πj q :=
    vec_same (h.mono fun _ hv => hv.inside)
  have ho : vec πj (scale a.Z a.w) = vec πj (a.exitQ eps q) :=
    vec_same (h.mono fun _ hv => hv.outside)
  have ht : πj a.t = πj (eps * dot a.U (a.exitP p)) := by
    apply same
    filter_upwards [h] with v hv
    exact hv.hit
  have hH : UnitAt (πj (a.H+a.n)) := unit_at at0.posH
  have hZ : UnitAt (πj (a.Z+1)) := unit_at at0.posZ
  simp only [map_mul, map_add, map_sub, map_one, map_dot, vec_scale, vec_exitQ,
    vec_exitP] at hh hz hi ho ht hH hZ
  exact ⟨hh,hz,hi,ho,ht,unit_at at0.hH,unit_at at0.hZ,hH,hZ⟩

theorem project_launch {b x p : Vec A} {z : A}
    (h : ∀ᶠ v in 𝓝 (0:T), Launch (ev v eps) (vec (ev v) b) (vec (ev v) x)
      (vec (ev v) p) (ev v z)) :
    Launch (πj eps) (vec πj b) (vec πj x) (vec πj p) (πj z) := by
  have at0 := h.self_of_nhds
  have hz : πj (z*z) = πj (1 - dot (scale eps x) (scale eps x)) := by
    apply same
    filter_upwards [h] with v hv
    exact hv.unit
  have hp : UnitAt (πj (z+1)) := unit_at at0.positive
  have hr : vec πj (scale z (sub p b)) = vec πj (scale 6 (scale eps x)) :=
    vec_same (h.mono fun _ hv => hv.ray)
  simp only [map_mul, map_add, map_sub, map_one, map_dot, vec_sub, vec_scale,
    map_ofNat] at hz hp hr
  exact ⟨hz,hp,unit_at at0.forward,hr⟩

theorem project_triple {a b c : Stage A} {p x : Vec A}
    (h : ∀ᶠ v in 𝓝 (0:T), ValidTriple (stage (ev v) a) (stage (ev v) b) (stage (ev v) c)
      (ev v eps) (vec (ev v) p) (vec (ev v) x)) :
    ValidTriple (stage πj a) (stage πj b) (stage πj c)
      (πj eps) (vec πj p) (vec πj x) := by
  have h1 := project_stage (a:=a) (p:=p) (q:=scale eps x) (h.mono fun _ hv => hv.v1)
  have h2 := project_stage (a:=b) (p:=a.next p) (q:=a.exitQ eps (scale eps x))
    (h.mono fun _ hv => hv.v2)
  have h3 := project_stage (a:=c) (p:=b.next (a.next p))
    (q:=b.exitQ eps (a.exitQ eps (scale eps x))) (h.mono fun _ hv => hv.v3)
  simp only [vec_scale, vec_exitQ, vec_next] at h1 h2 h3
  have g : πj a.ell = πj b.ell := same (h.mono fun _ hv => hv.gap)
  exact ⟨g,h1,h2,h3⟩

#print axioms project_launch
#print axioms project_stage
#print axioms project_triple
end Wedge.GermJet
