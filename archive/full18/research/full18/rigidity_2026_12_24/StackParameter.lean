import StackCommon

/-! A phase relation gives the actual aligned, common-power turn
for the terminal prism and the rational second face needed upstream. -/
noncomputable section
namespace Wedge.Cover
open Wedge.Terminal Wedge.RotorAlignment Wedge.RotorRadical Wedge.Radicals
open Wedge.LastAxis Wedge.Angular Wedge.Spatial Wedge.Ordered Wedge.Graph
variable {K L : Type} [Field K] [Field L] [CharZero L]
variable {ι : K →+* L} {a b : Stage L}
set_option maxHeartbeats 3000000
set_option maxRecDepth 4500

theorem system_coord {φ : RatFunc K →+* L} {z : L} {i : K} (hi : i*i = -1)
    (h : emb φ = ι) (e : φ RatFunc.X = z) (n : ℤ) :
    (system φ i hi).f n = coord (ι i) (z^n) := by
  change wave (φ RatFunc.X) (emb φ i) n = _
  simp only [wave,coord,e,h,zpow_neg]

omit [CharZero L] in
theorem coord_fixed (ι : K →+* L) (i : K) {d : L}
    (hd : (constants ι).mem d) : (constants ι).vec (coord (ι i) d) := by
  obtain ⟨x,hx⟩ := hd
  refine ⟨⟨(x+x⁻¹)/2,?_⟩,⟨i*(x⁻¹-x)/2,?_⟩⟩ <;>
    simp only [coord,map_div₀,map_add,map_sub,map_inv₀,map_ofNat,map_mul,hx]

theorem TerminalTurn.other {φ : RatFunc K →+* L} (V : TerminalTurn φ a b) :
    (rotorBase φ).vec b.u := by
  have d₁ := frozenEmbedding φ _ V.cd.1
  have d₂ := frozenEmbedding φ _ V.cd.2
  have t := frozenEmbedding φ _ V.ct
  have fn := wave_rat φ V.T.i V.T.hi V.n
  rw [V.face]
  exact ⟨(rotorBase φ).mul t ((rotorBase φ).sub
      ((rotorBase φ).mul d₁ fn.1) ((rotorBase φ).mul d₂ fn.2)),
    (rotorBase φ).mul t ((rotorBase φ).add
      ((rotorBase φ).mul d₂ fn.1) ((rotorBase φ).mul d₁ fn.2))⟩

variable [IsAlgClosed K] [IsAlgClosed L]

theorem PhasePair.cover (h : PhasePair ι a b) (ga : StageGeneric a) (gb : StageGeneric b) :
    ∃ φ : RatFunc K →+* L, emb φ = ι ∧ Nonempty (TerminalTurn φ a b) := by
  obtain ⟨i,m,n,c,hi,hm,hn,non,rel⟩ := h.relation
  obtain ⟨s,ns,hs⟩ := radius h.ua ga.u2
  obtain ⟨t,nt,ht⟩ := radius h.ub gb.u2
  have im : ι i * ι i = -1 := by rw [← map_mul,hi,map_neg,map_one]
  obtain ⟨z,d,nz,nc,nd,cd,ex,ey⟩ := phase_parameter (phase_ne im ga.u2)
    (phase_ne im gb.u2) non ns nt hm rel
  obtain ⟨φ,hφ,hz⟩ := make_parameter ι z nc
  have ca : frozenBase φ = constants ι := by rw [frozen_eq,hφ]
  have A : Fixed (frozenBase φ) a := by rw [ca]; exact h.first
  have B : Fixed (frozenBase φ) b := by rw [ca]; exact h.second
  have u : a.u = scale (emb φ s) ((system φ i hi).f m) := by
    rw [system_coord hi hφ hz,hφ,zpow_natCast]
    exact coord_face im (pow_ne_zero m nz) ((map_ne_zero ι).mpr ns) hs ex
  have vt := (map_ne_zero ι).mpr nt
  let T : Turn φ a := ⟨i,hi,m,hm,s,ns,u,A⟩
  have eq : b.u = scale (ι t) (rot (coord (ι i) d) ((system φ i hi).f n)) := by
    rw [system_coord hi hφ hz,← coord_mul im]
    exact coord_face im (mul_ne_zero nd (zpow_ne_zero n nz)) vt ht ey
  refine ⟨φ,hφ,⟨⟨T,n,hn,coord (ι i) d,?_,coord_unit im nd,ι t,?_,vt,B,eq⟩⟩⟩
  · rw [ca]
    exact coord_fixed ι i cd
  · rw [ca]
    exact ⟨t,rfl⟩

theorem PhasePair.earlier (h : PhasePair ι a b) (ga : StageGeneric a) (gb : StageGeneric b) :
    ∃ φ : RatFunc K →+* L, emb φ = ι ∧ Nonempty (Turn φ a) ∧
      Fixed (frozenBase φ) b ∧ (rotorBase φ).vec b.u := by
  obtain ⟨φ,e,⟨V⟩⟩ := h.cover ga gb
  exact ⟨φ,e,⟨V.T⟩,V.fixed,V.other⟩

theorem PhasePair.upstream [CharZero K] (h : PhasePair ι a b)
    (fa : StageFacts a) (fb : StageFacts b) (ga : StageGeneric a) (gb : StageGeneric b) :
    ∃ φ : RatFunc K →+* L, emb φ = ι ∧ Upstream (frozenBase φ) (rotorBase φ) a b := by
  obtain ⟨φ,e,⟨T⟩,f,v⟩ := h.earlier ga gb
  exact ⟨φ,e,T.upstream fa fb ga.q2 f v⟩

#print axioms system_coord
#print axioms coord_fixed
#print axioms TerminalTurn.other
#print axioms PhasePair.cover
#print axioms PhasePair.earlier
#print axioms PhasePair.upstream
end Wedge.Cover
