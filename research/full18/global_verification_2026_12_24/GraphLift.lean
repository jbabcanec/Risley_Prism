import GraphTick

/-! Realization of the seventeen physical tick triples in a finite field
extension of their actual observation field. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.LastAxis Wedge.OpticalDescent IntermediateField
variable {K : Type} [Field K] [Algebra ℂ K]

inductive Row | first | second | third

inductive Part | px | py | qx | qy | ux | uy | H | Z | d | zeta

def stageAt (t : Tick K) : Row → Stage K
  | .first => t.a
  | .second => t.b
  | .third => t.c

def piece (a : Stage K) : Part → K
  | .px => a.p.1
  | .py => a.p.2
  | .qx => a.q.1
  | .qy => a.q.2
  | .ux => a.u.1
  | .uy => a.u.2
  | .H => a.H
  | .Z => a.Z
  | .d => a.d
  | .zeta => a.zeta

instance : Finite Row := by
  apply Finite.of_surjective (![Row.first,Row.second,Row.third] : Fin 3 → Row)
  intro r
  cases r
  · exact ⟨0,rfl⟩
  · exact ⟨1,rfl⟩
  · exact ⟨2,rfl⟩

instance : Finite Part := by
  apply Finite.of_surjective (![Part.px,.py,.qx,.qy,.ux,.uy,.H,.Z,.d,.zeta] : Fin 10 → Part)
  intro i
  cases i
  · exact ⟨0,rfl⟩
  · exact ⟨1,rfl⟩
  · exact ⟨2,rfl⟩
  · exact ⟨3,rfl⟩
  · exact ⟨4,rfl⟩
  · exact ⟨5,rfl⟩
  · exact ⟨6,rfl⟩
  · exact ⟨7,rfl⟩
  · exact ⟨8,rfl⟩
  · exact ⟨9,rfl⟩

abbrev Cell := Fin 17 × Row × Part
def cell (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Cell) :=
  piece (stageAt (tickK ψ i.1) i.2.1) i.2.2

def liftField (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) : IntermediateField (observations ψ) K :=
  adjoin (observations ψ) (Set.range (cell ψ))

def asStage (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) (j : Row) : Stage (liftField ψ) :=
  let v (i : Part) : liftField ψ := ⟨cell ψ (k,j,i),subset_adjoin _ _ (Set.mem_range_self _)⟩
  ⟨(v .px,v .py),(v .qx,v .qy),(v .ux,v .uy),v .H,v .Z,v .d,v .zeta⟩

def lifted (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) : Tick (liftField ψ) :=
  ⟨asStage ψ k .first,asStage ψ k .second,asStage ψ k .third⟩

theorem liftedValue (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : Fin 17) (i : Tag) :
    (liftField ψ).val (value (lifted ψ k) i) = value (tickK ψ k) i := by
  rw [map_value]
  rfl

theorem scalar (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (b : ℝ) :
    A (hardware ψ) (realEval ψ) (fun _ => b) := by
  change IsAlgebraic (hardware ψ) (ψ (algebraMap ℂ (ChartPt → ℂ) (b : ℂ)))
  rw [ψ.commutes]
  exact IsAlgebraic.tower_top (hardware ψ) (isAlgebraic_algebraMap (b : ℂ))

theorem pieceAlg {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (s : ChartPt → StageInput)
    (h : Inputs (hardware ψ) (realEval ψ) s) (j : Part) :
    IsAlgebraic (hardware ψ) (piece (evalStage ψ s) j) := by
  have H : A (hardware ψ) (realEval ψ) (fun t => (s t).H) := ((h.n.mul h.n).sub (h.q.dot h.q)).sqrt
  have D := (scalar ψ 1).add (h.u.dot h.u)
  have P := H.sub (h.u.dot h.q)
  have E := ((P.mul P).sub (D.mul ((h.n.mul h.n).sub (scalar ψ 1)))).sqrt
  have Z := H.sub ((P.sub E).div D)
  have r := h.q.inside H
  have t := (h.u.dot (h.p.advance (scalar ψ 3) r)).div ((scalar ψ 1).sub (h.u.dot r))
  cases j
  · exact h.p.1
  · exact h.p.2
  · exact h.q.1
  · exact h.q.2
  · exact h.u.1
  · exact h.u.2
  · exact H
  · exact Z
  · exact h.d
  · exact t

set_option maxHeartbeats 1800000 in
theorem cellAlg (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Cell) :
    IsAlgebraic (hardware ψ) (cell ψ i) := by
  obtain ⟨k,j,m⟩ := i
  let x := fun t : ChartPt => Record.unpack t.val
  have sl : V (hardware ψ) (realEval ψ) (fun t => Record.slope (x t)) :=
    ⟨(angleAt ψ 9 (by decide)).tan, (angleAt ψ 10 (by decide)).tan⟩
  have off : V (hardware ψ) (realEval ψ) (fun t => (x t).offset) := ⟨linear ψ 5,linear ψ 6⟩
  have u (r : Fin 3) : V (hardware ψ) (realEval ψ)
      (fun t => Record.face ((x t).rotor r) (Record.clock20 17 k)) := by
    refine spin (fun t => (x t).rotor r) ?_ ?_ ?_ k.val
    · fin_cases r
      · exact angleAt ψ 3 (by decide)
      · exact angleAt ψ 4 (by decide)
      · exact angleAt ψ 5 (by decide)
    · fin_cases r
      · exact angleAt ψ 6 (by decide)
      · exact angleAt ψ 7 (by decide)
      · exact angleAt ψ 8 (by decide)
    · fin_cases r
      · exact turns ψ 0
      · exact turns ψ 1
      · exact turns ψ 2
  have a : Inputs (hardware ψ) (realEval ψ) (fun t => (snap k t).one) :=
    ⟨off.advance (scalar ψ 6) sl,sl.inside ((scalar ψ 1).add (sl.dot sl)).sqrt,
      u 0,linear ψ 0,linear ψ 4⟩
  have b := algebraicStage (scalar ψ) a
  have c : Inputs (hardware ψ) (realEval ψ) (fun t => (snap k t).two) :=
    ⟨b.1,b.2,u 1,linear ψ 1,linear ψ 4⟩
  have d := algebraicStage (scalar ψ) c
  have e : Inputs (hardware ψ) (realEval ψ) (fun t => (snap k t).three) :=
    ⟨d.1,d.2,u 2,linear ψ 2,linear ψ 3⟩
  cases j
  · exact pieceAlg _ a m
  · exact pieceAlg _ c m
  · exact pieceAlg _ e m

theorem finiteLift {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (h : Faithful ψ) :
    FiniteDimensional (observations ψ) (liftField ψ) := by
  apply IntermediateField.finiteDimensional_adjoin
  rintro _ ⟨i,rfl⟩
  have hi := exchange (r:=raw ψ) (measuredIndependent h)
    (fun j => graphAlg ψ (first j)) (cellAlg ψ i)
  apply IsAlgebraic.isIntegral
  apply IntermediateField.isAlgebraic_adjoin_iff.mpr
  apply IsAlgebraic.tower_top_of_subalgebra_le _ (IntermediateField.isAlgebraic_adjoin_iff.mp hi)
  apply Algebra.adjoin_mono
  rintro _ ⟨j,rfl⟩
  exact ⟨Fin.castLE (by decide : 18 ≤ 34) j,rfl⟩

#print axioms liftedValue
#print axioms cellAlg
#print axioms finiteLift
end Wedge.Graph
end

