import SplitLevels

/-! Apply the finite branch-set obstruction to the wedge factorization.
The coefficient field K contains the earlier optical functions and
the two split roots. The independent variable of K(g) is the wedge
magnitude g. The finite extension E may contain extra constants.
We impose explicit orbit and field hypotheses, without assuming that
the moving upstream angle automatically supplies them. -/
noncomputable section
namespace Wedge.SplitLevels
open Wedge.Terminal Wedge.Radicals Wedge.LastAxis
variable {K E L : Type} [Field K] [Field E] [Field L] [CharZero K]
    [Algebra (RatFunc K) E] [FiniteDimensional (RatFunc K) E]

omit [CharZero K] [FiniteDimensional (RatFunc K) E] in
def coeff (φ : E →+* L) (v : K) := φ (algebraMap (RatFunc K) E (RatFunc.C v))

omit [CharZero K] [FiniteDimensional (RatFunc K) E] in
def wedge (K : Type) [Field K] [Algebra (RatFunc K) E] (φ : E →+* L) :=
  φ (algebraMap (RatFunc K) E RatFunc.X)

omit [CharZero K] [FiniteDimensional (RatFunc K) E] in
theorem splitValue (φ : E →+* L) (v x y : K) :
    φ (algebraMap (RatFunc K) E (splitRad v x y)) =
      coeff φ v * (wedge K φ - coeff φ x) * (wedge K φ - coeff φ y) := by
  simp only [coeff,wedge,splitRad,GlassLevels.rad,map_mul,map_sub]
  ring

/-- E is a candidate finite extension for a purported square root.
Only representation of the hypothetical witness in E is needed. -/
theorem excludeWedge (φ : E →+* L) (F B : Base L)
    {a : Stage L} {N R : L} (roots : SnellRoots a N R)
    (e : L × L) (unit : dot e e = 1)
    (tilt : a.u = (wedge K φ * e.1, wedge K φ * e.2))
    {v x y : K} (s : SplitKick (dot a.q a.q) a.H N (dot e a.q)
      (coeff φ v) (coeff φ x) (coeff φ y))
    (nv : v ≠ 0) (xy : x ≠ y) (wh : F.mem (dot e a.q)) (vh : F.mem (coeff φ v))
    (hr : ¬ F.mem a.H) (two : (2:L) ≠ 0) (wn : dot e a.q ≠ 0)
    (xOrbit : ¬ F.mem (coeff φ x) → (rootsOrbit E x).Infinite)
    (yOrbit : ¬ F.mem (coeff φ y) → (rootsOrbit E y).Infinite)
    (lift : B.mem R → ∃ z : E, φ z = R) :
    ¬ B.mem R := by
  intro r
  obtain ⟨z,hz⟩ := lift r
  have eq : z*z = algebraMap (RatFunc K) E (splitRad v x y) := by
    apply φ.injective
    rw [map_mul,hz,roots.exitRoot,splitValue,exitFactor a N (wedge K φ) e unit tilt s]
  cases s.moving F wh vh hr two wn with
  | inl nx => exact movingRoot (xOrbit nx) ⟨v,y,nv,xy,z,eq⟩
  | inr ny =>
    have swap : splitRad v x y = splitRad v y x := by unfold splitRad; ring
    rw [swap] at eq
    exact movingRoot (yOrbit ny) ⟨v,x,nv,Ne.symm xy,z,eq⟩

#print axioms excludeWedge
end Wedge.SplitLevels
