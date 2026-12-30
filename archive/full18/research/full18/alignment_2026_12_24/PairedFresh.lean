import PairedTestValue
import MixedTests

/-! At the flat scanner the first fresh-glass tests evaluate to
seven, four and minus four. The middle face has squared norm zero. -/
noncomputable section
namespace Wedge.Paired
open Wedge.Graph Wedge.Tangent Wedge.Witness Wedge.AnalyticOptics
open Wedge.Terminal Wedge.Angular Wedge.Mixed
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ : ChartMap K}

theorem glass_test (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :
    TestValue ψ (indexSq (stage (tickK ψ k) i)) 4 := by
  rw [glass_sq]
  let f (x : Record.Parameters) := ((Record.unpack x).rotor i).glass
  have a : AnalyticOnNhd ℝ f allowed := fun x _ => (Record.unpackAnalytic x).index i
  have e : f (Dimension.seed 0) = 2 := by fin_cases i <;> rfl
  exact ⟨fun x => f x * f x,a.mul a,rfl,by norm_num [e]⟩

theorem face_test (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :
    TestValue ψ (dot (stage (tickK ψ k) i).u (stage (tickK ψ k) i).u) 0 := by
  rw [stage_u]
  apply TestValue.norm ψ _ (uAt i _)
  have e : ((Record.unpack (Dimension.seed 0)).rotor i).wedge = 0 := by fin_cases i <;> rfl
  simp [Tangent.u,Record.face,e]

theorem beam_test (ψ : ChartMap K) (k : Fin 17) :
    TestValue ψ (dot (tickK ψ k).a.q (tickK ψ k).a.q) 0 := by
  let q (x : Record.Parameters) := Record.momentum (Record.unpack x)
  have a : AnalyticOnNhd ℝ q allowed :=
    fun x hx => (Record.snapshotAnalytic (Record.unpackAnalytic x) hx.1.chart 0).q
  have m : (Record.unpack (Dimension.seed 0)).beam = (0,0) := rfl
  have z : q (Dimension.seed 0) = (0,0) := by
    simp [q,Record.momentum,Record.slope,m,inside]
  exact TestValue.norm ψ q a z

theorem middle_ne (h : Specialization.Faithful ψ) (k : Fin 17) :
    dot (tickK ψ k).b.u (tickK ψ k).b.u ≠ 1 := by
  apply sub_ne_zero.mp
  exact ((face_test ψ k 1).sub (TestValue.one ψ)).ne h (by norm_num)

theorem fresh (h : Specialization.Faithful ψ) (k : Fin 17) :
    Mixed.Fresh (tickK ψ k).a (Angular.indexSq (tickK ψ k).b) := by
  let a := (tickK ψ k).a
  let b := (tickK ψ k).b
  have u : TestValue ψ (dot a.u a.u) 0 := face_test ψ k 0
  have i : TestValue ψ (indexSq a) 4 := glass_test ψ k 0
  have j : TestValue ψ (indexSq b) 4 := glass_test ψ k 1
  have d : TestValue ψ a.D (1+0) := (TestValue.one ψ).add u
  have axial : TestValue ψ (a.H * a.H) (4-0) := by
    have eq : a.H * a.H = indexSq a - dot a.q a.q := by
      unfold indexSq
      ring
    rw [eq]
    exact i.sub (beam_test ψ k)
  have v := axial.add (j.sub (TestValue.one ψ))
  have r := i.sub (TestValue.one ψ)
  exact ⟨v.ne h (by norm_num),((d.mul v).sub r).ne h (by norm_num),
    (((d.sub (TestValue.two ψ)).mul v).add r).ne h (by norm_num)⟩

#print axioms glass_test
#print axioms face_test
#print axioms beam_test
#print axioms middle_ne
#print axioms fresh
end Wedge.Paired
