import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

open Matrix

/-! Native Jacobian rank from the two factored minors.

The native order is speed 0,1,2, tilt 3,4,5, phase 6,7,8, then the
nine remaining hardware coordinates. The two screen coordinates of a
sample use the same tick. The column upper bound is proved by explicitly
eliminating the speed columns of the first block. -/
noncomputable section
namespace Wedge.NativeRank

abbrev Native := Matrix (Fin 34) (Fin 18) ℝ
abbrev Rows := Matrix (Fin 34) (Fin 34) ℝ
abbrev Pair := Fin 18 ⊕ Fin 18
abbrev Reduced := Fin 15 ⊕ Fin 18

def ticks : Rows := diagonal (fun i => ((i.val / 2 : ℕ) : ℝ))

theorem ticks_apply (J : Native) (i : Fin 34) (j : Fin 18) :
    (ticks * J) i j = ((i.val / 2 : ℕ) : ℝ) * J i j := by
  rw [ticks,diagonal_mul]

def speed (j : Fin 3) : Fin 18 := ⟨j.val,by omega⟩
def phase (j : Fin 3) : Fin 18 := ⟨j.val+6,by omega⟩
def retained (j : Fin 15) : Fin 18 := ⟨j.val+3,by omega⟩

def ClockLaw (J : Native) (D : Rows) (c : ℝ) : Prop :=
  ∀ (i : Fin 34) (j : Fin 3), J i (speed j) = c * (D*J) i (phase j)

def thin (J : Native) (D : Rows) : Matrix (Fin 34) Reduced ℝ :=
  fromCols (J.submatrix id retained) (D*J)

/-- Each omitted column is a scalar multiple of a retained column. -/
def restore (c : ℝ) : Matrix Reduced Pair ℝ :=
  Matrix.of fun k j => match j with
    | Sum.inr b => if k=Sum.inr b then 1 else 0
    | Sum.inl a =>
      if h : a.val < 3 then if k=Sum.inr (phase ⟨a.val,h⟩) then c else 0
      else if k=Sum.inl (⟨a.val-3,by omega⟩ : Fin 15) then 1 else 0


theorem full_factor (J : Native) (D : Rows) (c : ℝ) (law : ClockLaw J D c) :
    fromCols J (D*J) = thin J D * restore c := by
  ext i j
  cases j with
  | inr j =>
    simp [Matrix.mul_apply,restore,mul_ite,thin]
  | inl j =>
    by_cases h : j.val < 3
    · have eq := law i ⟨j.val,h⟩
      change J i j = c * (D*J) i (phase ⟨j.val,h⟩) at eq
      rw [fromCols_apply_inl,Matrix.mul_apply,eq]
      simp [restore,h,mul_ite,thin,mul_comm]
    · have hretain : retained (⟨j.val-3,by omega⟩ : Fin 15)=j := Fin.ext (by
        change j.val-3+3=j.val
        omega)
      rw [fromCols_apply_inl,Matrix.mul_apply]
      simp [restore,h,mul_ite,thin,hretain]

theorem rank_upper (J : Native) (D : Rows) (c : ℝ) (law : ClockLaw J D c) :
    (fromCols J (D*J)).rank ≤ 33 := by
  rw [full_factor J D c law]
  apply (rank_mul_le_left _ _).trans
  simpa [Reduced,Fintype.card_sum] using (thin J D).rank_le_card_width

/-- A square injective minor after any row and column maps certifies
a lower bound on the full matrix. The maps need not be invertible. -/
theorem minor_lower {m n : Type} [Fintype n] {r : ℕ}
    (A : Matrix m n ℝ) [Fintype m] (R : Matrix (Fin r) m ℝ)
    (C : Matrix n (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ)
    (inj : Function.Injective M.mulVec) (eq : M = R*A*C) : r ≤ A.rank := by
  calc
    r = M.rank := by rw [rank_of_isUnit M (mulVec_injective_iff_isUnit.mp inj),Fintype.card_fin]
    _ = (R*A*C).rank := congrArg Matrix.rank eq
    _ ≤ (R*A).rank := rank_mul_le_left _ _
    _ ≤ A.rank := rank_mul_le_right _ _

/-- The two certified squares apply to the original parameter basis. -/
theorem native_rank {J : Native} {D : Rows} {c : ℝ}
    (law : ClockLaw J D c)
    (R18 : Matrix (Fin 18) (Fin 34) ℝ) (C18 : Matrix (Fin 18) (Fin 18) ℝ)
    (R33 : Matrix (Fin 33) (Fin 34) ℝ) (C33 : Matrix Pair (Fin 33) ℝ)
    {M18 : Matrix (Fin 18) (Fin 18) ℝ} {M33 : Matrix (Fin 33) (Fin 33) ℝ}
    (inj18 : Function.Injective M18.mulVec) (inj33 : Function.Injective M33.mulVec)
    (eq18 : M18=R18*J*C18) (eq33 : M33=R33*(fromCols J (D*J))*C33) :
    J.rank=18 ∧ (fromCols J (D*J)).rank=33 := by
  have upper : J.rank ≤ 18 := by simpa using J.rank_le_card_width
  exact ⟨Nat.le_antisymm upper (minor_lower _ _ _ _ inj18 eq18),
    Nat.le_antisymm (rank_upper J D c law) (minor_lower _ _ _ _ inj33 eq33)⟩

def firstRows (r : ℕ) : Matrix (Fin r) (Fin 34) ℝ :=
  Matrix.of fun i j => if j.val=i.val then 1 else 0

theorem firstRows_apply {r : ℕ} (hr : r ≤ 34) {n : Type} (M : Matrix (Fin 34) n ℝ)
    (i : Fin r) (j : n) : (firstRows r*M) i j = M (Fin.castLE hr i) j := by
  rw [Matrix.mul_apply,Finset.sum_eq_single (Fin.castLE hr i)]
  · simp [firstRows]
  · intro k _ ne
    have no : k.val ≠ i.val := fun eq => ne (Fin.ext eq)
    simp [firstRows,no]
  · intro bad
    exact (bad (Finset.mem_univ _)).elim

/-- Original 20 Hz schedule. A speed in hertz varies the phase at row
k by (2π/20) k times the phase derivative in radians. -/
theorem native20 {J : Native}
    (law : ∀ (i : Fin 34) (j : Fin 3),
      J i (speed j) = (2*Real.pi/20) * (ticks*J) i (phase j))
    (C18 : Matrix (Fin 18) (Fin 18) ℝ) (C33 : Matrix Pair (Fin 33) ℝ)
    {M18 : Matrix (Fin 18) (Fin 18) ℝ} {M33 : Matrix (Fin 33) (Fin 33) ℝ}
    (inj18 : Function.Injective M18.mulVec) (inj33 : Function.Injective M33.mulVec)
    (eq18 : M18=firstRows 18*J*C18)
    (eq33 : M33=firstRows 33*(fromCols J (ticks*J))*C33) :
    J.rank=18 ∧ (fromCols J (ticks*J)).rank=33 :=
  native_rank (J:=J) (D:=ticks) (c:=2*Real.pi/20) law
    _ C18 _ C33 inj18 inj33 eq18 eq33

#print axioms full_factor
#print axioms rank_upper
#print axioms minor_lower
#print axioms native_rank
#print axioms firstRows_apply
#print axioms native20
end Wedge.NativeRank
