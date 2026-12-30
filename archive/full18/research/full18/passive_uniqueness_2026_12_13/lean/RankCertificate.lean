import Init

/-!
Exact rank certificates for the limiting matrices of rank_bridge.md §§1–2.

The generic proof turns L M = diag(scale) into injectivity in characteristic
zero. The lower half of the file gives the entries of the two rational matrices
as formulas. check.py appends the integer data in a temporary copy and asks
Lean's kernel to check all entries and the left inverse before applying witness.
-/
set_option maxRecDepth 10000
set_option maxHeartbeats 2000000
namespace Wedge.Minor
def sumN {R : Type} [Zero R] [Add R] : Nat → (Nat → R) → R
  | 0, _ => 0
  | n+1, f => sumN n f + f n

def product (n : Nat) (A B : Nat → Nat → Int) (i j : Nat) : Int :=
  sumN n (fun k => A i k * B k j)

def validRow (n : Nat) (A B : Nat → Nat → Int) (d : Nat → Int) (i : Nat) : Bool :=
  d i != 0 && (List.range n).all fun j =>
    product n A B i j == if i = j then d i else 0

open Lean.Grind
open Lean.Grind.Semiring
attribute [local instance] Ring.intCast Semiring.natCast

variable {K : Type} [Field K]

def applyM (n : Nat) (A : Nat → Nat → Int) (x : Nat → K) (i : Nat) : K :=
  sumN n fun j => (Int.cast (A i j) : K) * x j

theorem sum_congr {n : Nat} {a b : Nat → K} (h : ∀ i, i < n → a i = b i) :
    sumN n a = sumN n b := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumN, sumN, ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h n (Nat.lt_succ_self _)]

theorem sum_zero (n : Nat) : sumN n (fun _ => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumN, ih, add_zero]

theorem sum_add (n : Nat) (a b : Nat → K) :
    sumN n (fun i => a i + b i) = sumN n a + sumN n b := by
  induction n with
  | zero => simp only [sumN, add_zero]
  | succ n ih =>
    rw [sumN, sumN, sumN, ih]
    grind only

theorem sum_mul (n : Nat) (f : Nat → K) (a : K) :
    sumN n f * a = sumN n (fun i => f i * a) := by
  induction n with
  | zero => simp only [sumN, zero_mul]
  | succ n ih => rw [sumN, sumN, right_distrib, ih]

theorem mul_sum (n : Nat) (f : Nat → K) (a : K) :
    a * sumN n f = sumN n (fun i => a * f i) := by
  induction n with
  | zero => simp only [sumN, mul_zero]
  | succ n ih => rw [sumN, sumN, left_distrib, ih]

theorem sum_swap (n m : Nat) (f : Nat → Nat → K) :
    sumN n (fun i => sumN m (f i)) = sumN m (fun j => sumN n (fun i => f i j)) := by
  induction n with
  | zero => simp only [sumN, sum_zero]
  | succ n ih =>
    rw [sumN, ih]
    simp only [sumN, sum_add]

theorem sum_cast (n : Nat) (f : Nat → Int) :
    (Int.cast (sumN n f) : K) = sumN n (fun i => (Int.cast (f i) : K)) := by
  induction n with
  | zero => exact Ring.intCast_zero
  | succ n ih => rw [sumN, sumN, Ring.intCast_add, ih]

theorem compose (n : Nat) (A B : Nat → Nat → Int) (x : Nat → K) (i : Nat) :
    applyM n A (applyM n B x) i = applyM n (product n A B) x i := by
  simp only [applyM, product, sum_cast, Ring.intCast_mul, mul_sum, sum_mul, mul_assoc]
  exact sum_swap n n (fun k j => (Int.cast (A i k) : K) * ((Int.cast (B k j) : K) * x j))

theorem delta (n i : Nat) (c : K) :
    sumN n (fun j => if i = j then c else 0) = if i < n then c else 0 := by
  induction n with
  | zero => simp [sumN]
  | succ n ih =>
    rw [sumN, ih]
    by_cases h : i < n
    · simp only [if_pos h, if_neg (Nat.ne_of_lt h), if_pos (Nat.lt_succ_of_lt h), add_zero]
    · by_cases e : i = n
      · subst i
        rw [if_neg h, if_pos (show n = n from rfl), if_pos (Nat.lt_succ_self _)]
        rw [add_comm, add_zero]
      · have h' : ¬ i < n+1 := by omega
        simp only [if_neg h, if_neg e, if_neg h', add_zero]

theorem recovered (n : Nat) (A B : Nat → Nat → Int) (d : Nat → Int) (x : Nat → K)
    {i : Nat} (hi : i < n) (ok : validRow n A B d i = true) :
    applyM n A (applyM n B x) i = (Int.cast (d i) : K) * x i := by
  simp only [validRow, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at ok
  rw [compose, applyM]
  have step : ∀ j, j < n → (Int.cast (product n A B i j) : K) * x j =
      (if i = j then (Int.cast (d i) : K) * x i else 0) := by
    intro j hj
    rw [ok.2 j hj]
    by_cases h : i = j
    · subst j
      simp
    · simp only [if_neg h, Ring.intCast_zero, zero_mul]
  rw [sum_congr step, delta, if_pos hi]

/-- A successful integer check proves injectivity over every field of
characteristic zero. Values of x and y beyond the n columns are ignored. -/
theorem injective [IsCharP K 0] (n : Nat) (A B : Nat → Nat → Int) (d : Nat → Int)
    (ok : (List.range n).all (validRow n A B d) = true)
    (x y : Nat → K) (e : ∀ j, j < n → applyM n B x j = applyM n B y j) :
    ∀ i, i < n → x i = y i := by
  intro i hi
  have row := List.all_eq_true.mp ok i (List.mem_range.mpr hi)
  have nz : (Int.cast (d i) : K) ≠ 0 := by
    have h : d i ≠ 0 := by
      simp only [validRow, Bool.and_eq_true, bne_iff_ne] at row
      exact row.1
    intro hd
    apply h
    have t := (IsCharP.intCast_eq_zero_iff 0 (α := K) (d i)).mp hd
    simpa using t
  have r : (Int.cast (d i) : K) * x i = (Int.cast (d i) : K) * y i := by
    rw [← recovered n A B d x hi row, ← recovered n A B d y hi row]
    apply sum_congr
    intro j hj
    rw [e j hj]
  have a := Field.mul_inv_cancel nz
  grind only

/-! The limiting first 33 rows in rank_bridge.md §§1–2.
Use unreduced signed fractions to avoid any dependence on floating point.
A denominator of zero propagates through every operation, including division. -/
structure Fr where
  num : Int
  den : Int

namespace Fr

def z (a : Int) : Fr := ⟨a, 1⟩
instance : Add Fr := ⟨fun a b => ⟨a.num*b.den + b.num*a.den, a.den*b.den⟩⟩
instance : Neg Fr := ⟨fun a => ⟨-a.num, a.den⟩⟩
instance : Sub Fr := ⟨fun a b => a + (-b)⟩
instance : Mul Fr := ⟨fun a b => ⟨a.num*b.num, a.den*b.den⟩⟩
instance : Div Fr := ⟨fun a b => ⟨a.num*b.den*b.den, a.den*b.num*b.den⟩⟩

def value (r : Fr) : K := (Int.cast r.num : K) / (Int.cast r.den : K)
end Fr

open Fr

def index (j : Nat) : Fr := if j = 0 then ⟨4,3⟩ else if j = 1 then ⟨7,5⟩ else ⟨3,2⟩

def lever (j : Nat) : Fr :=
  z (100 + 6 * ((2 - j : Nat) : Int)) +
    (if j < 1 then z 3 / index 1 else z 0) +
    (if j < 2 then z 3 / index 2 else z 0)

/-- ∂ log L_j for a = n₁, n₂, n₃, g, d. -/
def dlog (a j : Nat) : Fr :=
  (if a = 4 then z 1 else if a = 3 then z ((2 - j : Nat) : Int)
   else if j < a then -(z 3 / (index a * index a)) else z 0) / lever j

def dc (a i j : Nat) : Fr :=
  let n := index j
  let l := lever j
  let δ := if a = j then z 1 else z 0
  if i = j then
    let r := n - z 1
    (-(δ / r) - z 2 * dlog a j) / (r*l*l)
  else
    (-dlog a i - δ/n - dlog a j) / (lever i * n * l)

/-- First column of rotation kω with tan(ω/2) = 1/t.
Carry the cosine and sine numerators with their common denominator. -/
structure Rotation where
  c : Int
  s : Int
  den : Int

def rot (t : Int) : Nat → Rotation
  | 0 => ⟨1,0,1⟩
  | k+1 =>
    let r := rot t k
    ⟨(t*t-1)*r.c - 2*t*r.s, 2*t*r.c + (t*t-1)*r.s, (t*t+1)*r.den⟩

def angle (k j : Nat) := rot (if j = 0 then 20 else if j = 1 then 10 else 4) k
def cosK (k j : Nat) : Fr := ⟨(angle k j).c, (angle k j).den⟩
def sinK (k j : Nat) : Fr := ⟨(angle k j).s, (angle k j).den⟩

/-- The fifteen U columns in the order used in the research note. -/
def base (k axis j : Nat) : Fr :=
  let u := cosK k
  let x := if axis = 0 then u else sinK k
  let y := if axis = 0 then (fun i => -sinK k i) else u
  let f := fun i => u i / (index i * lever i)
  let term := fun a b => dc (j-10) a b * x a * u b
  if j < 2 then (if axis = j then z 1 else z 0)
  else if j < 4 then (if axis = j-2 then -(f 0 + f 1 + f 2) else z 0)
  else if j < 7 then x (j-4)
  else if j < 10 then y (j-7)
  else -(term 0 0 + term 0 1 + term 1 1 + term 0 2 + term 1 2 + term 2 2)

/-- [U, DU, D²P]. At this witness P consists of columns 7,8,9 of U (zero based). -/
def full (i j : Nat) : Fr :=
  let k := i / 2
  let U := base k (i % 2)
  if j < 15 then U j else if j < 30 then z k * U (j-15)
  else z k * z k * U (j-30+7)

/-- For the first nine spots take U and the three speed columns DU[:,7..9]. -/
def entry (n i j : Nat) : Fr :=
  full i (if n = 18 ∧ 15 ≤ j then j+7 else j)

def agree (n : Nat) (B : Nat → Nat → Int) (d : Nat → Int) : Bool :=
  (List.range n).all fun i => d i != 0 && (List.range n).all fun j =>
    let r := entry n i j
    r.den != 0 && d i * r.num == B i j * r.den

def observe (n : Nat) (x : Nat → K) (i : Nat) : K :=
  sumN n fun j => (entry n i j).value * x j

theorem scale_eq [IsCharP K 0] (n : Nat) (B : Nat → Nat → Int) (d : Nat → Int)
    (ok : agree n B d = true) (x : Nat → K) {i : Nat} (hi : i < n) :
    (Int.cast (d i) : K) * observe n x i = applyM n B x i := by
  have r := List.all_eq_true.mp ok i (List.mem_range.mpr hi)
  simp only [Bool.and_eq_true, bne_iff_ne, List.all_eq_true, List.mem_range, beq_iff_eq] at r
  rw [observe, mul_sum, applyM]
  apply sum_congr
  intro j hj
  obtain ⟨den,eq⟩ := r.2 j hj
  have nz : (Int.cast (entry n i j).den : K) ≠ 0 := by
    intro he
    apply den
    have ht := (IsCharP.intCast_eq_zero_iff 0 (α := K) _).mp he
    simpa using ht
  have same := congrArg (fun z : Int => (Int.cast z : K)) eq
  simp only [Ring.intCast_mul] at same
  rw [← mul_assoc, Fr.value, Field.div_eq_mul_inv, ← mul_assoc, same, mul_assoc (Int.cast (B i j) : K) (Int.cast (entry n i j).den : K),
    Field.mul_inv_cancel nz, mul_one]

/-- Injectivity for the coefficient formulas, independent of how the
integer witness was generated. -/
theorem witness [IsCharP K 0] (n : Nat) (A B : Nat → Nat → Int) (d s : Nat → Int)
    (matchRows : agree n B d = true) (ok : (List.range n).all (validRow n A B s) = true)
    (x y : Nat → K) (e : ∀ j, j < n → observe n x j = observe n y j) :
    ∀ i, i < n → x i = y i := by
  apply injective n A B s ok x y
  intro j hj
  rw [← scale_eq n B d matchRows x hj, ← scale_eq n B d matchRows y hj, e j hj]

#print axioms witness
end Wedge.Minor
