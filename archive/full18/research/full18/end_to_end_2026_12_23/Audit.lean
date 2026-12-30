import TrigCells
import LocalBound
import Score

namespace PhaseScan

abbrev LPoint := ℤ × ℤ

structure RunData where
  ticks : ℕ
  turns : ℕ
  size : ℕ
  radiusSq : ℤ
  outer : ℕ
  anchor : LPoint
  raw : ℕ → LPoint
  offset : ℕ → ℤ
  forward : ℕ → ℕ
  backward : ℕ → ℕ
  index : ℕ → ℕ
  four : ℕ → LPoint

structure RayCell where
  valid : Bool
  x : IBox
  y : IBox

def rotateCell (p q : IBox × IBox) : RayCell :=
  let a := localX q.1 q.2
  let b := localY q.1 q.2
  ⟨validLocal q.1 q.2,(p.2.mul a).sub (p.1.mul b),(p.1.mul a).add (p.2.mul b)⟩

def withinCell (b : RayCell) (z : LPoint) (R : ℤ) :=
  b.valid && score b.x b.y z.1 z.2 R

def fetch {α : Type} (a : Array α) (f : ℕ → α) (i : ℕ) : α :=
  if hi : i < a.size then a[i] else f i

private theorem fetch_ofFn {α : Type} (n : ℕ) (f : ℕ → α) :
    fetch (Array.ofFn (fun i : Fin n => f i)) f = f := by
  funext i
  unfold fetch
  split
  · simp
  · rfl

def every (n : ℕ) (f : ℕ → Bool) : Bool := (List.range n).all f

theorem every_ok {n : ℕ} {f : ℕ → Bool} (h : every n f = true)
    {i : ℕ} (hi : i < n) : f i = true :=
  List.all_eq_true.mp h _ (List.mem_range.mpr hi)

namespace RunData
variable (d : RunData)

def count := d.ticks*d.turns

def shifted (i : ℕ) : LPoint :=
  ((d.raw i).1 - d.anchor.1,(d.raw i).2 - d.anchor.2)

def sqRadius (i : ℕ) := (d.raw i).1^2+(d.raw i).2^2

def cell (i : ℕ) := rotateCell (cone (i%d.ticks : ℕ) d.ticks)
  (cone (d.offset i) (5*d.ticks))

def phaseList := Array.ofFn (fun i : Fin d.ticks => cone i d.ticks)

def table : Array RayCell :=
  let a := d.phaseList
  Array.ofFn (fun i : Fin d.count =>
    rotateCell (fetch a (fun k : ℕ => cone k d.ticks) (i.val%d.ticks))
      (cone (d.offset i) (5*d.ticks)))

theorem cells_eq : fetch d.table d.cell = d.cell := by
  have a : fetch d.phaseList (fun k : ℕ => cone k d.ticks) = fun k : ℕ => cone k d.ticks :=
    fetch_ofFn d.ticks (fun k : ℕ => cone k d.ticks)
  unfold table
  simp only [a]
  exact fetch_ofFn d.count d.cell

def checkKnot (f : ℕ → RayCell) (i : ℕ) : Bool :=
  decide (|d.offset i| ≤ 5*(d.ticks:ℤ)) &&
  decide (|d.offset ((i+1)%d.count) - d.offset i| ≤ 1) &&
  decide (d.backward i < d.size) &&
  withinCell (f i) (d.shifted (d.backward i)) d.radiusSq

def checkPixel (f : ℕ → RayCell) (j : ℕ) : Bool :=
  decide (d.sqRadius j ≤ d.radiusSq) && decide (d.forward j < d.count) &&
  withinCell (f (d.forward j)) (d.shifted j) d.radiusSq

def checkKey (i : ℕ) : Bool :=
  decide (d.index i < d.size) && decide (d.raw (d.index i) = d.four i)

def audit : Bool :=
  let a := d.table
  let f := fetch a d.cell
  decide (0 < d.ticks) && decide (0 < d.turns) &&
  decide (0 ≤ d.radiusSq) && decide (d.outer < d.size) &&
  decide (d.sqRadius d.outer = d.radiusSq) &&
  every 4 d.checkKey && every d.count (d.checkKnot f) && every d.size (d.checkPixel f)

structure Passed : Prop where
  ticks : 0 < d.ticks
  turns : 0 < d.turns
  radius : 0 ≤ d.radiusSq
  outer : d.outer < d.size
  attained : d.sqRadius d.outer = d.radiusSq
  keys : ∀ i, i < 4 → d.index i < d.size ∧ d.raw (d.index i) = d.four i
  knots : ∀ i, i < d.count → |d.offset i| ≤ 5*(d.ticks:ℤ) ∧
    |d.offset ((i+1)%d.count) - d.offset i| ≤ 1 ∧ d.backward i < d.size ∧
    withinCell (d.cell i) (d.shifted (d.backward i)) d.radiusSq = true
  pixels : ∀ j, j < d.size → d.sqRadius j ≤ d.radiusSq ∧ d.forward j < d.count ∧
    withinCell (d.cell (d.forward j)) (d.shifted j) d.radiusSq = true

theorem audit_ok (h : d.audit = true) : d.Passed := by
  simp only [audit,cells_eq,Bool.and_eq_true,decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨n,m⟩,r⟩,o⟩,e⟩,keys⟩,knots⟩,pix⟩ := h
  refine ⟨n,m,r,o,e,?_,?_,?_⟩
  · intro i hi
    simpa only [checkKey,Bool.and_eq_true,decide_eq_true_eq] using every_ok keys hi
  · intro i hi
    simpa only [checkKnot,Bool.and_eq_true,decide_eq_true_eq,and_assoc] using every_ok knots hi
  · intro i hi
    simpa only [checkPixel,Bool.and_eq_true,decide_eq_true_eq,and_assoc] using every_ok pix hi

end RunData
end PhaseScan

#print axioms PhaseScan.every_ok
#print axioms PhaseScan.RunData.cells_eq
#print axioms PhaseScan.RunData.audit_ok
