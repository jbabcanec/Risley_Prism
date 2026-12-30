import FormulaReduction

/-! A sign test uses finitely many positive sign bits of entire real
analytic functions. We enlarge rings of scalar functions while retaining
the property that every member admits a sign test. -/

noncomputable section
namespace Wedge.Formula
open Set Wedge.Tame Wedge.Tenth
set_option maxHeartbeats 2400000
set_option maxRecDepth 4000

namespace Signs

abbrev Scalar := Trials → ℝ

def Known (P : Trials → Prop) : Prop :=
  ∃ F : Set Scalar, F.Finite ∧ (∀ f ∈ F, AnalyticOnNhd ℝ f univ) ∧
    ∀ x y : Trials, (∀ f ∈ F, (0 < f x ↔ 0 < f y)) → (P x ↔ P y)

variable {P Q : Trials → Prop}

theorem Known.change (h : Known P) (e : ∀ z, P z ↔ Q z) : Known Q := by
  have : P = Q := funext fun z => propext (e z)
  exact this ▸ h

theorem Known.neg (h : Known P) : Known (fun z => ¬ P z) := by
  obtain ⟨F,c,a,s⟩ := h
  exact ⟨F,c,a,fun x y w => not_congr (s x y w)⟩

theorem Known.binary (g : Prop → Prop → Prop) (h : Known P) (k : Known Q) :
    Known (fun z => g (P z) (Q z)) := by
  obtain ⟨F,c,a,s⟩ := h
  obtain ⟨G,d,b,t⟩ := k
  refine ⟨F ∪ G,c.union d,fun f h => h.elim (a f) (b f),?_⟩
  intro x y e
  change g (P x) (Q x) ↔ g (P y) (Q y)
  rw [s x y (fun f w => e f (Or.inl w)), t x y (fun f w => e f (Or.inr w))]

theorem Known.and (h : Known P) (k : Known Q) : Known (fun z => P z ∧ Q z) :=
  Known.binary And h k

theorem Known.or (h : Known P) (k : Known Q) : Known (fun z => P z ∨ Q z) :=
  Known.binary Or h k

theorem Known.all {ι : Type} [Fintype ι] {A : Trials → ι → Prop}
    (h : ∀ i, Known (fun z => A z i)) : Known (fun z => ∀ i, A z i) := by
  unfold Known at *
  choose F d a s using h
  refine ⟨⋃ i, F i,finite_iUnion d,?_,?_⟩
  · rintro f m
    obtain ⟨i,w⟩ := mem_iUnion.mp m
    exact a i f w
  exact fun x y e => forall_congr' fun i => s i x y fun f w => e f (mem_iUnion.mpr ⟨i,w⟩)

structure Family where
  has : Scalar → Prop
  analytic : ∀ {f}, AnalyticOnNhd ℝ f univ → has f
  add : ∀ {f g}, has f → has g → has (fun z => f z + g z)
  sub : ∀ {f g}, has f → has g → has (fun z => f z - g z)
  mul : ∀ {f g}, has f → has g → has (fun z => f z * g z)
  pos : ∀ {f}, has f → Known (fun z => 0 < f z)

namespace Family

def base : Family where
  has f := AnalyticOnNhd ℝ f univ
  analytic h := h
  add p q z h := (p z h).add (q z h)
  sub p q z h := (p z h).sub (q z h)
  mul p q z h := (p z h).mul (q z h)
  pos {f} h := ⟨{f},finite_singleton _,fun _ m => (mem_singleton_iff.mp m).symm ▸ h,
    fun _ _ e => e f rfl⟩

variable (R : Family) {f g : Scalar}

theorem const (a : ℝ) : R.has (fun _ => a) :=
  R.analytic fun _ _ => analyticAt_const

theorem lt (p : R.has f) (q : R.has g) : Known (fun z => f z < g z) :=
  (R.pos (R.sub q p)).change (fun _ => sub_pos)

theorem le (p : R.has f) (q : R.has g) : Known (fun z => f z ≤ g z) :=
  (R.lt q p).neg.change fun _ => not_lt

theorem eq (p : R.has f) (q : R.has g) : Known (fun z => f z = g z) :=
  ((R.le p q).and (R.le q p)).change fun _ => le_antisymm_iff.symm

def Extends (S : Family) := ∀ {f}, R.has f → S.has f

def split (sign : Known P) [DecidablePred P] : Family where
  has f := ∃ a b, R.has a ∧ R.has b ∧ ∀ z, f z = if P z then a z else b z
  analytic {f} h := ⟨f,f,R.analytic h,R.analytic h,fun z => by simp⟩
  add := by
    rintro f g ⟨a,b,ha,hb,p⟩ ⟨c,d,hc,hd,q⟩
    refine ⟨_,_,R.add ha hc,R.add hb hd,fun z => ?_⟩
    simp only [p z,q z]
    split <;> rfl
  sub := by
    rintro f g ⟨a,b,ha,hb,p⟩ ⟨c,d,hc,hd,q⟩
    refine ⟨_,_,R.sub ha hc,R.sub hb hd,fun z => ?_⟩
    simp only [p z,q z]
    split <;> rfl
  mul := by
    rintro f g ⟨a,b,ha,hb,p⟩ ⟨c,d,hc,hd,q⟩
    refine ⟨_,_,R.mul ha hc,R.mul hb hd,fun z => ?_⟩
    simp only [p z,q z]
    split <;> rfl
  pos := by
    rintro f ⟨a,b,ha,hb,p⟩
    apply ((sign.and (R.pos ha)).or (sign.neg.and (R.pos hb))).change
    intro z
    rw [p z]
    by_cases e : P z <;> simp [e]

theorem split_extends (sign : Known P) [DecidablePred P] : R.Extends (R.split sign) :=
  fun {f} h => ⟨f,f,h,h,fun _ => by simp⟩

end Family
#print axioms Known.all
#print axioms Family.base
#print axioms Family.split
#print axioms Family.split_extends
end Signs
end Wedge.Formula
