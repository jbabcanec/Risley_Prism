import SeriesJet
import SeriesArithmetic
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

def co (i : Fin 3) (z : ℝ) := cos (freq i*z)
def si (i : Fin 3) (z : ℝ) := sin (freq i*z)

theorem aco (i : Fin 3) : AnalyticAt ℝ (co i) 0 :=
  Real.analyticAt_cos.comp (f:=fun z => freq i*z) (analyticAt_const.mul analyticAt_id)
theorem asi (i : Fin 3) : AnalyticAt ℝ (si i) 0 :=
  Real.analyticAt_sin.comp (f:=fun z => freq i*z) (analyticAt_const.mul analyticAt_id)

theorem co_si (i : Fin 3) (k : ℕ) :
    term (co i) k = rat (spin i.val k).1 ∧ term (si i) k = rat (spin i.val k).2 := by
  induction k with
  | zero => simp [co,si,spin]
  | succ n h =>
    have dc : deriv (co i) = fun z => -freq i * si i z := by
      ext z
      have v := (((hasDerivAt_id' z).const_mul (freq i)).cos).deriv
      exact v.trans (by unfold si; ring)
    have ds : deriv (si i) = fun z => freq i * co i z := by
      ext z
      have v := (((hasDerivAt_id' z).const_mul (freq i)).sin).deriv
      exact v.trans (by unfold co; ring)
    let f : Fr := ⟨if i.val = 0 then 1 else if i.val = 1 then 5 else 25,n+1⟩
    have fr : rat f = freq i / (n+1:ℝ) := by fin_cases i <;> norm_num [f,rat,freq]
    change term (co i) (n+1) = rat (-f*(spin i.val n).2) ∧
      term (si i) (n+1) = rat (f*(spin i.val n).1)
    rw [step_term,step_term,dc,ds,times _ (asi i),times _ (aco i),h.1,h.2,
      multiply,multiply,negative,fr]
    constructor <;> ring

def firstW (i : Fin 3) (z : ℝ) := (lead i z).1
def secondW (i : Fin 3) (z : ℝ) := (lead i z).2
def off (i : Fin 3) := ((i.val:ℝ)+1)/10

theorem af (i : Fin 3) : AnalyticAt ℝ (firstW i) 0 :=
  (aco i).sub (show AnalyticAt ℝ (fun z => off i * si i z) 0 from analyticAt_const.mul (asi i))
theorem asnd (i : Fin 3) : AnalyticAt ℝ (secondW i) 0 :=
  (asi i).add (show AnalyticAt ℝ (fun z => off i * co i z) 0 from analyticAt_const.mul (aco i))

theorem wave_terms (i : Fin 3) (n : ℕ) :
    term (firstW i) n = rat (wave 0 n i.val) ∧ term (secondW i) n = rat (wave 1 n i.val) := by
  let m : Fr := ⟨i.val+1,10⟩
  have mt : rat m = off i := by simp [m,rat,off]
  have nm : m.den ≠ 0 := by change (10:ℤ) ≠ 0; decide
  obtain ⟨c,s⟩ := spin_denom i.val n
  obtain ⟨u,v⟩ := co_si i n
  constructor
  · change term (fun z => co i z - off i * si i z) n =
      rat ((spin i.val n).1 + -(m * (spin i.val n).2))
    rw [minus _ (aco i) (g:=fun z => off i*si i z) (analyticAt_const.mul (asi i)),
      times _ (asi i),u,v,add _ _ c (show (-(m * (spin i.val n).2)).den ≠ 0 from denom_mul nm s),
      negative,multiply,mt,sub_eq_add_neg]
  · change term (fun z => si i z + off i * co i z) n =
      rat ((spin i.val n).2 + m * (spin i.val n).1)
    rw [plus _ (asi i) (g:=fun z => off i*co i z) (analyticAt_const.mul (aco i)),
      times _ (aco i),u,v,add _ _ s (denom_mul nm c),multiply,mt]

#print axioms co_si
#print axioms wave_terms
end Wedge.Fold.Physical.SeriesCheck
