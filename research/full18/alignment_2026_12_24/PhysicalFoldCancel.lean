import PhysicalFoldInputRates

/-! Cancellation of the exact axial linearization for every nearby
hardware setting, respecting the three different optical levers. -/
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal Wedge.Witness
set_option maxHeartbeats 2400000
set_option maxRecDepth 6000

def tripleRate (x : Coord) (u v z : Plane) :=
  let p := drift (x 11) (x 14) (originRate x) (launch x) u
  let a := push (x 11) (launch x) u
  let q := drift (x 12) (x 14) p a v
  let b := push (x 12) a v
  drift (x 13) (x 15) q b z

theorem lever_identity (x : Coord) (u v z : Plane) :
    tripleRate x u v z = gain x 0 • u + gain x 1 • v + gain x 2 • z := by
  have a : gain x 0 = (x 11-1)*(x 15+(2*x 14 + 3/x 12+3/x 13)) := rfl
  have b : gain x 1 = (x 12-1)*(x 15+(x 14+3/x 13)) := rfl
  have c : gain x 2 = (x 13-1)*(x 15+0) := rfl
  rw [a,b,c]
  ext <;> simp [tripleRate,drift,push,originRate,length0,div_eq_mul_inv] <;> ring

theorem triple_lead (w : Full) (hg : ∀ i, 0 < gain w.2 i) :
    tripleRate w.2 (rotorRate w 0) (rotorRate w 1) (rotorRate w 2) =
      ∑ i : Fin 3, lead i w.1.1 := by
  have aux (i : Fin 3) : gain w.2 i • rotorRate w i = lead i w.1.1 :=
    smul_inv_smul₀ (hg i).ne' _
  rw [lever_identity,aux,aux,aux,Fin.sum_univ_three]

theorem scanner_rate (w : Full)
    (n₁ : 0 < w.2 11) (n₂ : 0 < w.2 12) (n₃ : 0 < w.2 13)
    (hg : ∀ i, 0 < gain w.2 i) :
    HasDerivAt (fun e => (Record.snapshot (native (line w e)) 1).screen)
      (∑ i : Fin 3, lead i w.1.1) 0 := by
  let s := fun e => Record.snapshot (native (line w e)) 1
  have hq : (s 0).q = 0 := by
    simp [s,Record.snapshot,Record.momentum,Record.lengthSq,Record.slope,native,
      line,q,dot,inside]
  have hu (i : Fin 3) : Record.face ((native (line w 0)).rotor i) 1 = 0 := by
    simp [Record.face,native,line]
  obtain ⟨q₁,ds₁,dp₁⟩ := stage_velocity (fun e => (s e).one) (w.2 11) (w.2 14) n₁
    (fun _ => rfl) (fun _ => rfl) hq (hu 0) (entry_rate w) (beam_rate w)
    (rotor_rate w 0 (hg 0))
  obtain ⟨q₂,ds₂,dp₂⟩ := stage_velocity (fun e => (s e).two) (w.2 12) (w.2 14) n₂
    (fun _ => rfl) (fun _ => rfl) q₁ (hu 1) dp₁ ds₁ (rotor_rate w 1 (hg 1))
  have last := stage_velocity (fun e => (s e).three) (w.2 13) (w.2 15) n₃
    (fun _ => rfl) (fun _ => rfl) q₂ (hu 2) dp₂ ds₂ (rotor_rate w 2 (hg 2))
  rw [← triple_lead w hg]
  exact last.2.2

theorem cancellation (w : Full)
    (n₁ : 0 < w.2 11) (n₂ : 0 < w.2 12) (n₃ : 0 < w.2 13)
    (hg : ∀ i, 0 < gain w.2 i) :
    HasDerivAt (fun e => single (line w e)) 0 0 := by
  let L := ∑ i : Fin 3, lead i w.1.1
  have h : HasDerivAt (fun e => base unitTime (line w e).1 0) L 0 := by
    have p := (hasDerivAt_const (0:ℝ) ((1:ℝ),(0:ℝ))).add
      (axis_slope (show ContinuousAt (fun _ : ℝ => L) 0 from continuousAt_const))
    simp only [base,line,unitTime,mul_one,zero_add,L] at p ⊢
    exact p
  have u := (scanner_rate w n₁ n₂ n₃ hg).sub h
  rw [show (∑ i : Fin 3, lead i w.1.1) - L = 0 from sub_self _] at u
  simp only [single,residual,Record.trace,Record.observations,pack,unpack_packNative,
    Pi.sub_apply,unitTime]
  exact u

theorem cancellation_near (t : ℝ) :
    ∀ᶠ w in 𝓝 (center t), HasDerivAt (fun e => single (line w e)) 0 0 := by
  have p (i : Fin 18) (h : 0 < point t i) : ∀ᶠ w in 𝓝 (center t), 0 < w.2 i :=
    ((coordinate t i).continuousAt).eventually (lt_mem_nhds h)
  have g : ∀ᶠ w in 𝓝 (center t), ∀ i, 0 < gain w.2 i :=
    Filter.eventually_all.mpr (fun i =>
      (gain_cont t i).eventually (lt_mem_nhds (gain_pos t i)))
  filter_upwards [p 11 (show (0:ℝ) < 4/3 by norm_num),p 12 (show (0:ℝ) < 7/5 by norm_num),
    p 13 (show (0:ℝ) < 3/2 by norm_num),g] with w a b c d
  exact cancellation w a b c d

#print axioms lever_identity
#print axioms scanner_rate
#print axioms cancellation
#print axioms cancellation_near
end Wedge.Fold.Physical
