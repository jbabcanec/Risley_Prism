import NativePath
import NativeRank
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Tactic.FinCases
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
open Real Filter Topology
noncomputable section
namespace Wedge.Witness
open Wedge.Minor Wedge.GermJet Wedge.Jet Wedge.AnalyticOptics
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

/-- Native coordinates in the same order as Record.unpack. -/
def packNative (v : Record.Native) : Record.Parameters :=
  ![(v.rotor 0).speed,(v.rotor 1).speed,(v.rotor 2).speed,
    (v.rotor 0).wedge,(v.rotor 1).wedge,(v.rotor 2).wedge,
    (v.rotor 0).phase,(v.rotor 1).phase,(v.rotor 2).phase,
    (v.rotor 0).glass,(v.rotor 1).glass,(v.rotor 2).glass,
    v.distance,v.gap,v.beam.1,v.beam.2,v.offset.1,v.offset.2]

theorem unpack_packNative (v : Record.Native) : Record.unpack (packNative v) = v := by
  cases v
  rw [Record.unpack,Wedge.Readout.Native.mk.injEq]
  refine ⟨?_,rfl,rfl,rfl,rfl⟩
  funext i
  fin_cases i <;> rfl

theorem packNative_unpack (x : Record.Parameters) : packNative (Record.unpack x) = x := by
  funext i
  fin_cases i <;> rfl

private theorem phaseAngle (k : ℝ) :
    HasDerivAt (fun s : ℝ => arctan (k*s)) k 0 := by
  simpa using ((hasDerivAt_id' (0:ℝ)).const_mul k).arctan

private theorem wedgeAngle (a k : ℝ) :
    HasDerivAt (fun s : ℝ => arctan (a*Real.sqrt (1+(k*s)^2))) 0 0 := by
  have h := (((hasDerivAt_id' (0:ℝ)).const_mul k).fun_pow 2).const_add 1
  have u := ((h.sqrt (by simp)).const_mul a).arctan
  simpa using u

private def Flat (a : A) : Prop := ∀ v : T, ev v a = ev 0 a
private theorem Flat.add {a b : A} (ha : Flat a) (hb : Flat b) : Flat (a+b) :=
  fun v => by rw [map_add,map_add,ha v,hb v]
private theorem Flat.mul {a b : A} (ha : Flat a) (hb : Flat b) : Flat (a*b) :=
  fun v => by rw [map_mul,map_mul,ha v,hb v]
private theorem Flat.sub {a b : A} (ha : Flat a) (hb : Flat b) : Flat (a-b) :=
  fun v => by rw [map_sub,map_sub,ha v,hb v]
private theorem Flat.rev {a : A} (ha : Flat a) : Flat (recip a) := by
  intro v
  unfold recip
  split
  · exact congrArg (fun x : ℝ => x⁻¹) (ha v)
  · rfl
private theorem Flat.lineAt (r : ℚ) {n k : ℕ} (h : n ≠ k) : Flat (line r (delta n k)) := by
  intro v
  change (r:ℝ) + (delta n k : ℝ) * v.2 = (r:ℝ) + (delta n k : ℝ) * 0
  simp [delta,h]

private theorem flatHardware (j : Fin 3) :
    let c := family 0 (j.val+7)
    Flat c.n₁ ∧ Flat c.n₂ ∧ Flat c.n₃ ∧ Flat c.dist ∧ Flat c.gap ∧
    Flat (c.l*c.i) ∧ Flat (c.m*c.j) ∧ Flat (c.n*c.k) := by
  let c := family 0 (j.val+7)
  have a : Flat c.n₁ := Flat.lineAt _ (by omega)
  have b : Flat c.n₂ := Flat.lineAt _ (by omega)
  have d : Flat c.n₃ := Flat.lineAt _ (by omega)
  have g : Flat c.gap := Flat.lineAt _ (by omega)
  have e : Flat c.dist := Flat.lineAt _ (by omega)
  have one : Flat 1 := fun _ => rfl
  have two : Flat 2 := fun _ => rfl
  have three : Flat 3 := fun _ => rfl
  have u : Flat c.L₁ := ((e.add (two.mul g)).add (three.mul b.rev)).add (three.mul d.rev)
  have w : Flat c.L₂ := (e.add g).add (three.mul d.rev)
  exact ⟨a,b,d,e,g,(a.sub one).rev.mul u.rev,(b.sub one).rev.mul w.rev,
    (d.sub one).rev.mul e.rev⟩

#print axioms unpack_packNative


private theorem zeroDrift {n p q : ℕ} (hp : n ≠ p) (hq : n ≠ q) (v : T) :
    vec (ev v) (driftV (delta n p,delta n q)) = (0,0) := by
  change (((0:ℚ):ℝ) + (delta n p:ℝ)*v.2, ((0:ℚ):ℝ) + (delta n q:ℝ)*v.2) = _
  simp [delta,hp,hq]

private theorem fixedSource (j : Fin 3) (v : T) :
    (nativePath (j.val+7) v).beam = (0,0) ∧ (nativePath (j.val+7) v).offset = (1,0) := by
  let c := family 0 (j.val+7)
  have hx : vec (ev v) c.x = (0,0) := zeroDrift (by omega) (by omega) v
  have db : vec (ev v) c.db = (0,0) := zeroDrift (by omega) (by omega) v
  have base : vec (ev v) (fixed c.b) = (1,0) := rfl
  change launchAngles c.x v = _ ∧ vec (ev v) c.origin = _
  constructor
  · simp [launchAngles,sourceQ,hx,scale]
  · rw [Column.origin,vec_sub,vec_add,vec_scale,vec_scale,hx,db,base]
    simp [scale,sub,add]

private structure RotorRate (f : ℝ → Record.Rotor) (k : ℝ) : Prop where
  speed : HasDerivAt (fun s => (f s).speed) 0 0
  wedge : HasDerivAt (fun s => (f s).wedge) 0 0
  phase : HasDerivAt (fun s => (f s).phase) k 0
  glass : HasDerivAt (fun s => (f s).glass) 0 0

private theorem rotorRate {i : ℕ} (hi : i < 3) (j : Fin 3) (t : ℝ) {l n : A}
    (hl : Flat l) (hn : Flat n) :
    RotorRate (fun s => witnessRotor i (j.val+7) (t,s) l n)
      (t * (delta (j.val+7) (7+i):ℝ)) := by
  have h : j.val + 7 ≠ 4+i := by omega
  have rad (s : ℝ) : radial i (j.val+7) (t,s) = 0 := by simp [radial,delta,h]
  have ll (s : ℝ) := hl (t,s)
  have nn (s : ℝ) := hn (t,s)
  refine ⟨hasDerivAt_const _ _,?_,phaseAngle (t * (delta (j.val+7) (7+i):ℝ)),?_⟩
  · simp only [witnessRotor,rad,ll,add_zero,mul_one,lateral]
    exact wedgeAngle _ _
  · simp only [witnessRotor,nn]
    exact hasDerivAt_const _ _

private def phaseOnly (x y z : ℝ) : Record.Parameters :=
  ![0,0,0,0,0,0,x,y,z,0,0,0,0,0,0,0,0,0]

private theorem derivPacked {f : ℝ → Record.Native} {x y z : ℝ}
    (a : RotorRate (fun s => (f s).rotor 0) x)
    (b : RotorRate (fun s => (f s).rotor 1) y)
    (c : RotorRate (fun s => (f s).rotor 2) z)
    (dist : HasDerivAt (fun s => (f s).distance) 0 0)
    (gap : HasDerivAt (fun s => (f s).gap) 0 0)
    (beam : ∀ s, (f s).beam = (0,0)) (offset : ∀ s, (f s).offset = (1,0)) :
    HasDerivAt (fun s => packNative (f s)) (phaseOnly x y z) 0 := by
  have ax : HasDerivAt (fun s => (f s).beam.1) 0 0 := by
    simp only [beam]; exact hasDerivAt_const _ _
  have ay : HasDerivAt (fun s => (f s).beam.2) 0 0 := by
    simp only [beam]; exact hasDerivAt_const _ _
  have px : HasDerivAt (fun s => (f s).offset.1) 0 0 := by
    simp only [offset]; exact hasDerivAt_const _ _
  have py : HasDerivAt (fun s => (f s).offset.2) 0 0 := by
    simp only [offset]; exact hasDerivAt_const _ _
  apply hasDerivAt_pi.mpr
  intro i
  fin_cases i
  · exact a.speed
  · exact b.speed
  · exact c.speed
  · exact a.wedge
  · exact b.wedge
  · exact c.wedge
  · exact a.phase
  · exact b.phase
  · exact c.phase
  · exact a.glass
  · exact b.glass
  · exact c.glass
  · exact dist
  · exact gap
  · exact ax
  · exact ay
  · exact px
  · exact py

private theorem phaseVector (j : Fin 3) (t : ℝ) :
    phaseOnly (t*(delta (j.val+7) (7+0):ℝ)) (t*(delta (j.val+7) (7+1):ℝ))
      (t*(delta (j.val+7) (7+2):ℝ)) =
      t • Pi.single (Wedge.NativeRank.phase j) (1:ℝ) := by
  funext i
  rw [Pi.smul_apply,Pi.single_apply]
  fin_cases j <;> fin_cases i <;>
    norm_num [phaseOnly,delta,Wedge.NativeRank.phase,Fin.ext_iff]

/-- Each normalized lateral direction is a pure phase velocity in
the native 18-coordinate chart. This holds at every scale t. -/
theorem phaseVelocity (t : ℝ) (j : Fin 3) :
    HasDerivAt (fun s => packNative (nativePath (j.val+7) (t,s)))
      (t • Pi.single (Wedge.NativeRank.phase j) (1:ℝ)) 0 := by
  obtain ⟨n₁,n₂,n₃,dist,gap,l,m,n⟩ := flatHardware j
  rw [← phaseVector j t]
  apply derivPacked (f:=fun s => nativePath (j.val+7) (t,s))
  · exact rotorRate (i:=0) (by decide) j t l n₁
  · exact rotorRate (i:=1) (by decide) j t m n₂
  · exact rotorRate (i:=2) (by decide) j t n n₃
  · have hd (s : ℝ) := dist (t,s)
    simp only [nativePath,hd]
    exact hasDerivAt_const _ _
  · have hg (s : ℝ) := gap (t,s)
    simp only [nativePath,hg]
    exact hasDerivAt_const _ _
  · exact fun s => (fixedSource j (t,s)).1
  · exact fun s => (fixedSource j (t,s)).2

theorem phaseVelocityEventually :
    ∀ᶠ t in 𝓝[>] (0:ℝ), ∀ j : Fin 3,
      HasDerivAt (fun s => packNative (nativePath (j.val+7) (t,s)))
        (t • Pi.single (Wedge.NativeRank.phase j) (1:ℝ)) 0 :=
  Filter.Eventually.of_forall phaseVelocity

#print axioms packNative_unpack
#print axioms phaseVelocity
#print axioms phaseVelocityEventually

end Wedge.Witness
end
