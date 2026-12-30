import ScaledColumn
import GermInverse

/-!
Compute the derivative of the three-stage correction using only the
central values and velocities of the physical data. The expression
over an arbitrary field can also be evaluated over the rationals.
-/
open Filter Topology
noncomputable section
namespace Wedge.GermJet.Column
open Wedge.Jet Wedge.GermJet Wedge.GermJet.Variation
set_option maxHeartbeats 1800000

def response {R : Type} [Field R]
    (n₁ n₂ n₃ gap dist dn₁ dn₂ dn₃ dg dd : R)
    (b u v w dx db du dv dw : Vec R) : Vec R :=
  let r := n₁⁻¹
  let s := n₂⁻¹
  let t := n₃⁻¹
  let i := (dist + 2*gap + 3*s + 3*t)⁻¹
  let j := (dist + gap + 3*t)⁻¹
  let k := dist⁻¹
  let l := (n₁-1)⁻¹
  let m := (n₂-1)⁻¹
  let n := (n₃-1)⁻¹
  let ds := -(dn₂*s)*s
  let dt := -(dn₃*t)*t
  let d₁ := dd + 2*dg + 3*ds + 3*dt
  let d₂ := dd + dg + 3*dt
  add (add (add (add db du) dv) dw)
    (columns b dx u v w (r*i) (s*j) (t*k)
      ((-dn₁*l - 2*d₁*i)*(l*i*i))
      ((-d₁*i - dn₂*s - d₂*j)*(i*s*j))
      ((-dn₂*m - 2*d₂*j)*(m*j*j))
      ((-d₁*i - dn₃*t - dd*k)*(i*t*k))
      ((-d₂*j - dn₃*t - dd*k)*(j*t*k))
      ((-dn₃*n - 2*dd*k)*(n*k*k)))

variable (c : Column)

private theorem axial (s : ℝ) :
    vec (ev (0,s)) c.origin = c.b ∧ vec (ev (0,s)) c.U = c.u ∧
    vec (ev (0,s)) c.V = c.v ∧ vec (ev (0,s)) c.W = c.w := by
  have hz : ev (0,s) eps = 0 := rfl
  have hc : ∀ b : Vec ℝ, vec (ev (0,s)) (fixed b) = b := fun _ => rfl
  simp only [origin, U, V, W, vec_add, vec_sub, vec_scale, map_mul, hz, hc]
  simp [add, sub, scale]

theorem coefficient (hx : atOrigin c.x = (0,0)) :
    dVec c.quadratic = columns c.b (dVec c.x) c.u c.v c.w
      (ev 0 (c.r*c.i)) (ev 0 (c.s*c.j)) (ev 0 (c.t*c.k))
      (vertical (c.l*c.i*c.i) 0) (vertical (c.i*c.s*c.j) 0) (vertical (c.m*c.j*c.j) 0)
      (vertical (c.i*c.t*c.k) 0) (vertical (c.j*c.t*c.k) 0) (vertical (c.n*c.k*c.k) 0) := by
  obtain ⟨hb,hu,hv,hw⟩ := c.axial 0
  have pr := vertical_quadratic c.r c.s c.t c.i c.j c.k c.l c.m c.n c.origin c.x c.U c.V c.W
    (Eventually.of_forall fun s => (c.axial s).1.trans hb.symm)
    (Eventually.of_forall fun s => (c.axial s).2.1.trans hu.symm)
    (Eventually.of_forall fun s => (c.axial s).2.2.1.trans hv.symm)
    (Eventually.of_forall fun s => (c.axial s).2.2.2.trans hw.symm) hx
  change atOrigin c.origin = _ at hb
  change atOrigin c.U = _ at hu
  change atOrigin c.V = _ at hv
  change atOrigin c.W = _ at hw
  rw [hb,hu,hv,hw] at pr
  exact pr

theorem rate (h : c.Regular) (hx : atOrigin c.x = (0,0)) :
    dVec c.correction =
      response (ev 0 c.n₁) (ev 0 c.n₂) (ev 0 c.n₃) (ev 0 c.gap) (ev 0 c.dist)
        (vertical c.n₁ 0) (vertical c.n₂ 0) (vertical c.n₃ 0)
        (vertical c.gap 0) (vertical c.dist 0) c.b c.u c.v c.w
        (dVec c.x) (dVec c.db) (dVec c.du) (dVec c.dv) (dVec c.dw) := by
  have ap := lt_trans zero_lt_one h.n₁
  have bp := lt_trans zero_lt_one h.n₂
  have cp := lt_trans zero_lt_one h.n₃
  have al : 0 < (c.n₁-1).val 0 := sub_pos.mpr h.n₁
  have bm : 0 < (c.n₂-1).val 0 := sub_pos.mpr h.n₂
  have cn : 0 < (c.n₃-1).val 0 := sub_pos.mpr h.n₃
  have lp := (c.levers h).1
  have mp := (c.levers h).2
  have hi : πj c.L₁ * πj c.i = 1 := reciprocal lp
  have hj : πj c.L₂ * πj c.j = 1 := reciprocal mp
  have hk : πj c.dist * πj c.k = 1 := reciprocal h.dist
  have hs : πj c.n₂ * πj c.s = 1 := reciprocal bp
  have ht : πj c.n₃ * πj c.t = 1 := reciprocal cp
  have hl : πj (c.n₁-1) * πj c.l = 1 := reciprocal al
  have hm : πj (c.n₂-1) * πj c.m = 1 := reciprocal bm
  have hn : πj (c.n₃-1) * πj c.n = 1 := reciprocal cn
  have rv {a : A} (ha : 0 < a.val 0) : ev 0 (recip a) = (ev 0 a)⁻¹ := recip_val ha _
  have one : vertical 1 0 = 0 := dConst (c:=1) (Eventually.of_forall fun _ => rfl)
  have two : vertical 2 0 = 0 := dConst (c:=2) (Eventually.of_forall fun _ => rfl)
  have three : vertical 3 0 = 0 := dConst (c:=3) (Eventually.of_forall fun _ => rfl)
  simp only [correction, dAddV, c.coefficient hx, jetSelfRate hl hi, jetSelfRate hm hj,
    jetSelfRate hn hk, jetCrossRate hi hs hj, jetCrossRate hi ht hk, jetCrossRate hj ht hk]
  have ds : vertical c.s 0 = -(vertical c.n₂ 0 * ev 0 c.s) * ev 0 c.s := (jetInverse hs).2
  have dt : vertical c.t 0 = -(vertical c.n₃ 0 * ev 0 c.t) * ev 0 c.t := (jetInverse ht).2
  have dv₁ : vertical c.L₁ 0 = vertical c.dist 0 + 2*vertical c.gap 0 +
      3*vertical c.s 0 + 3*vertical c.t 0 := by
    simp only [L₁,dAdd,dMul,two,three,map_ofNat,zero_mul,zero_add]
  have dv₂ : vertical c.L₂ 0 = vertical c.dist 0 + vertical c.gap 0 + 3*vertical c.t 0 := by
    simp only [L₂,dAdd,dMul,three,map_ofNat,zero_mul,zero_add]
  simp only [dv₁,dv₂,ds,dt,dSub,one,sub_zero,map_mul]
  simp only [i,j,k,l,m,n,r,s,t,
    rv ap,rv bp,rv cp,rv al,rv bm,rv cn,rv lp,rv mp,rv h.dist]
  simp only [L₁,L₂,s,t,rv bp,rv cp,map_sub,map_one,map_add,map_mul,map_ofNat,response]

#print axioms coefficient
#print axioms rate
end Wedge.GermJet.Column
