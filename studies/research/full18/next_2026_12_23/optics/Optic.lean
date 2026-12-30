import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/- One active wedge with at most two downstream flat plates.
   px,py are coordinates at the untilted plane. Plate weights are thickness / A. -/
namespace PhaseScan
open Real
noncomputable section

structure Optic where
  qx : ℝ
  qy : ℝ
  px : ℝ
  py : ℝ
  r : ℝ
  n : ℝ
  A : ℝ
  m₂ : ℝ
  m₃ : ℝ
  w₂ : ℝ
  w₃ : ℝ

namespace Optic
variable (o : Optic)

def c (t : ℝ) := o.qx*cos t + o.qy*sin t
def h := √(o.n^2 - (o.qx^2 + o.qy^2))
def I (t : ℝ) := o.h - o.r*o.c t
def S (t : ℝ) := √(o.I t ^ 2 - (1 + o.r^2)*(o.n^2 - 1))
def K (t : ℝ) := (o.n+1)/(o.I t + o.S t)
def L (t : ℝ) := (o.px*cos t + o.py*sin t)/(1-o.r*o.c t/o.h)
def b (t : ℝ) := o.r*(o.n-1)*o.K t
def H (m : ℝ) := √(m^2 - (o.qx^2 + o.qy^2))
def Z (m t : ℝ) := √(m^2 - ((o.qx+o.b t*cos t)^2 + (o.qy+o.b t*sin t)^2))
def w (t : ℝ) := 1 - o.r*o.L t/o.A
def g (t : ℝ) := o.K t * (o.w t/o.Z 1 t + o.w₂/o.Z o.m₂ t + o.w₃/o.Z o.m₃ t)
def D (m t : ℝ) := o.Z m t * o.H m * (o.Z m t + o.H m)
def j (t : ℝ) := o.K t * (2*o.c t + o.b t) *
  (o.w t/o.D 1 t + o.w₂/o.D o.m₂ t + o.w₃/o.D o.m₃ t) -
  o.L t*(o.n+1)/(o.A*o.h*o.H 1*(o.h+o.H 1))

structure Prior : Prop where
  rpos : 0 < o.r
  rle : o.r ≤ 0.325
  npos : 1 < o.n
  nle : o.n ≤ 1.55
  Ale : 20 ≤ o.A
  qle : o.qx^2 + o.qy^2 ≤ (0.05 : ℝ)^2
  ple : o.px^2 + o.py^2 ≤ (9.4 : ℝ)^2
  m₂lo : 1 ≤ o.m₂
  m₂hi : o.m₂ ≤ 1.55
  m₃lo : 1 ≤ o.m₃
  m₃hi : o.m₃ ≤ 1.55
  w₂pos : 0 ≤ o.w₂
  w₃pos : 0 ≤ o.w₃
  wle : o.w₂+o.w₃ ≤ 6/o.A

structure Margins : Prop where
  Klo : ∀ t, 0.97 ≤ o.K t
  Khi : ∀ t, o.K t ≤ 1.051
  Slo : ∀ t, 0.89 ≤ o.S t
  hlo : 0.998 ≤ o.h
  Zlo : ∀ m, 1 ≤ m → ∀ t, 0.971 ≤ o.Z m t
  Hlo : ∀ m, 1 ≤ m → 0.998 ≤ o.H m
  Zair : ∀ t, o.Z 1 t ≤ 1

end Optic
end
end PhaseScan
