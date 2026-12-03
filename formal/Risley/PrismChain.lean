import Risley.OpticalExpr
import Mathlib.Data.List.FinRange
import Lean.Elab.Tactic.Omega

/-! The strict mathematical prism transfer as an expression, in physical order.
The parameter layout is [N, ax, ay, glass, d, gap, beam angles, beam positions].
There are 4P+6 coordinates. Source distance is 6, thickness is 3, and the
sample clock is the exact rational k/20. This defines the model to certify;
it is not a formal verification of the separate Python implementation. -/

namespace Risley.PrismChain
open Risley.OpticalExpr
open Risley.UniformRecovery

abbrev Parameters (P : ℕ) := Vec (4*P+6)

def sub {n : ℕ} (a b : Expr n) : Expr n := .add a (.neg b)
def div {n : ℕ} (a b : Expr n) : Expr n := .mul a (.inv b)
def sq {n : ℕ} (a : Expr n) : Expr n := .mul a a
def deg {n : ℕ} : Expr n := .mul .pi (.rat (1/180))

structure RayExpr (n : ℕ) where
  tangent : Expr n
  position : Expr n

def prism {n : ℕ} (ray : RayExpr n) (index tilt distance : Expr n) : RayExpr n :=
  let incoming := div ray.tangent (.sqrt (.add (.rat 1) (sq ray.tangent)))
  let B := .sqrt (sub (sq index) (sq incoming))
  let w := .sqrt (sub (.rat 1) (sq tilt))
  let q := .add (.mul incoming w) (.mul B tilt)
  let R := .sqrt (sub (.rat 1) (sq q))
  let vertical := .add (.mul R w) (.mul q tilt)
  let face := sub (.mul B w) (.mul incoming tilt)
  let tangent := div (sub (.mul q w) (.mul R tilt)) vertical
  let gain := div (.mul B R) (.mul vertical face)
  ⟨tangent, .add (.mul gain (.add ray.position (div (.mul (.rat 3) incoming) B)))
    (.mul distance tangent)⟩

def parameter (P j : ℕ) (h : j < 4*P+6) : Expr (4*P+6) := .var ⟨j,h⟩

def initialRay (P : ℕ) (axis : Fin 2) : RayExpr (4*P+6) :=
  let beta := .mul deg (parameter P (4*P+2+axis.val) (by omega))
  let tangent := div (.sin beta) (.cos beta)
  let position := .add (parameter P (4*P+4+axis.val) (by omega)) (.mul (.rat 6) tangent)
  ⟨tangent,position⟩

def rotorTilt (P sample : ℕ) (axis : Fin 2) (i : Fin P) : Expr (4*P+6) :=
  let N := parameter P i.val (by omega)
  let ax := parameter P (P+i.val) (by omega)
  let ay := parameter P (2*P+i.val) (by omega)
  let phase := .add (.mul (.mul (.rat 2) .pi) (.mul N (.rat ((sample:ℚ)/20))))
    (.mul deg ay)
  .mul (.sin (.mul deg ax)) (if axis.val = 0 then .cos phase else .sin phase)

def axisExpr (P sample : ℕ) (axis : Fin 2) : Expr (4*P+6) :=
  ((List.finRange P).foldl (fun ray i =>
    prism ray (parameter P (3*P+i.val) (by omega)) (rotorTilt P sample axis i)
      (if i.val+1 = P then parameter P (4*P) (by omega)
       else parameter P (4*P+1) (by omega))) (initialRay P axis)).position

noncomputable def forwardAxis (P sample : ℕ) (axis : Fin 2) : Parameters P → ℝ :=
  (axisExpr P sample axis).eval

/-- Both 14- and 18-coordinate chains use the same proved derivative compiler.
The physical/interval certificate must establish Guard for the chosen hardware. -/
theorem forwardAxis_hasFDerivAt (P sample : ℕ) (axis : Fin 2) (x : Parameters P)
    (h : (axisExpr P sample axis).Guard x) :
    HasFDerivAt (forwardAxis P sample axis) ((axisExpr P sample axis).derivative x) x :=
  (axisExpr P sample axis).hasFDerivAt x h

end Risley.PrismChain
