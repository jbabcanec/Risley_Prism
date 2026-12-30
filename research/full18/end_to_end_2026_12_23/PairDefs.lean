import Train

namespace PhaseScan
open Real
noncomputable section
namespace Pair

def n : ℝ := 1.55
def r : ℝ := 0.30
def v : ℝ := 0.32222
def k : ℝ := (n^2-1)/(n+√(n^2-(1+r^2)*(n^2-1)))
def B : ℝ := r*k
def Z : ℝ := n-k
def A : ℝ := 4*B/Z
def h : ℝ := √(n^2-B^2)
def I (d : ℝ) := h-v*B*d
def S (d : ℝ) := √(I d ^ 2-(1+v^2)*(n^2-1))
def K (d : ℝ) := (n^2-1)/(I d+S d)
def depth (d : ℝ) := h*(3+v*A*d)/I d
def R (d : ℝ) := (203-depth d)/(h-K d)
def C (d : ℝ) := A+depth d*B/h+R d*B
def E (d : ℝ) := R d*v*K d
def X (s c : ℝ) := s*(C (s^2-c^2)+E (s^2-c^2))
def Y (s c : ℝ) := c*(E (s^2-c^2)-C (s^2-c^2))
def spot (s c : ℝ) : Spot := (X s c,Y s c)
def rotate (t : ℝ) (p : Spot) : Spot :=
  (cos t*p.1-sin t*p.2,sin t*p.1+cos t*p.2)

def first : Lens := ⟨1,0⟩
def second : Lens := ⟨n,r⟩
def third : Lens := ⟨n,v⟩
def train {T : Type*} (t u : T → ℝ) : Train T :=
  ⟨0,0,0,0,1,first,second,third,4,200,fun _ => 0,
   fun i => t i+u i-π/2,fun i => t i-u i+π/2⟩

end Pair
end
end PhaseScan
