import Audit

namespace PhaseScan

/-- Decode decimal payloads into exact integers. For malformations the
value falls back to zero. The replay also demands byte-identical regeneration
of every embedded literal from the original archives. -/
def decodeInts (s : String) : Array ℤ :=
  ((s.splitOn ",").map fun a => a.toInt?.getD 0).toArray

def decodeNats (s : String) : Array ℕ :=
  ((s.splitOn ",").map fun a => a.toNat?.getD 0).toArray

def runFrom (n m size : ℕ) (r : ℤ) (outer : ℕ) (origin : LPoint) (pitch : ℤ)
    (a : LPoint) (g z f b : String) (ids : ℕ → ℕ) (keys : ℕ → LPoint) : RunData :=
  let grid := decodeInts g
  let command := decodeInts z
  let toTick := decodeNats f
  let toPixel := decodeNats b
  ⟨n,m,size,r,outer,a,
   fun i => (origin.1 + grid.getD (2*i) 0 * pitch, origin.2 + grid.getD (2*i+1) 0 * pitch),
   fun i => command.getD i 0,fun i => toTick.getD i 0,fun i => toPixel.getD i 0,ids,keys⟩

end PhaseScan
