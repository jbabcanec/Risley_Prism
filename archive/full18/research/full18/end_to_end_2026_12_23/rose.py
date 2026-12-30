"""One fully reduced (kernel-only) synthetic target, with an independent generator."""
from prepare import *
sys.path.insert(0,str(PREV))
sys.path.insert(0,str(HERE.parent/'count_frontier_2026_12_23'/'rank'))
import independent,field_proof
N=204

def make():
    i=np.arange(N)
    j=np.minimum(i%(N//3),N//3-i%(N//3))
    cloud,_=independent.trace(i/N-.25+j/(5*N),i/N+.25-j/(5*N))
    rows=np.rint(cloud*1000000).astype(np.int64).tolist()
    outer=max(range(N),key=lambda i:sum(t*t for t in rows[i]))
    r2=Q(sum(t*t for t in rows[outer]),10**12)
    ids=[N//6,N//2,5*N//6,0]
    obj=dict(pitch='1/1000000',origin=['0','0'],grid=rows,original_radius_squared=str(r2))
    r=field_proof.select(obj,ids)
    data=sum((x+2**24)<<(25*i) for i,x in enumerate(v for p in rows for v in p))
    if not all(abs(v)<2**24 for p in rows for v in p): raise ValueError()
    keys=four([point(p) for p in r['pts']])
    code=f"""import Complete
import Subset
import Mathlib.Tactic.FinCases
import Mathlib.Data.Fin.VecNotation

namespace PhaseScan

def roseCoord (i : ℕ) : ℤ :=
  ((((({data} : ℕ) >>> (25*i)) % 33554432 : ℕ) : ℤ) - 16777216)*1000000000

def roseData : RunData :=
  ⟨{N},1,{N},{int(r2*10**30)},{outer},(0,0),
   fun i => (roseCoord (2*i), roseCoord (2*i+1)),
   fun i => (min (i%{N//3}) ({N//3} - i%{N//3}) : ℕ),
   id,id,{four(list(map(str,ids)))},
   {keys}⟩

theorem rose_numbers : roseData.audit = true := by decide +kernel

noncomputable section
{field_proof.module("Rose",r)}
theorem rose_complete : roseData.Complete := by
  apply roseData.certified ptsRose ({r2}) _ _ (fun sub he budget p cov =>
    field_Rose sub he budget p cov) rose_numbers
  · rw [show roseData.four = {keys} from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsRose]
  · rw [show roseData.radiusSq = {int(r2*10**30)} from rfl]
    norm_num [iScale]

end
end PhaseScan

#print axioms PhaseScan.rose_numbers
#print axioms PhaseScan.field_Rose
#print axioms PhaseScan.rose_complete
"""
    for name,text in [('Rose.lean',code),('Rose.csv','x_mm,y_mm\n'+''.join(f'{x/10**6:.6f},{y/10**6:.6f}\n' for x,y in rows))]:
        path=HERE/name
        if '--write' in sys.argv: path.write_bytes(text.encode())
        if path.read_bytes()!=text.encode():raise ValueError(name)
    print('PASS regenerated independent rose')
if __name__=='__main__':make()
