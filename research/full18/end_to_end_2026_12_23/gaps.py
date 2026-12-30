"""Generate the four exact gap certificates from the same input files."""
from pathlib import Path
import sys,csv,math
from fractions import Fraction as Q
HERE=Path(__file__).resolve().parent

def pack(xs):
    lo=min(xs)
    b=max(1,(max(xs)-lo).bit_length())
    number=sum((x-lo)<<(b*i) for i,x in enumerate(xs))
    if len(set(xs))==1: return f'(fun _ => {lo})'
    if len(set(xs))==2 and len(xs)>500:
        base=max(set(xs),key=xs.count)
        i=next(i for i,x in enumerate(xs) if x!=base)
        if xs.count(base)==len(xs)-1:
            return f'(fun i => if i={i} then {xs[i]} else {base})'
    return f'(fun i => (((({number}:ℕ) >>> ({b}*i)) % {1<<b} : ℕ) : ℤ) + ({lo}))'

def main():
    source='import Gap\n\nnamespace PhaseScan\n\n'
    tail=''
    folder=HERE/'synthetic'
    with (folder/'results.csv').open() as f:
        for r in csv.DictReader(f):
            if r['exclusion']!='disconnected_disks': continue
            name=r['case']
            e=Q(r['tolerance_mm'])
            with (folder/'scans'/(name+'.csv')).open() as fp:
                pts=[tuple(map(Q,t)) for t in list(csv.reader(fp))[1:]]
            den=math.lcm(e.denominator,*(u.denominator for p in pts for u in p))
            axes=[[int(u*den) for u in dim] for dim in zip(*pts)]
            gap,v,i,j=max((y-x,k,i,j) for k,a in enumerate(axes)
              for (x,i),(y,j) in zip(sorted((x,i) for i,x in enumerate(a)),sorted((x,i) for i,x in enumerate(a))[1:]))
            if gap<=2*e*den: raise ValueError(name)
            tag=name.replace('.','_')
            source+=f"""def gap_{tag} : Gap.Test :=
  ⟨{len(pts)}, {den}, {int(e*den)},
   {pack(axes[v])},
   {pack(axes[1-v])},
   {str(bool(v)).lower()}, {i}, {j}⟩

theorem no_{tag} : gap_{tag}.NoFit :=
  Gap.Test.sound _ (by decide +kernel)

"""
            tail+=f'#print axioms PhaseScan.no_{tag}\n'
    if tail.count('#print')!=4:raise ValueError('missing cases')
    src=(source+'end PhaseScan\n\n'+tail).encode()
    path=HERE/'Negative.lean'
    if '--write' in sys.argv: path.write_bytes(src)
    if path.read_bytes()!=src:raise ValueError('different inputs')
    print('PASS regenerated 4 exact gap certificates')
if __name__=='__main__':main()
