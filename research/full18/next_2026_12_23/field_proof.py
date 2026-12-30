"""Generate twelve small Lean inputs solely from original calibrated centers.
Floating calculations select four rows. Lean checks the resulting rational claims.
"""
from fractions import Fraction as Q
from math import isqrt
from itertools import combinations
import gzip,json,sys
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/'direct_inverse_2026_12_22'/'field_replay'/'coordinates.json.gz'

def up(x):
    # Strictly round up to the next thousandth.
    return Q(isqrt(1000000*x.numerator//x.denominator)+1,1000)

def propose(item):
    pitch=Q(item['pitch'])
    ax,ay=map(Q,item['origin'])
    data=np.array(item['grid'],float)*float(pitch)+[float(ax),float(ay)]
    a=np.arange(32)*np.pi/16
    hull=sorted(set((data@np.stack([np.cos(a),np.sin(a)])).argmax(axis=0)))
    triples=np.array(list(combinations(hull,3)))
    v=data[triples]
    c=v.mean(axis=1)
    r=v-c[:,None,:]
    l=np.linalg.norm(r,axis=2).max(axis=1)
    d,j=cKDTree(data).query(c)
    m=np.linalg.svd(r,compute_uv=False)[:,1]**2/3
    ix=np.argmax(m/l-d)
    ids=list(map(int,triples[ix]))+[int(j[ix])]
    return ids

def select(item,ids):
    pitch=Q(item['pitch'])
    ax,ay=map(Q,item['origin'])
    if len(ids)!=4 or any(type(i)!=int or not 0<=i<len(item['grid']) for i in ids):
        raise ValueError('row ids')
    if '--select' in sys.argv and ids!=propose(item): raise ValueError('different proposal')
    if max((ax+i*pitch)**2+(ay+j*pitch)**2 for i,j in item['grid'])!=Q(item['original_radius_squared']):
        raise ValueError('radius')
    pts=[(ax+pitch*item['grid'][i][0],ay+pitch*item['grid'][i][1]) for i in ids]
    cx,cy=[sum(t)/3 for t in zip(*pts[:3])]
    dif=[(x-cx,y-cy) for x,y in pts]
    a=sum(x*x for x,y in dif[:3])/3
    b=sum(x*y for x,y in dif[:3])/3
    c=sum(y*y for x,y in dif[:3])/3
    L=up(max(x*x+y*y for x,y in dif))
    d=up(sum(t*t for t in dif[3]))
    R=up((a-c)**2+4*b*b)
    radius2=Q(item['original_radius_squared'])
    u=up(radius2/400)
    if not L*(d+2*u)<(a+c-R)/2: raise ValueError('insufficient spectral margin')
    return dict(ids=ids,pts=pts,center=(cx,cy),a=a,b=b,c=c,L=L,d=d,R=R,u=u,radius2=radius2)

def point(p):
    return f'({p[0]}, {p[1]})'

def module(tag,r):
    pts=', '.join(point(p) for p in r['pts'])
    center=point(r['center'])
    return f"""-- {tag} zero-based rows {', '.join(map(str,r['ids']))}
def pts{tag} : Fin 4 → Spot := ![{pts}]

def center{tag} : Spot := {center}

def proof{tag} : SpectralCertificate (anchored pts{tag} center{tag}) ({r['u']}) where
  weight := ![1/3,1/3,1/3,0]
  a := {r['a']}
  b := {r['b']}
  c := {r['c']}
  L := {r['L']}
  d := {r['d']}
  R := {r['R']}
  hw := by intro i; fin_cases i <;> norm_num
  sumOne := by norm_num [Fin.sum_univ_succ]
  centerX := by norm_num [Fin.sum_univ_succ, anchored, pts{tag}, center{tag}]
  centerY := by norm_num [Fin.sum_univ_succ, anchored, pts{tag}, center{tag}]
  xx := by norm_num [Fin.sum_univ_succ, anchored, pts{tag}, center{tag}]
  xy := by norm_num [Fin.sum_univ_succ, anchored, pts{tag}, center{tag}]
  yy := by norm_num [Fin.sum_univ_succ, anchored, pts{tag}, center{tag}]
  Rpos := by norm_num
  upper := by norm_num
  test := by norm_num
  Lpos := by norm_num
  dpos := by norm_num
  epos := by norm_num
  outer := by intro i; fin_cases i <;> norm_num [anchored, pts{tag}, center{tag}]
  inner := by
    have h : pts{tag} 3 = {point(r['pts'][3])} := rfl
    exact ⟨3, by norm_num [anchored, h, center{tag}]⟩

theorem field_{tag} {{T : Type*}} {{m : ℕ}} {{w : Train T}} {{z : Fin m → Spot}} {{a : Spot}} {{e : ℝ}}
    (sub : ∀ i, ∃ j, z j = pts{tag} i)
    (he : 0 ≤ e) (budget : 400 * e^2 ≤ ({r['radius2']} : ℝ))
    (p : w.Prior) (cov : ScanCovers (anchored z a) w.trace e) : 2 ≤ w.count := by
  have upper : e ≤ ({r['u']} : ℝ) := by
    by_contra! h
    have sq : ({r['u']} : ℝ)^2 < e^2 := pow_lt_pow_left₀ h (by norm_num) (by decide)
    linarith only [sq, budget]
  exact subset_lower sub proof{tag} he upper p cov
"""

def generate():
    raw=json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    ids=json.loads((HERE/'Rows.json').read_bytes())
    rows={tag:select(item,ids[tag]) for tag,item in sorted(raw.items()) if '_' not in tag}
    for tag,r in rows.items():
        print(tag,r['ids'],float(r['u']),float(((r['a']+r['c']-r['R'])/(2*r['L'])-r['d'])/2))
    head="""import Subset
import Mathlib.Tactic.FinCases
import Mathlib.Data.Fin.VecNotation

namespace PhaseScan
noncomputable section

"""
    return head+'\n'.join(module(k,v) for k,v in rows.items())+'\nend\nend PhaseScan\n\n'+''.join(
        f'#print axioms PhaseScan.field_{tag}\n' for tag in rows)

if __name__=='__main__':
    out=HERE/'Field.lean'
    text=generate().encode()
    if '--write' in sys.argv: out.write_bytes(text)
    if text!=out.read_bytes(): raise ValueError('field rows do not match source')
    print('PASS 12 four-point certificates regenerated')
