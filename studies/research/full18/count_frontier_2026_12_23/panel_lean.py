"""Recompute field bounds and send twelve integer budget checks to the Lean kernel.

This verifies the final scalar comparisons. The optical enclosures, the point
sets and their moment sums are supplied by Python, not constructed in Lean.
"""
import gzip, json, sys, subprocess, tempfile, hashlib
from pathlib import Path
from math import isqrt
from certify import F,ARCHIVE,HERE,upper,require

def root(q):
    v=isqrt(int(q))
    return v+int(v*v<q)

PREAMBLE="""/- Auto-generated from the twelve original archived masks by panel_lean.py.
The full-trace enclosure and mask moments are inputs. Check the final bounds
at 4.95 percent for the two-wedge witness and 5.05 percent for one-wedge
exclusion. All scalars are natural numbers. Input units and formulas are
specified in the accompanying README.
-/
namespace PhaseScan

def budget (n a b c discTop lenSq nearSq lenTop nearTop errorTop
     pitchNum pitchDen radiusNum radiusDen upperNum upperDen : Nat) : Bool :=
  decide (0 < n ∧ 0 < pitchNum ∧ 0 < pitchDen ∧ 0 < radiusNum ∧
    0 < radiusDen ∧ 0 < upperDen ∧
    ((a-c)+(c-a))^2 + 4*b^2 ≤ discTop^2 ∧
    lenSq ≤ lenTop^2 ∧ nearSq ≤ nearTop^2 ∧
    101^2*n^2*radiusNum*pitchDen^2 ≤ 1000^2*errorTop^2*pitchNum^2*radiusDen ∧
    discTop + 2*lenTop*(nearTop+errorTop) < a+c ∧
    2000^2*upperNum^2*radiusDen < 99^2*radiusNum*upperDen^2)

"""

def params(item,cmd):
    u,v,_=upper(item,cmd)
    p=item['grid']
    n=len(p)
    sx,sy=map(sum,zip(*p))
    a=n*sum(x*x for x,y in p)-sx*sx
    b=abs(n*sum(x*y for x,y in p)-sx*sy)
    c=n*sum(y*y for x,y in p)-sy*sy
    l=[(n*x-sx)**2+(n*y-sy)**2 for x,y in p]
    h=F(item['pitch'])
    r=F(item['original_radius_squared'])
    e=root((F(101,1000)*n/h)**2*r)
    cap=max(u,v)
    return [n,a,b,c,root((a-c)**2+4*b*b),max(l),min(l),root(max(l)),root(min(l)),e,
            h.numerator,h.denominator,r.numerator,r.denominator,cap.numerator,cap.denominator]

def generate():
    data=json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    text=PREAMBLE
    tags=[]
    for t,item in sorted(data.items()):
        if '_' in t:continue
        require(t in {a+str(i) for a in 'DST' for i in range(1,5)},'panel name')
        cmd=json.loads(gzip.decompress((HERE/'controls'/(t+'.json.gz')).read_bytes()))
        arguments=' '.join(map(str,params(item,cmd)))
        text+=f"theorem budget_{t} : budget {arguments} = true := by decide\n"
        tags.append(t)
    require(len(tags)==12,'inventory')
    text+='\nend PhaseScan\n\n'
    for t in tags:text+=f'#print axioms PhaseScan.budget_{t}\n'
    return text,tags

def check(write=False):
    text,tags=generate()
    path=HERE/'lean'/'PanelArithmetic.lean'
    if write:path.write_bytes(text.encode())
    require(path.read_bytes()==text.encode(),'different scalar inputs')
    sys.path.insert(0,str(HERE.parent/'direct_inverse_2026_12_22'))
    import verify_compression
    lean=verify_compression.tool_dir()/'lean'
    if sys.platform=='win32':lean=lean.with_suffix('.exe')
    with tempfile.TemporaryDirectory() as tmp:
        local=Path(tmp)/path.name
        local.write_bytes(path.read_bytes())
        out=subprocess.run([str(lean),'-j','1',path.name],cwd=tmp,capture_output=True,text=True,encoding='utf-8')
        if out.returncode:raise ValueError(out.stdout[:1300]+out.stderr[:500])
        lines=out.stdout.strip().splitlines()
        require(len(lines)==len(tags) and all(line in
            [f"'PhaseScan.budget_{t}' does not depend on any axioms",f"'PhaseScan.budget_{t}' depends on axioms: [propext]"]
            for line,t in zip(lines,tags)),out.stdout[:1000])
    log='SHA256 '+hashlib.sha256(text.encode()).hexdigest()+'\n'+out.stdout
    if write:(path.with_suffix('.log')).write_bytes(log.encode())
    print(log)

if __name__=='__main__':
    check('--write' in sys.argv)
