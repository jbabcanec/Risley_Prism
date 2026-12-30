"""Rebuild the complete Lean chain in isolation. Audits all axiom reports."""
from pathlib import Path
import argparse,hashlib,os,re,shutil,sys,tempfile,subprocess,time
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'next_2026_12_23'
sys.path.insert(0,str(PREV))
import verify_all as old
from verify_all import replay
TAGS=[c+str(j) for c in 'DST' for j in range(1,5)]
STD={'Classical.choice','propext','Quot.sound'}
REPORT=re.compile(r"'PhaseScan\.([\w.]+)' depends on axioms: \[([^\]]*)\]")
def source(k):
    return old.source(k) if k in old.targets else HERE/k

def graph(end):
    todo={}
    def add(k):
        if k in todo: return
        text=source(k).read_text(encoding='utf-8')
        todo[k]={t+'.lean' for t in re.findall(r'^import (\w+)\s*$',text,re.M) if t!='Mathlib'}
        for dep in todo[k]: add(dep)
    for k in end: add(k+'.lean')
    return todo

def inspect(k,s,log):
    reports=re.findall(r'^#print axioms PhaseScan\.([\w.]+)$',s,re.M)
    assert len(set(reports))==len(reports), k
    public=re.findall(r'^theorem ([\w.]+)',s,re.M)
    assert len(reports)==len(public) and all(any(r==t or r.endswith('.'+t) for r in reports) for t in public),k
    code=re.sub(r'/\-.*?\-/|--[^\n]*','',s,flags=re.DOTALL)
    if re.search(r'(?m)^\s*(?:axiom|unsafe|set_option)\b|\b(?:sorry|admit)\b',code):
        raise ValueError('unsupported proof directive '+k)
    if k!='Numerics.lean' and 'native_decide' in code: raise ValueError('unexpected compiled decision')
    if k=='Numerics.lean':
        numeric=re.findall(r'^theorem numeric_(\w+) : run(\w+)\.audit = true := by native_decide$',code,re.M)
        if numeric!=[(t,t) for t in TAGS] or code.count('native_decide')!=12: raise ValueError(k)
    if REPORT.sub('',log).strip(): raise ValueError(k+' unexpected diagnostic '+log[:1200])
    names=[]
    for theorem,deps in REPORT.findall(log):
        names.append(theorem)
        found=set(t.strip() for t in deps.split(','))
        extra=found-STD
        if k in ('Numerics.lean','Results.lean'):
            tag=theorem.split('_')[-1]
            if tag not in TAGS or extra!={f'PhaseScan.numeric_{tag}._native.native_decide.ax_1_1'}:
                raise ValueError((theorem,extra))
        elif extra: raise ValueError((theorem,extra))
    if names!=reports: raise ValueError(k+' missing reports')
    return len(names)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--mathlib-root',type=Path)
    p.add_argument('--core',action='store_true',help='omit the twelve compiler-trusted decisions')
    p.add_argument('--record',action='store_true')
    p.add_argument('--examples',action='store_true',help='also check the five kernel-only synthetic cases')
    p.add_argument('--scratch',type=Path,help='use a fresh, empty scratch directory and retain build products')
    args=p.parse_args()
    tools=replay.tool_dir()
    lean=shutil.which('lean',path=str(tools))
    version=subprocess.check_output([lean,'--version'],text=True).strip()
    if 'version 4.33.0,' not in version: raise RuntimeError(version)
    print(version,flush=True)
    cache=Path.home()/'AppData/Local/Temp/WedgeGerms-841aa197d6'
    root=args.mathlib_root
    if not root and (cache/'.lake/build/lib/lean/Mathlib.olean').exists():root=cache
    ends=['PanelRules'] if args.core else ['Results']
    if args.examples: ends.extend(['Rose','Negative'])
    todo=graph(ends)
    data={k:source(k).read_bytes() for k in todo}
    done={}
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='WedgeProof-') as work:
        tmp=args.scratch or Path(work)
        if args.scratch:tmp.mkdir(parents=True,exist_ok=False)
        def build(k):
            src=tmp/k
            src.write_bytes(data[k])
            status=subprocess.run([lean,'-j','1','-o',src.stem+'.olean',src.name],cwd=tmp,
                env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8')
            if status.returncode: raise RuntimeError(k+'\n'+status.stdout[:3000])
            count=inspect(k,data[k].decode(),status.stdout)
            line=f"{k}  {count} checks  SHA256 {hashlib.sha256(data[k]).hexdigest()}"
            print(f'{time.perf_counter()-start:.1f}',line,flush=True)
            return count,line+'\n'+status.stdout
        with replay.mathlib(root,tmp,tools) as path,ThreadPoolExecutor(args.jobs) as pool:
            env=dict(os.environ,LEAN_PATH=str(tmp)+os.pathsep+path)
            running={}
            while todo or running:
                for k in list(todo):
                    if len(running)==args.jobs: break
                    if todo[k]<=done.keys():
                        running[pool.submit(build,k)]=k
                        del todo[k]
                if not running: raise RuntimeError(todo)
                for fut in wait(running,return_when=FIRST_COMPLETED).done:
                    done[running.pop(fut)]=fut.result()
            for k,v in data.items():
                if (tmp/k).read_bytes()!=v or source(k).read_bytes()!=v:raise RuntimeError('changed '+k)
    count=sum(v[0] for v in done.values())
    tail=f'PASS {count} reports across {len(done)} modules. '
    tail+=('No compiled decisions.' if args.core else '12 compiled Boolean decisions with matching named dependencies.')
    if args.record:
        body=version+'\n'+''.join(done[k][1] for k in sorted(done))+tail+'\n'
        (HERE/('Core.log' if args.core else 'Complete.log')).write_bytes(body.encode('utf-8'))
    print(tail)
if __name__=='__main__': main()
