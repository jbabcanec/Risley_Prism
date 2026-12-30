"""Create an offline replay kit and verify a fresh extraction."""
from pathlib import Path
import zipfile,hashlib,re,subprocess,os,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parent/'next_2026_12_23'/'WedgeReplay.zip'
ZIP=HERE/'WedgeProofs.zip'
INTRO="""# Physical wedge count and synthetic tests

Start with [the report](research/full18/end_to_end_2026_12_23/README.md).
The [synthetic solver](research/full18/end_to_end_2026_12_23/synthetic/README.md) accepts a calibrated two-column CSV and a tolerance in millimetres. The full Lean run uses Lean 4.33.0 and matching built Mathlib. The numerical checks on twelve large inputs use Lean's compiler. The smaller synthetic examples also run in the kernel alone. Python replays need NumPy and SciPy. Earlier project dependencies are included, excluding tools, paper PDFs and broader history.
"""
def sha(v): return hashlib.sha256(v).hexdigest()
def build():
    with zipfile.ZipFile(OLD) as z:
        data={k:z.read(k) for k in z.namelist() if k.startswith('research/')}
    for key,v in data.items():
        if v!=(ROOT/key).read_bytes():raise ValueError('prior changed '+key)
    proposal=HERE.parent/'window_inverse_2026_12_22'/'propose.py'
    data[proposal.relative_to(ROOT).as_posix()]=proposal.read_bytes()
    for path in HERE.rglob('*'):
        if path.is_file() and path.suffix in ('.py','.csv','.gz','.log','.json','.md','.lean') and path.name!='package.py':
            data[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    data['README.md']=INTRO.encode()
    data['SHA256SUMS']=''.join(sha(v)+'  '+k+'\n' for k,v in sorted(data.items())).encode()
    with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for key,v in sorted(data.items()):
            z.writestr(zipfile.ZipInfo(key,(2026,12,23,0,0,0)),v,compress_type=zipfile.ZIP_DEFLATED)
    print(len(data),'files',ZIP.stat().st_size,sha(ZIP.read_bytes()),flush=True)

def check(quick):
    with tempfile.TemporaryDirectory(prefix='WProof-',dir=Path.home()/'AppData/Local/Temp' if sys.platform=='win32' else None) as tmp:
        tmp=Path(tmp)
        with zipfile.ZipFile(ZIP) as z:z.extractall(tmp)
        for line in (tmp/'SHA256SUMS').read_text().splitlines():
            h,k=line.split('  ',1)
            if sha((tmp/k).read_bytes())!=h:raise ValueError(k)
        d=HERE.relative_to(ROOT).as_posix()
        base=d.replace('/','.')+'.synthetic'
        if not quick:
            lean={(p.name,sha(p.read_bytes())) for p in tmp.rglob('*.lean')}
            for name in ('Complete.log','Examples.log'):
                log=(tmp/d/name).read_text(encoding='utf-8')
                terms=re.findall(r'^([A-Za-z0-9]+\.lean)  (\d+) checks  SHA256 ([0-9a-f]{64})$',log,re.M)
                if not terms or 'PASS' not in log:raise ValueError(name)
                for f,n,h in terms:
                    if (f,h) not in lean: raise ValueError('wrong Lean proof '+f)
                print('Matched',len(terms),'source digests from',name,flush=True)
        def run(cmd):
            r=subprocess.run([sys.executable,'-B',*cmd.split()],cwd=tmp,text=True,encoding='utf-8',
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf-8'),
                capture_output=True)
            text=(r.stdout+r.stderr).strip()
            if r.returncode:raise ValueError(cmd+'\n'+text[-1600:])
            print(cmd,text.splitlines()[-1][:200],flush=True)
        commands=[d+'/'+s for s in ['prepare.py','rules.py','rose.py','gaps.py','crosscheck.py']]
        commands+=['-m '+base+'.benchmark','-m '+base+'.extended','-m unittest '+base+'.test_synthetic',
                   '-m '+base+'.solver '+d+'/scans/one.full.csv --eps 0.48 --out check.json']
        commands[-1]=commands[-1].replace('/scans/','/synthetic/scans/')
        with ThreadPoolExecutor(3) as pool: list(pool.map(run,commands))
        run(commands[-1].replace('--out','--replay'))
        print('PASS checksums and 10 Python replays from a fresh extraction')
if __name__=='__main__':
    if '--check-only' not in sys.argv:build()
    if '--build-only' not in sys.argv:check('--quick' in sys.argv)
