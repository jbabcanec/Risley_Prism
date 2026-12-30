"""Build the offline replay from the prior field package plus this project."""
from pathlib import Path
import hashlib
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
prior=HERE.parent/"direct_inverse_2026_12_22"/"ScanReconstruction.zip"
out=HERE/'WedgeVerification.zip'

def build():
    files={}
    with zipfile.ZipFile(prior) as source:
        for key in source.namelist():
            if key.startswith("research/"):
                content=source.read(key)
                if (ROOT/key).read_bytes()!=content:
                    raise ValueError(f'Prior project source changed: {key}')
                files[key]=content
    for path in list(HERE.rglob('*'))+[
            HERE.parent/'window_inverse_2026_12_22'/name for name in
            ('test_verify.py','test_extent_family.py','hull.md','compiler.md')]:
        if path.is_file() and path.suffix in ('.py','.md','.log','.lean','.csv','.gz') and path.name!='bundle.py':
            files[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    instructions = """# Wedge verification

Start in [the research folder](research/full18/robust_replication_2026_12_23/README.md). It contains the results and replay commands. This archive includes the required earlier research modules, extracted coordinates and control files. It includes no source PDFs or runtime dependencies. Some links to project history require the full repository.

From the extracted root, run the following commands in PowerShell with Python 3.11 to verify the three-prism programs without third-party Python packages.

~~~powershell
Set-Location research/full18/robust_replication_2026_12_23
python -B -S field_drive.py replay
python -B -S field_drive.py replay --three-px
~~~
"""
    files['README.md']=instructions.encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):
            item=zipfile.ZipInfo(k,(2026,12,23,0,0,0))
            z.writestr(item,v,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(out) as z:
        if z.testzip() or any(z.read(k)!=v for k,v in files.items()):
            raise ArithmeticError("archive mismatch")
    print(len(files),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())

if __name__=='__main__':
    build()
