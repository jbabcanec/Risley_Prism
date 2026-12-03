"""Compile generated certificates outside Dropbox, recording kernel evidence."""
from __future__ import annotations
import argparse
import errno
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def acquire_module_lock(build, module):
    """Serialize shared output files; the OS releases this lock on process exit."""
    directory = build / '.proof_locks'
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / (module + '.lock')).open('a+b')
    if handle.tell() == 0:
        handle.write(b'0')
        handle.flush()
    if os.name == 'nt':
        import msvcrt
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    handle.close()
                    raise
                time.sleep(1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def source_fingerprint(path,source,memo):
    """Bind cache reuse to the complete local import graph and pinned toolchain."""
    key=str(path.resolve())
    if key in memo:return memo[key]
    content=path.read_bytes()
    dependencies=[]
    for module in re.findall(r'^import (Risley(?:\.[A-Za-z0-9_]+)*)',content.decode('utf-8'),re.MULTILINE):
        imported=source.parent.joinpath(*module.split('.')).with_suffix('.lean')
        if imported.exists():dependencies.append(source_fingerprint(imported,source,memo))
    pinned=b''.join((source.parent/name).read_bytes()for name in ('lean-toolchain','lake-manifest.json'))
    memo[key]=hashlib.sha256(content+pinned+''.join(dependencies).encode()).hexdigest()
    return memo[key]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module')
    parser.add_argument('--build', type=Path, default=Path('C:/Users/josep/lean/risley'))
    parser.add_argument('--memory', type=int, default=3072)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', args.module):
        parser.error('module must be a single Risley module name')
    # Hold the descriptor throughout compilation, including reading old reports.
    module_lock_handle = acquire_module_lock(args.build, args.module)
    source = ROOT/'formal'/'Risley'
    files = sorted(source.glob(args.module+'Part*.lean'))+[source/(args.module+'.lean')]
    result_dir=ROOT/'experiments'/'results'/'lean_2026_09_29'
    result_dir.mkdir(parents=True,exist_ok=True)
    evidence=[]
    previous_path=result_dir/(args.module+'.json')
    previous={e['file']:e for e in json.loads(previous_path.read_text())} if args.resume and previous_path.exists() else {}
    for path in files:
        target=args.build/'Risley'/path.name
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        dependency_digest=source_fingerprint(path,source,{})
        olean=args.build/'.lake/build/lib/lean/Risley'/(path.stem+'.olean')
        old=previous.get(str(path.relative_to(ROOT)))
        if (old and old['sha256']==digest and old.get('dependency_sha256')==dependency_digest
            and old['exit_code']==0 and target.exists() and target.read_bytes()==path.read_bytes()
            and olean.exists() and old.get('olean_sha256')==hashlib.sha256(olean.read_bytes()).hexdigest()):
            evidence.append(old)
            print(path.name,'UNCHANGED_PREVIOUS_PASS',flush=True)
            continue
        shutil.copy2(path,target)
        start=time.time()
        command=['lake','env','lean','-M',str(args.memory),'-o',
                 str(Path('.lake/build/lib/lean/Risley')/(path.stem+'.olean')),
                 str(Path('Risley')/path.name)]
        run=subprocess.run(command,cwd=args.build,capture_output=True,text=True,
                           encoding='utf-8',errors='replace')
        log=run.stdout+run.stderr
        rejected_axiom=any(word in log for word in ('sorryAx','Lean.ofReduceBool'))
        (result_dir/(path.stem+'.log')).write_text(log,encoding='utf-8')
        item=dict(file=str(path.relative_to(ROOT)),sha256=digest,
                  exit_code=run.returncode,seconds=round(time.time()-start,3),
                  source_copy_matches=path.read_bytes()==target.read_bytes(),command=command,
                  dependency_sha256=dependency_digest,rejected_axiom_found=rejected_axiom,
                  dependencies_unchanged=dependency_digest==source_fingerprint(path,source,{}),
                  olean_sha256=hashlib.sha256(olean.read_bytes()).hexdigest() if olean.exists() else None)
        evidence.append(item)
        (result_dir/(args.module+'.json')).write_text(json.dumps(evidence,indent=2)+'\n',encoding='utf-8')
        print(path.name,run.returncode,item['seconds'],flush=True)
        if run.returncode or rejected_axiom or not item['dependencies_unchanged']:
            print(log[-8000:],flush=True)
            raise SystemExit(run.returncode or 1)
    print('ALL_MODULES_KERNEL_CHECKED',flush=True)
    module_lock_handle.close()


if __name__=='__main__':
    main()
