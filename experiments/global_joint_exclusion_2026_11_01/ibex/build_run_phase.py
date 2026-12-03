"""WSL-local direct IBEX build/run, explicit wall and memory caps."""
from pathlib import Path
import argparse,hashlib,json,os,resource,shutil,subprocess,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
RUNTIME=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
IBEX=RUNTIME/'unpacked/opt/libibex/2.7.4'
manifest=json.loads((RUNTIME/'dependency_manifest.json').read_text())
env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--build',action='store_true');ap.add_argument('--graph',type=Path)
    ap.add_argument('--mode',choices=('point','contract','cover','replay','sweep'),default='point');ap.add_argument('--rounds',type=int,default=3)
    ap.add_argument('--resume',type=Path);ap.add_argument('--binary',type=Path)
    ap.add_argument('--source',type=Path,default=HERE/'dag_phase.cpp');ap.add_argument('--strategy',choices=('hc4','3bcid','3bcid_stateless','acid','acid_stateless','polytope','hybrid','firstpoint_then_hc4','zero_time_then_hc4','zero_time','zero_time_beam','zero_time_beam_then_hc4','dag_hc4'))
    ap.add_argument('--slices',type=int)
    ap.add_argument('--queue-order',choices=('dfs','volume'))
    ap.add_argument('--split-rule',choices=('width','physics','phase3'))
    ap.add_argument('--seconds',type=float,default=20);ap.add_argument('--boxes',type=int,default=128);ap.add_argument('--output',type=Path)
    a=ap.parse_args();binary=a.binary or HERE/a.source.stem
    if a.build and a.binary:raise ValueError('Archived binary paths may not be overwritten')
    def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    if a.build:
        cmd=['g++','-std=c++17','-O1','-frounding-math','-ffloat-store','-msse3',str(a.source),'-o',str(binary),
            '-I'+str(IBEX/'include'),'-I'+str(IBEX/'include/ibex'),'-I'+str(IBEX/'include/ibex/3rd'),
            '-I'+str(RUNTIME/'unpacked/usr/include'),
            '-L'+str(IBEX/'lib'),'-Wl,-rpath-link,'+str(RUNTIME/'unpacked/usr/lib/x86_64-linux-gnu'),'-libex']
        p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=60,preexec_fn=limits)
        print(p.stdout,p.stderr,flush=True);p.check_returncode()
        build=dict(command=cmd,compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout,
            source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),source_name=a.source.name,
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            ibex_library_sha256=hashlib.sha256((IBEX/'lib/libibex.so').read_bytes()).hexdigest(),
            dependency_manifest_sha256=hashlib.sha256((RUNTIME/'dependency_manifest.json').read_bytes()).hexdigest())
        headers={str(p.relative_to(IBEX/'include')):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((IBEX/'include').rglob('*.h'))}
        build['headers_sha256']=hashlib.sha256(json.dumps(headers,sort_keys=True).encode()).hexdigest()
        if (HERE/'clp_header_manifest.json').exists():build['clp_header_manifest_sha256']=hashlib.sha256((HERE/'clp_header_manifest.json').read_bytes()).hexdigest()
        (HERE/'build_manifest.json').write_text(json.dumps(build,indent=2))
        (HERE/'header_manifest.json').write_text(json.dumps(headers,indent=2))
        print('Built '+str(binary),flush=True)
    if binary.exists():
        archive=HERE/'binaries';archive.mkdir(exist_ok=True)
        snapshot=archive/hashlib.sha256(binary.read_bytes()).hexdigest()
        if not snapshot.exists():shutil.copy2(binary,snapshot)
        saved_build=snapshot.with_suffix('.json')
        if not saved_build.exists():shutil.copy2(HERE/'build_manifest.json',saved_build)
        saved_source=snapshot.with_suffix('.cpp')
        compiled=json.loads(saved_build.read_text())
        if not saved_source.exists() and hashlib.sha256(a.source.read_bytes()).hexdigest()==compiled['source_sha256']:
            shutil.copy2(a.source,saved_source)
        binary=snapshot
    if a.graph:
        if a.output is None or a.output.exists():raise ValueError('Provide a fresh output path')
        log=a.output.with_suffix('.cover.jsonl')
        cmd=[str(binary),str(a.graph.resolve()),a.mode,str(a.rounds),str(a.seconds),str(a.boxes),str(log.resolve())]
        if a.resume:cmd.append(str(a.resume.resolve()))
        if a.strategy:
            if not a.resume:cmd.append('')
            cmd.append(a.strategy)
        if a.slices is not None:
            if not a.strategy or not 2<=a.slices<=200:raise ValueError('Shaving slices require strategy and value2..200')
            cmd.append(str(a.slices))
        if a.queue_order:
            if a.slices is None or not a.strategy:raise ValueError('Queue order requires explicit strategy and slices')
            cmd.append(a.queue_order)
        if a.split_rule:
            if not a.queue_order:raise ValueError('Split rule requires explicit queue order')
            cmd.append(a.split_rule)
        started=time.monotonic()
        try:
            p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=a.seconds+10,preexec_fn=limits)
            result=dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,
                result=json.loads(p.stdout) if p.returncode==0 else None,status='completed' if p.returncode==0 else 'error')
        except subprocess.TimeoutExpired as exc:
            result=dict(status='timeout',stdout=(exc.stdout or b'').decode(),stderr=(exc.stderr or b'').decode())
        result.update(wall_seconds=time.monotonic()-started,command=cmd,graph_sha256=hashlib.sha256(a.graph.read_bytes()).hexdigest(),
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),source_sha256=json.loads(binary.with_suffix('.json').read_text())['source_sha256'],
            build_manifest=json.loads(binary.with_suffix('.json').read_text()),
            global_recovery_proved=False,trust_scope='Trusted IBEX interval/HC4 arithmetic; covering log is not an independent arithmetic proof')
        if a.resume:result['resume_sha256']=hashlib.sha256(a.resume.read_bytes()).hexdigest()
        a.output.write_text(json.dumps(result,indent=2))
        summary={k:v for k,v in (result.get('result') or {}).items() if k not in ('frontier','events')}
        print(json.dumps(dict(path=str(a.output),status=result['status'],wall_seconds=result['wall_seconds'],result=summary)),flush=True)
