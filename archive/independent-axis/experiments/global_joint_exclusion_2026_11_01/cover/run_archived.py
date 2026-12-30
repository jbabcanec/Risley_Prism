"""Run an immutable IBEX build while newer contractor versions are developed."""
from pathlib import Path
import argparse,hashlib,json,os,resource,subprocess,time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];IBEX=HERE.parent/'ibex'
RUNTIME=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--binary-sha',required=True)
    parser.add_argument('--graph',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=45);parser.add_argument('--boxes',type=int,default=20000)
    parser.add_argument('--rounds',type=int,default=3);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();binary=IBEX/'binaries'/args.binary_sha
    assert sha(binary)==args.binary_sha
    build=json.loads(binary.with_suffix('.json').read_text())
    runtime=json.loads((RUNTIME/'dependency_manifest.json').read_text())
    output=args.output;log=output.with_suffix('.cover.jsonl')
    if output.exists() or log.exists():raise FileExistsError(output)
    env=dict(os.environ,LD_LIBRARY_PATH=runtime['ld_library_path'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    command=[str(binary),str(args.graph.resolve()),'cover',str(args.rounds),str(args.seconds),str(args.boxes),str(log.resolve())]
    def limit():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    started=time.monotonic()
    try:
        done=subprocess.run(command,env=env,capture_output=True,text=True,
                            timeout=args.seconds+10,preexec_fn=limit)
        result=dict(status='completed' if done.returncode==0 else 'error',
            result=json.loads(done.stdout) if done.returncode==0 else None,
            stdout=done.stdout,stderr=done.stderr,returncode=done.returncode)
    except subprocess.TimeoutExpired as exc:
        result=dict(status='timeout',stdout=(exc.stdout or b'').decode(errors='replace'),
                    stderr=(exc.stderr or b'').decode(errors='replace'))
    result.update(command=command,wall_seconds=time.monotonic()-started,
        graph_sha256=sha(args.graph),binary_sha256=sha(binary),source_sha256=build['source_sha256'],
        build_manifest=build,global_recovery_proved=False,
        trust_scope='Trusted IBEX/HC4, requiring separate coverage and arithmetic replay audits')
    output.write_text(json.dumps(result,indent=2)+'\n')
    short={k:v for k,v in result.items() if k not in ('stdout','command','build_manifest','result')}
    if result.get('result'):short['cover']={k:v for k,v in result['result'].items() if k!='frontier'}
    print(json.dumps(short,indent=2),flush=True)
