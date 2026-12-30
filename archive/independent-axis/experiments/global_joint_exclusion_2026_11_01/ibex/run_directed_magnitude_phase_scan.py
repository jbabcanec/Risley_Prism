"""Bounded archived phase-mask proposal scan, preserving every predecessor key."""
from pathlib import Path
import argparse,hashlib,json,resource,shutil,subprocess,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def limit():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=30);ap.add_argument('--rows',type=int,default=22750)
ap.add_argument('--output',type=Path,required=True);ap.add_argument('--binary',type=Path);a=ap.parse_args()
if a.output.exists():raise FileExistsError(a.output)
a.output.parent.mkdir(exist_ok=True,parents=True);source=HERE/'directed_magnitude_phase_scan.cpp';binary=a.binary or HERE/'directed_magnitude_phase_scan'
if a.binary is None:
 command=['g++','-std=c++17','-O3','-Wall','-Wextra',str(source),'-o',str(binary)]
 build=subprocess.run(command,capture_output=True,text=True,timeout=45,preexec_fn=limit)
 if build.returncode:print(build.stderr);build.check_returncode()
 metadata=dict(source_sha256=sha(source),binary_sha256=sha(binary),command=command,compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout)
 archived=HERE/'binaries'/sha(binary)
 if not archived.exists():shutil.copy2(binary,archived);shutil.copy2(source,archived.with_suffix('.cpp'));archived.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
 binary=archived
else:metadata=json.loads(binary.with_suffix('.json').read_text())
if sha(binary)!=metadata['binary_sha256'] or sha(binary.with_suffix('.cpp'))!=metadata['source_sha256']:raise ValueError('Changed integer binary/source archive')
tables=HERE.parent/'algebra/directed_magnitude_tables';predecessor=HERE/'global_magnitude/scan60.json';keys=HERE/'global_magnitude/scan60.remaining.bin'
sine=tables/'sin4000_i64le.bin';rows=tables/'rows_i64le.bin';certificate=tables/'certificate.json'
optical=HERE.parent/'algebra/directed_magnitude_proved/optical_certificate.json'
parent=json.loads(predecessor.read_text())
if parent['output_hashes'][str(keys.relative_to(ROOT))]!=sha(keys):raise ValueError('Predecessor survivor file changed')
inputs={str(p.relative_to(ROOT)):sha(p) for p in (keys,predecessor,sine,rows,certificate,optical)}
prefix=a.output.with_suffix('');command=[str(binary),str(keys),str(sine),str(rows),str(prefix),str(a.seconds),str(a.rows)]
start=time.perf_counter();process=subprocess.run(command,capture_output=True,text=True,timeout=a.seconds+25,preexec_fn=limit)
if process.returncode:print(process.stderr);process.check_returncode()
for name,value in inputs.items():
 if sha(ROOT/name)!=value:raise ValueError('Phase-scan input changed')
result=json.loads(process.stdout);outputs=[Path(str(prefix)+suffix) for suffix in ('.removed.bin','.remaining.bin','.progress.jsonl')]
report=dict(result=result,command=command,build=metadata,input_hashes=inputs,output_hashes={str(p.relative_to(ROOT)):sha(p) for p in outputs},
 runner_source_sha256=sha(Path(__file__)),wall_seconds=time.perf_counter()-start,proof_status='PROPOSAL_PENDING_INDEPENDENT_PHASE_PARTITION_REPLAY',
 predecessor_complete_native_proof_required=True,actual_exclusions_proved=False,global_recovery_proved=False)
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(result),flush=True)
