"""Numeric research scheduling only; smaller optical caps are NOT proved."""
from pathlib import Path
import argparse,hashlib,json,resource,shutil,subprocess,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
ap=argparse.ArgumentParser();ap.add_argument('--caps',required=True);ap.add_argument('--seconds',type=float,default=30);ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--binary',type=Path);a=ap.parse_args();caps=tuple(map(int,a.caps.split(',')))
if len(caps)!=3 or min(caps)<0 or max(caps)>4096:raise ValueError('Three bounded hypothetical caps required')
if a.output.exists():raise FileExistsError(a.output)
a.output.parent.mkdir(exist_ok=True,parents=True);source=HERE/'hypothetical_magnitude_scan.cpp';binary=a.binary or HERE/'hypothetical_magnitude_scan'
if a.binary is None:
 command=['g++','-std=c++17','-O3',str(source),'-o',str(binary)]
 process=subprocess.run(command,capture_output=True,text=True,timeout=45,preexec_fn=limits)
 if process.returncode:print(process.stderr);process.check_returncode()
 build=dict(source_sha256=sha(source),binary_sha256=sha(binary),command=command)
 archive=HERE/'binaries'/sha(binary)
 if not archive.exists():shutil.copy2(binary,archive);shutil.copy2(source,archive.with_suffix('.cpp'));archive.with_suffix('.json').write_text(json.dumps(build,indent=2))
 binary=archive
else:build=json.loads(binary.with_suffix('.json').read_text())
tables=HERE.parent/'algebra/directed_magnitude_tables';keys=HERE/'global_magnitude/scan60.remaining.bin';parent=HERE/'global_magnitude/scan60.json'
sine=tables/'sin4000_i64le.bin';rows=tables/'rows_i64le.bin'
inputs={str(p.relative_to(ROOT)):sha(p) for p in (keys,parent,sine,rows,tables/'certificate.json')}
prefix=a.output.with_suffix('');command=[str(binary),str(keys),str(sine),str(rows),str(prefix),str(a.seconds),'22750',*map(str,caps)]
start=time.perf_counter();process=subprocess.run(command,capture_output=True,text=True,timeout=a.seconds+20,preexec_fn=limits)
if process.returncode:print(process.stderr);process.check_returncode()
result=json.loads(process.stdout)
for name,value in inputs.items():
 if sha(ROOT/name)!=value:raise ValueError('Hypothetical input changed')
outputs=[Path(str(prefix)+s) for s in ('.removed.bin','.remaining.bin','.progress.jsonl')]
report=dict(status='HYPOTHETICAL_OPTICAL_CAPS_ONLY',caps_assumed_not_proved=caps,result=result,command=command,build=build,
 input_hashes=inputs,output_hashes={str(p.relative_to(ROOT)):sha(p) for p in outputs},
 runner_sha256=sha(Path(__file__)),seconds=time.perf_counter()-start,
 actual_cells_removed=0,actual_exclusions_proved=False,global_recovery_proved=False)
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(caps=caps,result=result)),flush=True)
