"""Bounded isolated IBEX first-face upper proposer; archive exact executable."""
from build_run import *
ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=60);ap.add_argument('--nodes',type=int,default=2000000)
ap.add_argument('--eval',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
if a.output.exists():raise FileExistsError(a.output)
source=HERE/'first_face_upper_v3_2048_ibex.cpp';binary=HERE/'first_face_upper_v3_2048_ibex';data=HERE/'first_face_upper_v3_2048/input.tsv'
cmd=['g++','-std=c++17','-O1','-frounding-math','-ffloat-store','-msse3',str(source),'-o',str(binary),
 '-I'+str(IBEX/'include'),'-I'+str(IBEX/'include/ibex'),'-I'+str(IBEX/'include/ibex/3rd'),
 '-I'+str(RUNTIME/'unpacked/usr/include'),'-L'+str(IBEX/'lib'),
 '-Wl,-rpath-link,'+str(RUNTIME/'unpacked/usr/lib/x86_64-linux-gnu'),'-libex']
def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=60,preexec_fn=limits)
if p.returncode:print(p.stderr,flush=True);p.check_returncode()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
archive=HERE/'binaries'/sha(binary)
build=dict(command=cmd,source_sha256=sha(source),binary_sha256=sha(binary),
 ibex_library_sha256=sha(IBEX/'lib/libibex.so'),dependency_manifest_sha256=sha(RUNTIME/'dependency_manifest.json'),
 compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout)
if not archive.exists():
 shutil.copy2(binary,archive);shutil.copy2(source,archive.with_suffix('.cpp'));archive.with_suffix('.json').write_text(json.dumps(build,indent=2))
log=a.output.with_suffix('.jsonl')
command=[str(archive),str(data),'eval',str(a.eval)] if a.eval else [str(archive),str(data),'cover',str(a.seconds),str(a.nodes),str(log),'ray_priority']
start=time.perf_counter();p=subprocess.run(command,env=env,capture_output=True,text=True,timeout=a.seconds+10,preexec_fn=limits)
if p.returncode:print(p.stderr,flush=True);p.check_returncode()
result=json.loads(p.stdout)
report=dict(build,execution_command=command,wall_seconds=time.perf_counter()-start,result=result,input_sha256=sha(data),
 input_metadata_sha256=sha(HERE/'first_face_upper_v3_2048/input.json'),log_sha256=sha(log) if not a.eval else None,
 exact_python_replay_required_before_promotion=True,complete_exact_certificate_emitted=False,global_recovery_proved=False)
a.output.write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='result'}),flush=True)
if not a.eval:print(json.dumps({k:v for k,v in result.items() if k not in ('frontier','root')}),flush=True)
