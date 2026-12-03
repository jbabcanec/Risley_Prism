"""Archived directed-interval helper snapshots, bounded and replayable."""
from build_run import *
ap=argparse.ArgumentParser();ap.add_argument('--graph',type=Path,required=True);ap.add_argument('--requests',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True);ap.add_argument('--binary',type=Path);ap.add_argument('--seconds',type=float,default=20);a=ap.parse_args()
if a.output.exists():raise FileExistsError(a.output)
source=HERE/'dag_snapshot.cpp';binary=a.binary or HERE/'dag_snapshot'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
if a.binary is None:
 command=['g++','-std=c++17','-O1','-frounding-math','-ffloat-store','-msse3',str(source),'-o',str(binary),
  '-I'+str(IBEX/'include'),'-I'+str(IBEX/'include/ibex'),'-I'+str(IBEX/'include/ibex/3rd'),
  '-I'+str(RUNTIME/'unpacked/usr/include'),'-L'+str(IBEX/'lib'),'-Wl,-rpath-link,'+str(RUNTIME/'unpacked/usr/lib/x86_64-linux-gnu'),'-libex']
 process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=60,preexec_fn=limits)
 if process.returncode:print(process.stderr);process.check_returncode()
 build=dict(command=command,source_sha256=sha(source),binary_sha256=sha(binary),ibex_library_sha256=sha(IBEX/'lib/libibex.so'),
  dependency_manifest_sha256=sha(RUNTIME/'dependency_manifest.json'),compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout)
 archive=HERE/'binaries'/sha(binary)
 if not archive.exists():shutil.copy2(binary,archive);shutil.copy2(source,archive.with_suffix('.cpp'));archive.with_suffix('.json').write_text(json.dumps(build,indent=2))
 binary=archive
else:build=json.loads(binary.with_suffix('.json').read_text())
command=[str(binary),str(a.graph),'snapshot','1',str(a.seconds),'8','',str(a.requests),'dag_hc4','10']
start=time.perf_counter();p=subprocess.run(command,env=env,capture_output=True,text=True,timeout=a.seconds+10,preexec_fn=limits)
if p.returncode:print(p.stderr);p.check_returncode()
result=json.loads(p.stdout);report=dict(result=result,command=command,wall_seconds=time.perf_counter()-start,
 graph_sha256=sha(a.graph),graph_metadata_sha256=sha(a.graph.with_suffix('.json')),requests_sha256=sha(a.requests),
 binary_sha256=sha(binary),source_sha256=build['source_sha256'],build=build,
 underlying_graph_primitive_semantics_unchanged=True,helpers_are_not_branching_unknowns=True,global_recovery_proved=False)
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(output=str(a.output),cells=len(result['events']),
 nodes=len(result['original_mapping']),operators=len(result['operators']),seconds=report['wall_seconds'])),flush=True)
