from pathlib import Path
import hashlib,json,resource,shutil,subprocess,time
HERE=Path(__file__).resolve().parent;OUT=HERE/'pair_order/cube_1_100_qualified'
source=HERE/'pair_survivor_scan.cpp';binary=HERE/'pair_survivor_scan'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
command=['g++','-std=c++17','-O3',str(source),'-o',str(binary)]
p=subprocess.run(command,capture_output=True,text=True,timeout=30,preexec_fn=limits);p.check_returncode()
archive=HERE/'binaries'/sha(binary);build=dict(source_sha256=sha(source),binary_sha256=sha(binary),command=command,
 compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout)
if not archive.exists():shutil.copy2(binary,archive);shutil.copy2(source,archive.with_suffix('.cpp'));archive.with_suffix('.json').write_text(json.dumps(build,indent=2))
start=time.perf_counter();p=subprocess.run([str(archive),str(OUT/'cube.bin')],capture_output=True,text=True,timeout=30,preexec_fn=limits);p.check_returncode()
result=json.loads(p.stdout);summary=json.loads((OUT/'summary.json').read_text())
assert result['total_survivors']==summary['all_grid_triples']-summary['conditional_excluded_triples']
report=dict(build,wall_seconds=time.perf_counter()-start,result=result,cube_sha256=sha(OUT/'cube.bin'),
 summary_sha256=sha(OUT/'summary.json'),conditional_grid_only=True,no_cells_removed=True,global_recovery_proved=False)
path=OUT/'survivor_diagnostic.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(report,indent=2));print(json.dumps(dict(total=result['total_survivors'],seconds=report['wall_seconds'],
 near=[sum(b['touches_signed_collision'][i] for b in result['branches']) for i in range(3)],
 zero=sum(b['touches_any_zero_speed'] for b in result['branches']),
 near_or_zero=[sum(b['touches_zero_or_collision'][i] for b in result['branches']) for i in range(3)])),flush=True)
