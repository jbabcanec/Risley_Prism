"""WSL runner for bounded integer cube diagnostics; no model certificate."""
from pathlib import Path
import argparse,hashlib,json,resource,shutil,subprocess,time
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
ap=argparse.ArgumentParser();ap.add_argument('--folder',required=True);ap.add_argument('--seconds',type=float,default=30);a=ap.parse_args()
source=HERE/'pair_cube.cpp';binary=HERE/'pair_cube';out=HERE/'pair_order'/a.folder
if (out/'run.json').exists():raise FileExistsError(out/'run.json')
cmd=['g++','-std=c++17','-O3',str(source),'-o',str(binary)]
p=subprocess.run(cmd,capture_output=True,text=True,timeout=30,preexec_fn=limits);p.check_returncode()
archive=HERE/'binaries'/sha(binary)
if not archive.exists():shutil.copy2(binary,archive);shutil.copy2(source,archive.with_suffix('.cpp'))
manifest=dict(command=cmd,source_sha256=sha(source),binary_sha256=sha(binary),
 compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout,arithmetic='Unsigned integer bitset union, no interval or floating model operations')
if not archive.with_suffix('.json').exists():archive.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
command=[str(archive),str(out/'masks.bin'),str(out/'cube.bin'),str(a.seconds)]
start=time.perf_counter();p=subprocess.run(command,capture_output=True,text=True,timeout=a.seconds+10,preexec_fn=limits);p.check_returncode()
report=dict(manifest,command=command,result=json.loads(p.stdout),wall_seconds=time.perf_counter()-start,
 input_sha256=sha(out/'masks.bin'),output_sha256=sha(out/'cube.bin'),assumption='UNPROVED_FACE_MONOTONICITY',global_recovery_proved=False)
(out/'run.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
