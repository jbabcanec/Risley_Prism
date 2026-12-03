"""Build a fresh archive without changing earlier runtime manifests."""
from build_run import *
import make_shared_power_lp_resilient_source as generator

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

source=HERE/'shared_power_lp_resilient_cover.cpp';binary=HERE/'shared_power_lp_resilient_cover'
if source.read_text()!=generator.make():raise ValueError('Generated source differs from archived primitive transformation')
if binary.exists():raise FileExistsError(binary)
command=['g++','-std=c++17','-O2','-frounding-math','-ffloat-store','-msse3',str(source),'-o',str(binary),
    '-I'+str(IBEX/'include'),'-I'+str(IBEX/'include/ibex'),'-I'+str(IBEX/'include/ibex/3rd'),
    '-I'+str(RUNTIME/'unpacked/usr/include'),'-L'+str(IBEX/'lib'),
    '-Wl,-rpath-link,'+str(RUNTIME/'unpacked/usr/lib/x86_64-linux-gnu'),'-libex']
process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=60)
if process.returncode:print(process.stderr);process.check_returncode()
build=dict(command=command,compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout,
    source_sha256=sha(source),source_name=source.name,binary_sha256=sha(binary),
    ibex_library_sha256=sha(IBEX/'lib/libibex.so'),dependency_manifest_sha256=sha(RUNTIME/'dependency_manifest.json'),
    generator_source_sha256=sha(generator.__file__),archived_primitive_source_sha256=sha(generator.previous.previous.previous.previous.SOURCE),
    primitive_image_and_backward_implementations_unchanged=True)
archive=HERE/'binaries'/sha(binary)
if archive.exists():raise FileExistsError(archive)
shutil.copy2(binary,archive);shutil.copy2(source,archive.with_suffix('.cpp'))
archive.with_suffix('.json').write_text(json.dumps(build,indent=2)+'\n')
print(json.dumps(dict(binary_sha256=sha(binary),source_sha256=sha(source))),flush=True)
