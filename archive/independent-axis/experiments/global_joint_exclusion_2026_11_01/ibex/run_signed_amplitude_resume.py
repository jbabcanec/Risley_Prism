"""Resume proved necessary amplitude intervals without resetting to the prior."""
from build_run import *

PARENT=HERE/'global_magnitude/signed_second_lower10_full.independent.json'
PARENT_SHA='50e7edf5b3429b954b2c0ba3c5a3bba4d6e79151b8468d04bfcb4142bcbc24b0'
OPTICAL=HERE.parent/'algebra/directed_signed_magnitude_v6_proved/optical_certificate.json'
OPTICAL_SHA='1cbb970d811fd264a76190058c5995ffbf78c45c60571835cbbc95ff15179abd'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def path(name):return ROOT/str(name).replace('\\','/')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=120)
    p.add_argument('--rows',type=int,default=22750);p.add_argument('--passes',type=int,default=8);a=p.parse_args()
    output=a.output.resolve()
    if output.exists():raise FileExistsError(output)
    if not 0<a.seconds<=300 or not 0<=a.rows<=22750 or not 1<=a.passes<=8:raise ValueError('Bounded inherited scan required')
    if sha(PARENT)!=PARENT_SHA or sha(OPTICAL)!=OPTICAL_SHA:raise ValueError('Completed parent/optical receipt changed')
    parent=json.loads(PARENT.read_text());optical=json.loads(OPTICAL.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):
        for name,value in parent[field].items():
            if sha(path(name))!=value:raise ValueError('Completed parent dependency changed')
    states=HERE/'global_magnitude/signed_second_lower10_full.remaining.bin'
    table=HERE.parent/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin'
    rows=HERE.parent/'algebra/directed_magnitude_tables/rows_i64le.bin'
    source=HERE/'signed_amplitude_resume.cpp';binary=HERE/'signed_amplitude_resume'
    if not binary.exists():
        command=['g++','-std=c++17','-O3','-Wall','-Wextra',str(source),'-o',str(binary)]
        process=subprocess.run(command,capture_output=True,text=True,timeout=45)
        if process.returncode:raise RuntimeError(process.stderr)
        build=dict(source_sha256=sha(source),binary_sha256=sha(binary),command=command,
            compiler=subprocess.run(['g++','--version'],capture_output=True,text=True).stdout)
        archive=HERE/'binaries'/sha(binary)
        if archive.exists():raise FileExistsError(archive)
        shutil.copyfile(binary,archive);shutil.copyfile(source,archive.with_suffix('.cpp'));archive.with_suffix('.json').write_text(json.dumps(build,indent=2)+'\n')
    archive=HERE/'binaries'/sha(binary);build=json.loads(archive.with_suffix('.json').read_text())
    if sha(archive)!=build['binary_sha256'] or sha(source)!=build['source_sha256']:raise ValueError('Changed inherited scanner')
    inputs={str(p.relative_to(ROOT)):sha(p) for p in (states,PARENT,OPTICAL,table,rows)}
    output.parent.mkdir(exist_ok=True);prefix=output.with_suffix('')
    command=[str(archive),str(states),str(table),str(rows),str(prefix),str(a.seconds),str(a.rows),str(a.passes),'512','384','256','0','10','10']
    start=time.perf_counter();process=subprocess.run(command,capture_output=True,text=True,timeout=a.seconds+20)
    if process.returncode:raise RuntimeError(process.stderr)
    for name,value in inputs.items():
        if sha(path(name))!=value:raise ValueError('Inherited scan input changed')
    outputs=[Path(str(prefix)+suffix) for suffix in ('.trace.bin','.remaining.bin','.progress.jsonl')]
    report=dict(result=json.loads(process.stdout),command=command,build=build,input_hashes=inputs,
        output_hashes={str(p.relative_to(ROOT)):sha(p) for p in outputs},runner_source_sha256=sha(Path(__file__)),
        parent_independent_receipt_sha256=PARENT_SHA,optical_certificate_path=str(OPTICAL.relative_to(ROOT)),
        original_amplitude_constraints_inherited=True,global_recovery_proved=False,wall_seconds=time.perf_counter()-start,
        proof_status='PROPOSAL_PENDING_COMPLETE_EXACT_RESUMED_TRACE_REPLAY')
    output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['result']),flush=True)


if __name__=='__main__':main()
