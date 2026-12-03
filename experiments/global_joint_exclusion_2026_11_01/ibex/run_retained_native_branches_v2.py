"""Bounded WSL proposals: one independent cover per complete native label."""
from build_run import *


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seconds',type=float,default=50)
    p.add_argument('--per-cell',type=float,default=4);p.add_argument('--boxes',type=int,default=127);p.add_argument('--ids',type=int,nargs='+');a=p.parse_args()
    if not 0<a.seconds<=180 or not 0<a.per_cell<=90 or not 1<=a.boxes<=4095:raise ValueError('Bounded native search required')
    directory=a.directory.resolve();selection=directory/'selection.json';selected=json.loads(selection.read_text())
    selection_sha=sha(selection);graph=HERE/'normalized_temporal/graph_200.tsv';binary=HERE/'binaries/a186ad175ee5e67a425f891177c843bf1b439b1dd10bfc09614bd2840c83024f'
    build=json.loads(binary.with_suffix('.json').read_text());graph_sha=sha(graph)
    if sha(binary)!=binary.name or sha(binary.with_suffix('.cpp'))!=build['source_sha256']:raise ValueError('Changed archived executable')
    def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    begun=time.perf_counter();reports=[]
    for cell in selected['cells']:
        if a.ids is not None and cell['id'] not in a.ids:continue
        remaining=a.seconds-(time.perf_counter()-begun)
        if remaining<=0:break
        cid=cell['id'];output=directory/f'cell_{cid}.json';log=output.with_suffix('.cover.jsonl');request=directory/f'cell_{cid}.tsv'
        if output.exists() or log.exists():raise FileExistsError(output)
        seconds=min(a.per_cell,remaining);command=[str(binary),str(graph),'cover','1',str(seconds),str(a.boxes),str(log),str(request),'dag_hc4','10','volume','physics']
        start=time.perf_counter();process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=seconds+10,preexec_fn=limits)
        result=json.loads(process.stdout) if process.returncode==0 else None
        report=dict(returncode=process.returncode,stdout=process.stdout,stderr=process.stderr,result=result,
            status='completed' if process.returncode==0 else 'error',wall_seconds=time.perf_counter()-start,command=command,
            graph_sha256=graph_sha,binary_sha256=sha(binary),source_sha256=build['source_sha256'],build_manifest=build,
            resume_sha256=sha(request),selection_sha256=selection_sha,runner_source_sha256=sha(__file__),
            global_recovery_proved=False,trust_scope='Proposal only; independent closed-cover and complete inherited-helper tree replay required')
        output.write_text(json.dumps(report,indent=2)+'\n')
        reports.append(dict(id=cid,status=report['status'],complete=bool(result and result['complete_cover']),
            visited=None if result is None else result['visited'],pending=None if result is None else result['frontier_count']))
        if len(reports)%8==0:print(json.dumps(dict(processed=len(reports),proposed_complete=sum(r['complete'] for r in reports),seconds=time.perf_counter()-begun)),flush=True)
    if sha(selection)!=selection_sha or sha(graph)!=graph_sha:raise ValueError('Inputs changed during proposal batch')
    out=directory/'run_summary.json'
    if out.exists():raise FileExistsError(out)
    summary=dict(selection_sha256=selection_sha,processed=len(reports),reports=reports,seconds=time.perf_counter()-begun,
        graph_sha256=graph_sha,source_sha256=sha(__file__),unprocessed_native_labels_retained=True,global_recovery_proved=False)
    out.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(dict(processed=len(reports),proposed_complete=sum(r['complete'] for r in reports),seconds=summary['seconds'])),flush=True)


if __name__=='__main__':main()

