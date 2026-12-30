"""Bounded proposals over explicit necessary unions, one coarse group each."""
from build_run import *

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seconds',type=float,default=180)
    p.add_argument('--per-group',type=float,default=45);p.add_argument('--boxes',type=int,default=2047);p.add_argument('--ids',type=int,nargs='+');p.add_argument('--slices',type=int,default=2);p.add_argument('--queue',choices=('dfs','volume'),default='dfs');a=p.parse_args()
    if not 2<=a.slices<=200:raise ValueError('Bounded interval work multiplier required')
    if not 0<a.seconds<=300 or not 0<a.per_group<=90 or not 1<=a.boxes<=4095:raise ValueError('Bounded group search required')
    directory=a.directory.resolve();selection=directory/'selection.json';selected=json.loads(selection.read_text());selection_sha=sha(selection)
    graph=HERE/'shared_power_native/graph_200.tsv';binary=HERE/'binaries/cee751f23a3c8e6c49f5f60dc8b14bcd2c89a0de7c361ebc20afdc7b970ffc77'
    build=json.loads(binary.with_suffix('.json').read_text());graph_sha=sha(graph)
    if sha(binary)!=binary.name or sha(binary.with_suffix('.cpp'))!=build['source_sha256']:raise ValueError('Changed archived union engine')
    def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    start=time.perf_counter();reports=[]
    for group in selected['groups']:
        if a.ids is not None and group['id'] not in a.ids:continue
        remaining=a.seconds-(time.perf_counter()-start)
        if remaining<=0:break
        gid=group['id'];request=directory/f'group_{gid}.tsv';union=directory/f'group_{gid}.union.tsv'
        output=directory/f'group_{gid}.json';log=output.with_suffix('.cover.jsonl')
        if output.exists() or log.exists():raise FileExistsError(output)
        seconds=min(a.per_group,remaining);command=[str(binary),str(graph),'cover','1',str(seconds),str(a.boxes),str(log),str(request),'dag_hc4',str(a.slices),a.queue,'physics',str(union),str(HERE/'shared_power_native/power_bindings.tsv')]
        began=time.perf_counter();process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=seconds+15,preexec_fn=limits)
        result=json.loads(process.stdout) if process.returncode==0 else None
        report=dict(returncode=process.returncode,stdout=process.stdout,stderr=process.stderr,result=result,status='completed' if process.returncode==0 else 'error',
            wall_seconds=time.perf_counter()-began,command=command,graph_sha256=graph_sha,binary_sha256=sha(binary),source_sha256=build['source_sha256'],build_manifest=build,
            resume_sha256=sha(request),union_sha256=sha(union),selection_sha256=selection_sha,runner_source_sha256=sha(__file__),global_recovery_proved=False,
            trust_scope='Proposal only; exact group-member scope, closed native cover, and fresh inherited union/HC4 tree replay required')
        output.write_text(json.dumps(report,indent=2)+'\n')
        row=dict(id=gid,members=group['member_count'],complete=bool(result and result['complete_cover']),
            visited=None if result is None else result['visited'],pending=None if result is None else result['frontier_count'],seconds=report['wall_seconds'])
        reports.append(row);print(json.dumps(row),flush=True)
    if sha(selection)!=selection_sha or sha(graph)!=graph_sha:raise ValueError('Group proposal input changed')
    summary=dict(selection_sha256=selection_sha,source_sha256=sha(__file__),graph_sha256=graph_sha,processed=len(reports),reports=reports,
        all_unprocessed_and_unfinished_groups_retained=True,global_recovery_proved=False,seconds=time.perf_counter()-start)
    output=directory/'run_summary.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
