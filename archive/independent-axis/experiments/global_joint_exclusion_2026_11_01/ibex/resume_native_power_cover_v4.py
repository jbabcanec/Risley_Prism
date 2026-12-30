"""Bounded, resumable native cover stages; every unprocessed root is retained.

The initial checkpoint is an existing coarse-group tree. Each new stage
chooses the largest remaining boxes, starts fresh helper intervals, and
keeps the other boxes explicitly. Parent native contractions persist.
All outputs are proposals until the independent chain replay succeeds.
"""
from build_run import *
import math
GRAPH=HERE/'shared_power_subset/graph.tsv'
POWER=HERE/'shared_power_subset/power_bindings.tsv'
BINARY=HERE/'binaries/c46e3b6627b920d892c41ff97835829bb80aa51d29fa606628c854ef03775950'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed-directory',type=Path);p.add_argument('--group',type=int);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--stages',type=int,default=3);p.add_argument('--seconds',type=float,default=45)
    p.add_argument('--batch',type=int,default=512);p.add_argument('--boxes',type=int,default=2047);a=p.parse_args()
    if not 1<=a.stages<=6 or not 0<a.seconds<=60 or not 1<=a.batch<=1024 or not 1<=a.boxes<=4095:raise ValueError('Bounded native continuation required')
    if a.output.exists():raise FileExistsError(a.output)
    if (a.checkpoint is None)==(a.seed_directory is None):raise ValueError('Choose either a seed directory or a previous checkpoint')
    previous=json.loads(a.checkpoint.read_text()) if a.checkpoint is not None else None
    if previous is not None:
        a.seed_directory=Path(previous['seed_directory']);a.group=previous['seed_group']
    if a.group is None:raise ValueError('Seed group required')
    directory=a.output.resolve();directory.mkdir();seed=a.seed_directory.resolve();seed_run=seed/f'group_{a.group}.json'
    selected=json.loads((seed/'selection.json').read_text());group=next(g for g in selected['groups'] if g['id']==a.group)
    seed_report=json.loads(seed_run.read_text());old=seed_report['result']
    if seed_report['returncode'] or old['mode']!='cover':raise ValueError('A completed bounded seed invocation is required')
    frontier={r['id']:r['box'] for r in old['frontier']};next_id=old['next_id'];covered=old['accuracy_covered'];root=group['box']
    union=seed/f'group_{a.group}.union.tsv';build=json.loads(BINARY.with_suffix('.json').read_text());widths=[float(b)-float(v) for v,b in root]
    pins={str(p.resolve()):sha(p) for p in (GRAPH,GRAPH.with_suffix('.json'),POWER,BINARY,BINARY.with_suffix('.cpp'),BINARY.with_suffix('.json'),seed_run,seed/'selection.json',union,Path(__file__))}
    def score(item):return math.prod((b-a)/w for (a,b),w in zip(item[1],widths))
    def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    summaries=[];initial_volume=sum(score(r) for r in frontier.items());started=time.perf_counter()
    if previous is not None:
        if previous['seed_report_sha256']!=sha(seed_run):raise ValueError('Previous checkpoint has a different seed')
        for name,value in previous['input_and_source_hashes'].items():
            if sha(Path(name))!=value:raise ValueError('Previous checkpoint input changed')
        pins.update(previous['input_and_source_hashes']);pins[str(a.checkpoint.resolve())]=sha(a.checkpoint)
        frontier={r['id']:r['box'] for r in previous['frontier']};next_id=previous['next_id'];covered=previous['accuracy_covered_leaves']
        summaries=list(previous['stages']);initial_volume=previous['initial_native_frontier_volume_relative_to_group_hull']
        for row in summaries:
            source=a.checkpoint.parent/f"stage_{row['stage']:03}.json"
            if sha(source)!=row['run_sha256']:raise ValueError('Previous stage changed')
            for suffix in ('.json','.tsv','.cover.jsonl'):
                source=a.checkpoint.parent/f"stage_{row['stage']:03}{suffix}";shutil.copyfile(source,directory/source.name)
    def checkpoint():
        if any(sha(Path(p))!=value for p,value in pins.items()):raise ValueError('Continuation input changed')
        final=dict(schema='resumable_original_native_group_cover.v1',seed_directory=str(seed),seed_group=a.group,seed_report_sha256=sha(seed_run),
            input_and_source_hashes=pins,stages=summaries,initial_native_frontier_volume_relative_to_group_hull=initial_volume,
            next_id=next_id,frontier=[dict(id=i,box=b) for i,b in sorted(frontier.items())],accuracy_covered_leaves=covered,
            original18_parameters_still_unknown=True,original_group_union_preserved=True,helper_restart_only_widens=True,
            all_unselected_roots_retained=True,global_recovery_proved=False,independent_chain_replay_required=True,seconds=time.perf_counter()-started)
        text=json.dumps(final,indent=2)+'\n'
        immutable=directory/f'checkpoint_{len(summaries):03}.json'
        if immutable.exists():raise FileExistsError(immutable)
        immutable.write_text(text)
        temporary=directory/'checkpoint.pending.json';temporary.write_text(text)
        temporary.replace(directory/'checkpoint.json')
    first_stage=len(summaries)+1
    for stage in range(first_stage,first_stage+a.stages):
        if not frontier:break
        chosen=sorted(frontier.items(),key=lambda r:(-score(r),r[0]))[:a.batch];chosen_ids=[i for i,_ in chosen]
        request=directory/f'stage_{stage:03}.tsv';log=directory/f'stage_{stage:03}.cover.jsonl';output=directory/f'stage_{stage:03}.json'
        request.write_text('RISLEY_IBEX_FRONTIER_V1 '+str(next_id)+' '+str(len(chosen))+'\n'+''.join(str(i)+' '+' '.join(float(v).hex() for pair in box for v in pair)+'\n' for i,box in chosen),encoding='utf8',newline='\n')
        command=[str(BINARY),str(GRAPH),'cover','1',str(a.seconds),str(a.boxes),str(log),str(request),'dag_hc4','2','volume','physics',str(union),str(POWER)]
        process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=a.seconds+15,preexec_fn=limits)
        if process.returncode:raise RuntimeError('Native stage failed '+str(process.returncode)+': '+process.stderr[-1200:])
        result=json.loads(process.stdout)
        for i in chosen_ids:del frontier[i]
        for r in result['frontier']:
            if r['id'] in frontier:raise ValueError('Repeated retained native ID')
            frontier[r['id']]=r['box']
        report=dict(stage=stage,selected_root_ids=chosen_ids,input_next_id=next_id,command=command,stdout=process.stdout,stderr=process.stderr,
            returncode=0,status='completed',result=result,graph_sha256=sha(GRAPH),binary_sha256=sha(BINARY),source_sha256=build['source_sha256'],build_manifest=build,
            resume_sha256=sha(request),union_sha256=sha(union),power_binding_sha256=sha(POWER),all_unselected_roots_retained=True,global_recovery_proved=False)
        output.write_text(json.dumps(report,indent=2)+'\n');next_id=result['next_id'];covered+=result['accuracy_covered']
        row=dict(stage=stage,visited=result['visited'],excluded_leaves=result['excluded'],power_verified_empty=result['power_verified_empty'],
            frontier_count=len(frontier),native_frontier_volume_relative_to_group_hull=sum(score(r) for r in frontier.items()),run_sha256=sha(output))
        summaries.append(row);checkpoint();print(json.dumps(row),flush=True)
    if not (directory/'checkpoint.json').exists():checkpoint()



if __name__=='__main__':main()
