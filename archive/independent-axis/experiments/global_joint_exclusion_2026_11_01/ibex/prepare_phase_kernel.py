"""Create an isolated scheduling-only variant of the frozen DAG kernel."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
BASE='7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    source=HERE/'binaries'/f'{BASE}.cpp';manifest=json.loads(source.with_suffix('.json').read_text())
    if sha(source)!=manifest['source_sha256']:raise ValueError('Frozen arithmetic source changed')
    text=source.read_text();replacements=[
        ('split_rule!="width"&&split_rule!="physics"','split_rule!="width"&&split_rule!="physics"&&split_rule!="phase3"'),
        ('struct Cell{unsigned long long id;IntervalVector box;long double score;};','struct Cell{unsigned long long id;IntervalVector box;long double score;unsigned depth=0;};'),
        ('log<<"{\\"id\\":"<<cell.id<<",\\"input\\":"','log<<"{\\"id\\":"<<cell.id<<",\\"depth\\":"<<cell.depth<<",\\"input\\":"'),
        ('int dimension=-1;double largest=-1;\n    for(int j=0;j<n;j++){double w=cell.box[j].diam()/widths[j]*(split_rule=="physics"?split_weights[j]:1);if(w>largest&&cell.box[j].is_bisectable()){largest=w;dimension=j;}}',
         'int dimension=-1;double largest=-1;\n    const bool phase_turn=split_rule=="phase3"&&cell.depth%3==2;\n    for(int j=0;j<n;j++){if(phase_turn&&(j<6||j>8))continue;double w=cell.box[j].diam()/widths[j]*((split_rule=="physics"||split_rule=="phase3")?split_weights[j]:1);if(w>largest&&cell.box[j].is_bisectable()){largest=w;dimension=j;}}\n    if(dimension<0&&phase_turn){for(int j=0;j<n;j++){double w=cell.box[j].diam()/widths[j]*split_weights[j];if(w>largest&&cell.box[j].is_bisectable()){largest=w;dimension=j;}}}'),
        ('queue.push_back({rid,right,volume_score(right)});queue.push_back({lid,left,volume_score(left)});','queue.push_back({rid,right,volume_score(right),cell.depth+1});queue.push_back({lid,left,volume_score(left),cell.depth+1});')]
    for old,new in replacements:
        if text.count(old)!=1:raise ValueError('Frozen source context changed: '+old[:70])
        text=text.replace(old,new)
    target=HERE/'dag_phase.cpp'
    if target.exists():raise FileExistsError(target)
    target.write_text(text,encoding='utf8',newline='\n')
    old_runner=HERE/'build_run.py';runner=old_runner.read_text()
    runner=runner.replace("choices=('width','physics')","choices=('width','physics','phase3')")
    runner=runner.replace("default=HERE/'direct.cpp'","default=HERE/'dag_phase.cpp'")
    path=HERE/'build_run_phase.py'
    if path.exists():raise FileExistsError(path)
    path.write_text(runner,encoding='utf8',newline='\n')
    control=dict(schema='isolated_phase_schedule_kernel.v1',base_binary=BASE,base_source_sha256=sha(source),source_sha256=sha(target),
        runner_sha256=sha(path),generator_sha256=sha(Path(__file__)),replacements=len(replacements),
        scheduling_only=True,interval_operator_or_contractor_changes=False,phase_rule='depth modulo3 equals2: widest normalized phase6..8; other depths existing physics rule',
        resumed_roots_depth=0,all_closed_children_preserved=True,global_recovery_proved=False)
    (HERE/'phase_kernel_preparation.json').write_text(json.dumps(control,indent=2)+'\n');print(json.dumps(control),flush=True)
if __name__=='__main__':main()
