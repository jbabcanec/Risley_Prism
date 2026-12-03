"""Closed-boundary candidate retention and an explicit union-gap control."""
from pathlib import Path
from fractions import Fraction as F
import sys,json,subprocess,os
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(HERE)]
import risley_lattice.validated_arithmetic
import verify_native_power_resume as resumed
from types import SimpleNamespace
check=SimpleNamespace(__file__=resumed.__file__,BINARY=resumed.BINARY,GRAPH=resumed.GRAPH,live_union_tree=lambda graph,union,events,strategy,slices:resumed.live(events,union,strategy,slices))
from verify_cover import graph_contract,audit_events,load_prefix,sha
from verify_retained_native_branches import validate_parents


def linux(path):
    s=Path(path).resolve().as_posix();return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s


def run(directory,name,root,union):
    request=directory/(name+'.tsv');output=directory/(name+'.json');log=directory/(name+'.cover.jsonl')
    request.write_text('RISLEY_IBEX_FRONTIER_V1 2 1\n1 '+' '.join(float(v).hex() for pair in root for v in pair)+'\n',encoding='utf8',newline='\n')
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime';manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    command=[linux(HERE/'binaries'/check.BINARY),linux(check.GRAPH),'cover','1','10','31',linux(log),linux(request),'dag_hc4','10','volume','physics',linux(union),linux(HERE/'shared_power_subset/power_bindings.tsv')]
    actual=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command] if os.name=='nt' else command
    env=None if os.name=='nt' else dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
    process=subprocess.run(actual,env=env,capture_output=True,text=True,timeout=30)
    if process.returncode:raise ValueError('Union control runtime failed code '+str(process.returncode)+': '+process.stdout+process.stderr)
    result=json.loads(process.stdout);output.write_text(json.dumps(dict(result=result,command=command,stdout=process.stdout,returncode=0),indent=2)+'\n')
    events,ignored=load_prefix(log)
    if ignored:raise ValueError('Truncated control tree')
    return result,events


def main():
    directory=HERE/'shared_power_subset_candidate_controls_v2'
    if directory.exists():raise FileExistsError(directory)
    directory.mkdir();record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';candidate=record.with_name('candidate.json')
    point=tuple(F(v) for v in json.loads(candidate.read_text())['result']['parameters'])
    prior,target,binding=graph_contract(check.GRAPH,record,candidate)
    old_request=HERE/'retained_helper_positive_control/request.tsv';words=old_request.read_text().splitlines()[1].split()
    root=tuple(tuple(F(float.fromhex(v)) for v in words[1+2*j:3+2*j]) for j in range(18))
    left,right=list(root),list(root);left[14]=(root[14][0],point[14]);right[14]=(F(float(point[14]+F(1,1000))),root[14][1])
    if not left[14][1]<right[14][0]<right[14][1]:raise ValueError('No strict control gap')
    union=directory/'union.tsv'
    union.write_text('RISLEY_IBEX_UNION_V1 2\n'+''.join(str(i)+' '+' '.join(float(v).hex() for pair in b for v in pair)+'\n' for i,b in enumerate((left,right),1)),encoding='utf8',newline='\n')
    result,events=run(directory,'boundary_candidate',root,union);state=audit_events(prior,target,events,result,{1:root},2);validate_parents(events,1)
    retained=0
    for event in events:
        if all(F(a)<=x<=F(b) for x,(a,b) in zip(point,event['input'])):
            retained+=1
            if event['empty'] or any(not F(a)<=x<=F(b) for x,(a,b) in zip(point,event['contracted'])):raise ValueError('Closed-boundary candidate lost')
    if not retained or not any(all(a<=x<=b for x,(a,b) in zip(point,box)) for box in state['pending'].values()):raise ValueError('Candidate absent from retained frontier')
    arithmetic=check.live_union_tree(check.GRAPH,union,events,'dag_hc4','10')
    gap_point=list(point);gap_point[14]=F(float((left[14][1]+right[14][0])/2));gap_box=tuple((x,x) for x in gap_point)
    gap_result,gap_events=run(directory,'open_gap',gap_box,union);gap_state=audit_events(prior,target,gap_events,gap_result,{1:gap_box},2);validate_parents(gap_events,1)
    if gap_state['pending'] or gap_state['covered'] or len(gap_state['excluded'])!=1:raise ValueError('A point in the explicit union gap was retained')
    gap_replay=check.live_union_tree(check.GRAPH,union,gap_events,'dag_hc4','10')
    proof=dict(status='PASS',closed_boundary_candidate_nodes_retained=retained,branch_events=len(events),candidate_retained_in_frontier=True,
        explicit_open_union_gap_point_excluded=True,boundary_tree_fresh_replay=arithmetic,gap_tree_fresh_replay=gap_replay,
        source_sha256=sha(__file__),checker_sha256=sha(check.__file__),binary_sha256=check.BINARY,graph_sha256=sha(check.GRAPH),
        candidate_sha256=sha(candidate),input_union_sha256=sha(union),candidate_used_only_for_regression_control=True,
        synthetic_union_not_used_for_global_exclusion=True,no_native_labels_removed=True,global_recovery_proved=False)
    (directory/'controls.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
