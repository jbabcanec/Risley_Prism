from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,math,hashlib
HERE=Path(__file__).resolve().parent;D=HERE/'normalized_secant'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def volume(b):return math.prod((F(y)-F(x) for x,y in b),start=F(1))
def main():
    names=('baseline256','secant256');results={};events={};initial={}
    for name in names:
        path=D/(name+'.json');r=json.loads(path.read_text());e=[json.loads(v) for v in path.with_suffix('.cover.jsonl').read_text().splitlines()]
        if len(e)!=256 or r['result']['visited']!=256:raise ValueError('Incomplete matched probe')
        events[name]={v['id']:v for v in e};initial[name]={v['id']:v['input'] for v in e}
        before=sum((volume(v['input']) for v in e),F(0));after=sum((volume(v['contracted']) for v in e if not v['empty']),F(0))
        changed=Counter(j for v in e if not v['empty'] for j,(a,b) in enumerate(zip(v['input'],v['contracted'])) if a!=b)
        results[name]=dict(seconds=r['result']['seconds'],excluded=r['result']['excluded'],exact_retained_volume_ratio=str(after/before),retained_volume_ratio=float(after/before),changed_coordinates=dict(changed),run_sha256=sha(path))
    if initial[names[0]]!=initial[names[1]]:raise ValueError('Compared different native boxes')
    differences=Counter();extra_empty=[];changed_cells=[]
    for i,a in events[names[0]].items():
        b=events[names[1]][i]
        if not a['empty'] and b['empty']:extra_empty.append(i)
        if a['empty']!=b['empty'] or (not a['empty'] and a['contracted']!=b['contracted']):changed_cells.append(i)
        if not a['empty'] and not b['empty']:
            for j,(x,y) in enumerate(zip(a['contracted'],b['contracted'])):
                if x!=y:differences[j]+=1
    out=dict(status='MATCHED_NATIVE_NECESSITY_PROBE',results=results,additional_empty_cells=extra_empty,
        native_output_difference_cells=changed_cells,native_output_coordinate_differences=dict(differences),
        native_speed_or_phase_improvement=any(j in range(3) or j in range(6,9) for j in differences),
        candidate_point_retained=json.loads((D/'candidate_point.json').read_text())['result']['empty'] is False,
        compiler_sha256=sha(HERE/'normalized_secant_native_graph.py'),summary_source_sha256=sha(Path(__file__)),
        new_sweep_arithmetic_not_independently_replayed=True,unselected_regions_retained=True,global_recovery_proved=False)
    (D/'comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
if __name__=='__main__':main()
