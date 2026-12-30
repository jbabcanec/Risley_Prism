"""Independent complete serialized-leaf replay and adversarial proof controls."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import argparse,json,time,hashlib
import first_partial_lower_scaled10_v2_certificate as gate
from native_direction_caps import ROOT,plain,digest


def fresh_batch(arguments):
    first,rows,face,R,bits=arguments;h=hashlib.sha256()
    for index,row in enumerate(rows,first):
        value=gate.kernel.enclosure(gate.cell(row['cell']),face,R,bits=bits)
        if digest(value)!=digest({k:v for k,v in row.items() if k not in ('path','cell')}):raise ValueError('Serialized leaf differs from independent fresh arithmetic')
        h.update((str(index)+':'+row['path']+':'+digest(value)+'\n').encode())
    return first,len(rows),h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--certificate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 1<=a.workers<=3:raise ValueError('Bounded replay workers required')
    started=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());proof=json.loads(a.certificate.read_text())
    if proof['complete'] is not True or proof['pending_cells'] or proof['pending']:raise ValueError('Uniform lower theorem is still partial')
    basis=gate.basis(record,proof['face_index'],proof['bits'],F(proof['uniform_partial_lower']))
    if any(digest(proof[k])!=digest(v) for k,v in basis.items()):raise ValueError('Changed native domain/foundation')
    gate.audit(proof,arithmetic=False);leaves=[r for r in proof['rows'] if r['kind']!='split'];chunks=[];finished=0
    R=F(proof['output_strip_abs_upper']);face=proof['face_index'];bits=proof['bits'];replay_start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(fresh_batch,(j,leaves[j:j+2048],face,R,bits)) for j in range(0,len(leaves),2048)]
        for f in as_completed(futures):
            row=f.result();chunks.append(row);finished+=row[1]
            if finished%16384==0 or finished==len(leaves):print(json.dumps(dict(independent_leaf_replay=finished,total=len(leaves))),flush=True)
    offset=0
    for first,count,h in sorted(chunks):
        if first!=offset:raise ValueError('Independent replay has a gap or overlap')
        offset+=count
    if offset!=len(leaves):raise ValueError('Independent replay incomplete')
    fresh_seconds=time.perf_counter()-replay_start
    values={(gate.cell(row['cell']),face,R,bits):{k:v for k,v in row.items() if k not in ('path','cell')} for row in leaves}
    if len(values)!=len(leaves):raise ValueError('Repeated terminal box')
    def replayed(box,face,R,*,bits):return deepcopy(values[(box,face,R,bits)])
    rejected=[]
    with patch.object(gate.kernel,'enclosure',side_effect=replayed):
        if not gate.verify(record,proof):raise ValueError('Complete proof gate rejected freshly replayed leaves')
        changes=(
            ('partial_status',lambda q:q.__setitem__('complete',False)),
            ('false_global_claim',lambda q:q.__setitem__('global_recovery_proved',True)),
            ('unreplayed_claim',lambda q:q.__setitem__('every_terminal_leaf_arithmetic_replayed',False)),
            ('narrowed_prior',lambda q:q['original_prior'][0].__setitem__(0,'-3')),
            ('raised_scale_floor',lambda q:q['scaled_H_lower_route'].__setitem__('global_positive_scale_lower','1')),
            ('split_at_boundary',lambda q:q['rows'][0].__setitem__('midpoint',q['rows'][0]['cell'][q['rows'][0]['dimension']][0])),
            ('false_lower_leaf',lambda q:next(r for r in q['rows'] if r['kind']=='bounded').__setitem__('partial_lower','0')),
            ('missing_terminal_region',lambda q:q['rows'].pop()))
        for name,change in changes:
            q=deepcopy(proof);change(q)
            if gate.verify(record,q):raise AssertionError('Corrupted proof accepted: '+name)
            rejected.append(name)
    for name,value in basis['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Proof source changed during independent replay')
    result=dict(status='PASS',certificate_sha256=hashlib.sha256(a.certificate.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gate_sha256=hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest(),
        kernel_adapter_sha256=hashlib.sha256(Path(gate.kernel.__file__).read_bytes()).hexdigest(),
        serialized_complete_proof_freshly_replayed=True,terminal_leaves_freshly_replayed=len(leaves),fresh_replay_seconds=fresh_seconds,
        independent_chunk_bindings=sorted(chunks),negative_controls=rejected,all_current_source_and_domain_bindings_rechecked=True,
        cached_arithmetic_used_only_after_fresh_complete_replay_for_structural_tamper_controls=True,seconds=time.perf_counter()-started,global_recovery_proved=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='independent_chunk_bindings'}),flush=True)


if __name__=='__main__':main()
