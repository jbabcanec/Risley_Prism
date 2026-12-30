"""Refresh V4 source bindings only after proving query bytes unchanged."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from native_smt import build_query,NATIVE_NAMES,rational
from check_node_bounds import high_precision

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
reason='Clarify that V4 positive intersection bounds are original-prior consequences; bind final source while preserving every SMT query byte.'


if __name__=='__main__':
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text())
    x=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    rows=[]
    for name,indices,fixed in (
        ('native_union_12_v4',(0,1,2,10,20,35,50,75,100,125,150,199),False),
        ('native_candidate_1_v4',(0,),True),
        ('native_candidate_6_v4',(0,1,2,50,100,199),True)):
        query=build_query(record,x,indices=indices,encoding='equality',margin_bounds=True)
        text=query['smt2']
        metadata={k:v for k,v in query.items() if k not in ('smt2','definitions','guards')}
        if fixed:
            lines=text.splitlines()[:-3]+[f'(assert (= {n} {rational(v)}))' for n,v in zip(NATIVE_NAMES,x)]
            text='\n'.join(lines+['(check-sat)','(exit)'])+'\n'
            metadata.update(query_sha256=hashlib.sha256(text.encode()).hexdigest(),
                kind='fixed_blind_candidate_compatibility_control',physical_parameters_fixed=18,
                candidate_exterior_assertion_removed=True,global_recovery_proved=False,
                interpretation='Expected delta-SAT control only; independent interval point validation supplies actual compatibility')
        path=HERE/(name+'.smt2')
        raw_query=path.read_bytes()
        assert path.read_text()==text, 'SMT query changed: '+name
        metadata['canonical_smt2_sha256']=hashlib.sha256(text.encode()).hexdigest()
        metadata['query_sha256']=hashlib.sha256(raw_query).hexdigest()
        metadata['serialized_line_endings']='CRLF' if b'\r\n' in raw_query else 'LF'
        assert not high_precision(query,x), 'Candidate node bound diagnostic failed'
        old=(HERE/(name+'.json')).read_bytes()
        metadata['metadata_revision_reason']=reason
        metadata['previous_metadata_sha256']=hashlib.sha256(old).hexdigest()
        (HERE/(name+'.json')).write_text(json.dumps(metadata,indent=2))
        rows.append(dict(query=name,query_sha256=metadata['query_sha256'],query_bytes_unchanged=True,
            all_candidate_nodes_in_bounds_replayed=True,source_hashes=metadata['source_hashes'],
            previous_metadata_sha256=metadata['previous_metadata_sha256']))
    out=dict(reason=reason,queries=rows,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        v2_v3_historical_metadata_unchanged=True)
    (HERE/'v4_metadata_revision.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(dict(queries_unchanged=len(rows),
        compiler_sha256=hashlib.sha256((HERE/'native_smt.py').read_bytes()).hexdigest())))
