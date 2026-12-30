"""Warm-cache binding controls; immutable proof artifacts are not modified.

The already emitted aggregate is a cache fixture. This checks invalidation,
not a substitute for the full arithmetic replay performed by its producer.
"""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import json
import record_order_certificate as order


def main():
    record=json.loads((order.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    path=order.HERE/'record_order_certificate.json';proof=json.loads(path.read_text())
    expected,_=order.prepare(record)
    if order.digest(expected)!=order.digest(proof):raise ValueError('Aggregate fixture changed')
    key=order.digest(expected);old=deepcopy(order._VERIFIED)
    order._VERIFIED[key]=deepcopy(proof)
    original=order.sha;rejected=[]
    paths=[p for p in proof['artifact_hashes'] if p.endswith('weighted_60s.jsonl') or
        p.endswith('second_face_x_weighted_checkpoint_01.json') or p.replace('\\','/').endswith('/discovery/record.json')]
    paths.extend(p for p in proof['artifact_hashes'] if '/ibex/binaries/' in p.replace('\\','/'))
    if len(paths)!=4:raise ValueError('Expected tree, checkpoint, record and binary controls')
    try:
        if not order.verify(record,proof):raise AssertionError('Valid warm-cache fixture refused')
        for relative in paths:
            target=(order.ROOT/relative).resolve()
            def changed(candidate):return '0'*64 if Path(candidate).resolve()==target else original(candidate)
            with patch.object(order,'sha',changed):
                if order.verify(record,proof):raise AssertionError('Changed descendant accepted from cache')
            rejected.append(relative)
        returned=order.derive(record);returned['axis_proofs'].clear()
        if not order.verify(record,proof):raise AssertionError('Returned data poisoned the cache')
    finally:
        order._VERIFIED.clear();order._VERIFIED.update(old)
    result=dict(status='pass',aggregate_certificate_sha256=original(path),
        mocked_descendant_hash_changes_rejected=rejected,returned_dictionary_mutation_rejected=True,
        proof_artifacts_mutated=False,arithmetic_replayed_in_this_control_process=False,
        scope='Cache-binding controls using the independently emitted completed aggregate as a fixture')
    (order.HERE/'record_order_cache_controls.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
