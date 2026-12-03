"""A necessary observation subset of the exact shared-power optical graph.

Dropping observations is permitted only for exclusion: a full-record
compatible point satisfies this subset. It cannot establish compatibility.
Selection uses sample indices and observed extrema, never native truth.
"""
from pathlib import Path
import json,hashlib,argparse
import shared_power_native_graph as full
HERE=full.HERE;ROOT=full.ROOT;sha=full.sha


def selected_indices(record):
    count=len(record['positions'])
    indices={round(j*(count-1)/31) for j in range(32)}|{0,1,2,count-1}
    for axis in (0,1):
        indices.add(min(range(count),key=lambda k:record['positions'][k][axis]))
        indices.add(max(range(count),key=lambda k:record['positions'][k][axis]))
    return tuple(sorted(indices))


def build(record,candidate):
    query=full.build(record,candidate,selected_indices(record))
    query['foundations']['source_hashes'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    return query


def canonical():
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text());candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    query=build(record,candidate);text=full.base.render(query)
    metadata=dict(schema='risley.shared_screen_power_observation_subset.v1',record_sha256=sha(discovery/'record.json'),candidate_sha256=sha(discovery/'candidate.json'),
        graph_sha256=hashlib.sha256(text.encode()).hexdigest(),source_hashes=query['foundations']['source_hashes'],indices=query['indices'],
        nodes=len(query['definitions']),foundations=query['foundations'],stage_bindings=query['stage_bindings'],rotor_bindings=query['rotor_bindings'],
        shared_power_identities=query['shared_power_identities'],shared_power_bindings=query['shared_power_bindings'],
        original_physical_unknowns=18,original_native_prior_preserved=True,exact_native_target='1/1000',candidate_only_in_target_header=True,
        original_optical_equations_retained_at_selected_samples=True,subset_only_supports_necessary_exclusion=True,
        all_added_relations_exact_necessary_identities=True,generating_truth_read=False,global_recovery_proved=False)
    return text,full.plain(metadata)


def verify(path):
    try:
        text,metadata=canonical()
        return path.read_bytes()==text.encode() and json.loads(path.with_suffix('.json').read_text())==metadata
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() or a.output.with_suffix('.json').exists():raise FileExistsError(a.output)
    text,metadata=canonical();a.output.parent.mkdir(exist_ok=True)
    a.output.write_text(text,encoding='utf8',newline='\n');a.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(dict(indices=metadata['indices'],nodes=metadata['nodes'],graph_sha256=metadata['graph_sha256'])),flush=True)
