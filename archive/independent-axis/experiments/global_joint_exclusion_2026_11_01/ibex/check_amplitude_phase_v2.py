from amplitude_phase import *
from amplitude_phase_v2 import Oracle
from check_sampled_sign_cones import decode
record=json.loads(RECORD.read_text());inventory=decode(json.loads(INVENTORY.read_text()));cell=inventory['groups'][0]['scope_cell']
engine=Oracle(record);_,query,report=engine.build(cell);expected=dict(engine.sources)
key=next(iter(report['source_hashes']));report['source_hashes'][key]='0'*64
assert engine.sources==expected
_,query2,report2=engine.build(cell);assert query2==query and report2['source_hashes']==expected
save(OUT/'v2_mutation_controls.json',dict(status='pass',direct_return_source_mutation_does_not_change_oracle=True,
 fresh_report_unmodified=True,query_bytes_identical=True,source_hashes=expected,cell=cell,global_recovery_proved=False))
print('Source mutation controls passed')
