"""Negative controls for resumed coverage and arithmetic replay comparison."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import json
from verify_cover import audit_events
from verify_chain import (HERE,IBEX,box,check_replay,replay_inputs,verify)
from verify_chain import same_checkpoint

results=[]
def reject(name,operation):
    try:operation()
    except (ValueError,KeyError,TypeError,OSError):results.append(name);return
    raise AssertionError('Accepted altered evidence: '+name)

prior=((-F(1),F(1)),)*18;target=((-F(1,1000),F(1,1000)),)*18
def raw(b):return [[float(a),float(c)] for a,c in b]
event=dict(id=31,input=raw(prior),rounds=1,empty=False,contracted=raw(prior),
           action='split',dimension=0,midpoint=0.,children=[126,127])
state=audit_events(prior,target,[event],initial_pending={31:prior},initial_next_id=126)
assert state['next_id']==128 and len(state['pending'])==2
bad=deepcopy(event);bad['children']=[2,3]
reject('reusing_retired_ids',lambda:audit_events(prior,target,[bad],initial_pending={31:prior},initial_next_id=126))
reject('omitted_initial_parent',lambda:audit_events(prior,target,[event],initial_pending={},initial_next_id=126))
bad=deepcopy(event);bad['input'][0][0]=-.5
reject('narrowed_resumed_parent',lambda:audit_events(prior,target,[bad],initial_pending={31:prior},initial_next_id=126))

run=json.loads((IBEX/'seed_onepoint_fine.json').read_text())
replay=json.loads((HERE/'seed_fine_arithmetic.json').read_text())
request_path=HERE/'seed_fine.replay.tsv';requested=replay_inputs(request_path)
events=[]
for (identity,rounds,original),out in zip(requested,run['result']['events']):
    events.append(dict(out,input=raw(original),rounds=rounds,
                       action='excluded' if out['empty'] else 'frontier'))
def check(value):check_replay(events,value,run,IBEX/'graph_1.tsv','3bcid_stateless','100',request_path.read_bytes())
check(replay)
for name,edit in [
    ('dropped_arithmetic_event',lambda x:x['result']['events'].pop()),
    ('shifted_arithmetic_endpoint',lambda x:x['result']['events'][0]['contracted'][0].__setitem__(0,-3.4)),
    ('forged_empty_result',lambda x:x['result']['events'][0].update(empty=True)),
    ('changed_graph',lambda x:x.update(graph_sha256='0'*64)),
    ('changed_input',lambda x:x.update(resume_sha256='0'*64)),
    ('changed_slices',lambda x:x['command'].__setitem__(9,'10')),
    ('changed_command_graph',lambda x:x['command'].__setitem__(1,str(HERE/'missing_graph.tsv'))),
    ('changed_command_request',lambda x:x['command'].__setitem__(7,str(HERE/'missing_request.tsv'))),
    ('changed_command_mode',lambda x:x['command'].__setitem__(2,'point')),
    ('changed_process_output',lambda x:x.update(stdout='{}')),
    ('changed_returncode',lambda x:x.update(returncode=1)),
    ('changed_completion',lambda x:x.update(status='timeout'))]:
    bad=deepcopy(replay);edit(bad);reject(name,lambda:check(bad))

fresh=verify(HERE/'spectral_seed.json',IBEX/'graph_1.tsv',IBEX/'seed_onepoint_fine.json',HERE/'seed_fine_arithmetic.json')
assert same_checkpoint(fresh,json.loads((HERE/'seed_fine_verified.json').read_text()))
report=dict(status='passed',controls=results,full_seed_and_stage_replayed=True,
            global_recovery_proved=False,trust_scope=fresh['trust_scope'])
(HERE/'chain_controls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
