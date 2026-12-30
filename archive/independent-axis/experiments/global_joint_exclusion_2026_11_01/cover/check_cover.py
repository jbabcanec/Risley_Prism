"""Coverage-loss and target-enlargement controls for the structural auditor."""
from copy import deepcopy
from fractions import Fraction as F
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from verify_cover import audit_events,load_prefix

HERE=Path(__file__).resolve().parent
prior=((-F(1),F(1)),)*18;target=((-F(1,1000),F(1,1000)),)*18
def raw(b):return [[float(a),float(c)] for a,c in b]
left=list(prior);left[0]=(-F(1),F(0));left=tuple(left)
right=list(prior);right[0]=(F(0),F(1));right=tuple(right)
events=[dict(id=1,input=raw(prior),rounds=1,empty=False,contracted=raw(prior),
             action='split',dimension=0,midpoint=0.,children=[2,3]),
        dict(id=2,input=raw(left),rounds=1,empty=True,action='excluded')]
final=dict(frontier=[dict(id=3,box=raw(right))],visited=2,excluded=1,accuracy_covered=0,
           splits=1,frontier_count=1,complete_cover=False)
assert audit_events(prior,target,events,final)['pending']=={3:right}
results=[]
def rejected(name,edit):
    e,f=deepcopy(events),deepcopy(final);edit(e,f)
    try:audit_events(prior,target,e,f)
    except (ValueError,KeyError,TypeError):results.append(name);return
    raise AssertionError('Accepted tampering: '+name)
rejected('dropped_survivor',lambda e,f:f.update(frontier=[]))
rejected('false_completion',lambda e,f:f.update(complete_cover=True))
rejected('shifted_parent',lambda e,f:e[0]['input'][0].__setitem__(0,-.9))
rejected('contracted_cell_enlarged',lambda e,f:e[0]['contracted'][0].__setitem__(1,1.1))
rejected('endpoint_split',lambda e,f:e[0].update(midpoint=1.))
rejected('nan_midpoint',lambda e,f:e[0].update(midpoint=float('nan')))
rejected('duplicate_child',lambda e,f:e[0].update(children=[2,2]))
rejected('wrong_child_domain',lambda e,f:e[1]['input'][0].__setitem__(1,.1))
rejected('invalid_target_acceptance',lambda e,f:e[0].update(action='accuracy_covered'))
rejected('duplicate_event',lambda e,f:e.append(deepcopy(e[1])))
rejected('wrong_frontier_domain',lambda e,f:f['frontier'][0]['box'][0].__setitem__(0,.1))
rejected('forged_event_count',lambda e,f:f.update(visited=3))
with TemporaryDirectory(dir=HERE) as work:
    path=Path(work)/'partial.jsonl'
    path.write_bytes((json.dumps(events[0])+'\n'+json.dumps(events[1])[:50]).encode())
    prefix,n=load_prefix(path)
    state=audit_events(prior,target,prefix)
    assert state['pending']=={2:left,3:right} and n==50
    results.append('truncated_event_preserves_entire_parent')
report=dict(status='passed',coverage_controls=results,
            optical_arithmetic_verified=False,
            interpretation='These controls test coverage bookkeeping, not contractor arithmetic.')
(HERE/'controls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
