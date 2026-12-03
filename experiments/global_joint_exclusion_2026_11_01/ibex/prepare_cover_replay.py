"""Prepare exact-binary64 replay input before the independent chain audit."""
from pathlib import Path
import argparse,json,hashlib,math
ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);ap.add_argument('request',type=Path)
a=ap.parse_args();run=json.loads(a.run.read_text());raw=a.run.with_suffix('.cover.jsonl').read_bytes()
assert run['status']=='completed' and run['result']['mode'] in ('cover','sweep') and raw.endswith(b'\n')
events=[json.loads(row) for row in raw.splitlines()]
assert len(events)==run['result']['visited']
rows=['RISLEY_IBEX_REPLAY_V1 '+str(len(events))]
rows += [' '.join([str(e['id']),str(e['rounds']),*[float(v).hex() for pair in e['input'] for v in pair]]) for e in events]
contents=('\n'.join(rows)+'\n').encode()
if a.request.exists() and a.request.read_bytes()!=contents:raise FileExistsError(a.request)
a.request.write_bytes(contents)
prior=[7]*3+[36]*6+[.5]*3+[150,13,50,50,10,10]
fraction=math.fsum(math.prod((hi-lo)/width for (lo,hi),width in zip(cell['box'],prior)) for cell in run['result']['frontier'])
changes=[sum(not e['empty'] and e['input'][j]!=e['contracted'][j] for e in events) for j in range(18)]
print(json.dumps(dict(events=len(events),request_sha256=hashlib.sha256(contents).hexdigest(),
    preliminary_floating_remaining_prior_volume=fraction,coordinate_changed_event_counts=changes,
    independent_chain_validation_pending=True,global_recovery_proved=False)))
