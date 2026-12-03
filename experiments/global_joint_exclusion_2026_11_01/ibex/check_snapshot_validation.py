"""Execution-backed snapshot tamper control, including agreeing forged files."""
from snapshot_validation import *
import copy,math

def main():
 folder=HERE/'linear_relaxation';graph=folder/'graph_12_portcaps.tsv';snapshot=folder/'snapshots_hex.json';replayed=folder/'snapshots_replayed.json'
 requests=folder/'requests.tsv';selection=folder/'selection.json'
 baseline=validate(graph,snapshot,replayed,requests,selection)
 save(folder/'live_snapshot_validation.json',baseline)
 forged=json.loads(snapshot.read_text());peer=json.loads(replayed.read_text())
 event=forged['result']['events'][0]
 for j,p in enumerate(event['node_bounds_hex'][18:],18):
  lo,hi=map(float.fromhex,p)
  raised=math.nextafter(lo,math.inf)
  if math.isfinite(raised) and raised<hi:break
 else:raise AssertionError('No suitable test helper')
 for report in (forged,peer):
  report['result']['events'][0]['node_bounds_hex'][j][0]=raised.hex()
  report['result']['events'][0]['node_bounds'][j][0]=raised
 with tempfile.TemporaryDirectory(prefix='forged_lp_',dir=folder) as directory:
  a=Path(directory)/'a.json';b=Path(directory)/'b.json'
  a.write_text(json.dumps(forged));b.write_text(json.dumps(peer))
  try:validate(graph,a,b,requests,selection)
  except ValueError as error:
   assert 'Actual full-helper execution differs' in str(error);reason=str(error)
  else:raise AssertionError('Two agreeing forged helper snapshots accepted')
 save(folder/'snapshot_controls.json',dict(complete_live_replay=True,joint_same_helper_tamper_rejected=True,
  tampered_helper=j,rejection_reason=reason,validation_sha256=sha(folder/'live_snapshot_validation.json'),
  validator_sha256=sha(HERE/'snapshot_validation.py'),control_source_sha256=sha(Path(__file__)),global_recovery_proved=False))
 print('Live original helper replay passed; agreeing forged snapshots rejected.',flush=True)

if __name__=='__main__':main()
