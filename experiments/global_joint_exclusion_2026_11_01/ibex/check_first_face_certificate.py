from amplitude_phase import *
from copy import deepcopy
import first_face_certificate as first
record=json.loads(RECORD.read_text());certificate=json.loads(first.CERTIFICATE_PATH.read_text())
assert first.digest(first.package(certificate['exact_certificate']))==first.digest(certificate)
rejected=[]
for kind in ('pending','nested_pending','scope','face','axis','source'):
 bad=deepcopy(certificate)
 if kind=='pending':bad['pending_cells']=1
 elif kind=='nested_pending':bad['exact_certificate']['pending_cells']=1
 elif kind=='scope':bad['all_three_partials_proved']=True
 elif kind=='face':bad['face_index']=1
 elif kind=='axis':bad['actual_axis']=1
 else:bad['source_hashes']['fake']='0'*64
 assert not first.verify(record,bad);rejected.append(kind)
original=deepcopy(certificate['exact_certificate']);packaged=first.package(original);packaged['exact_certificate']['chunks'].clear()
assert original==certificate['exact_certificate']
report=dict(status='pass',cheap_metadata_tampering_rejected=rejected,packaging_mutation_isolated=True,
 completed_child_artifact_sha256=sha(HERE.parent/'spectral/first_face_exact_certificate.json'),
 certificate_sha256=sha(first.CERTIFICATE_PATH),wrapper_sha256=sha(HERE/'first_face_certificate.py'),
 independent_full_replay_performed_by='spectral/first_face_exact_replay.py; wrapper canonical acceptance still invokes that verifier',
 global_recovery_proved=False)
save(HERE/'first_face/wrapper_controls.json',report);print(json.dumps(report),flush=True)
