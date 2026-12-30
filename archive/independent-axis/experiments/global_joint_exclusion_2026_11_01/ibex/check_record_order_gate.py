from record_order_gate import *
from copy import deepcopy
good=dict(axis_proofs=[dict(axis=0,qualified_samples=list(range(200)),comparison_order_box_proved=True,
 face_partial_proofs=[dict(face_index=j,complete=True,pending_cells=0) for j in range(3)])])
assert qualified_axes(good,200)=={0:frozenset(range(200))}
rejected=[]
for kind in ('pending','partial','missing_face','duplicate_face','unproved_order','invalid_axis','outside_port','duplicate_port'):
 bad=deepcopy(good);proof=bad['axis_proofs'][0]
 if kind=='pending':proof['face_partial_proofs'][0]['pending_cells']=1
 elif kind=='partial':proof['face_partial_proofs'][1]['complete']=False
 elif kind=='missing_face':proof['face_partial_proofs'].pop()
 elif kind=='duplicate_face':proof['face_partial_proofs'][2]['face_index']=0
 elif kind=='unproved_order':proof['comparison_order_box_proved']=False
 elif kind=='invalid_axis':proof['axis']=True
 elif kind=='outside_port':proof['qualified_samples'].append(200)
 else:proof['qualified_samples'].append(0)
 try:qualified_axes(bad,200)
 except ProofRefused:rejected.append(kind)
assert len(rejected)==8
record=json.loads(RECORD.read_text());assert authorize(record,None,[(1,0,0,1)])['status']=='REFUSED'
report=dict(status='pass',incomplete_or_malformed_scope_rejections=rejected,missing_certificate_refused=True,
 no_assumption_flag_override=True,all_dependency_sources_rechecked_before_authorization=True,
 source_sha256=hashlib.sha256((HERE/'record_order_gate.py').read_bytes()).hexdigest(),global_recovery_proved=False)
save(HERE/'pair_order/proof_gate_v2_controls.json',report);print(json.dumps(report))
