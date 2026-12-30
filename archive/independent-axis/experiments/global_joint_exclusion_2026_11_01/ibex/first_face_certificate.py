"""Strict exact first-partial adapter for the record-order aggregate theorem.

An IBEX result/status is insufficient. The independent exact Python prover
must reconstruct the complete tree and close every terminal leaf. This module
does not infer other partials or unrestricted native monotonicity.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(HERE.parent/'spectral'),str(HERE.parent/'algebra')]
import first_face_exact_replay as exact
from native_direction_caps import digest,plain
CERTIFICATE_PATH=HERE/'first_face/certificate.json'

def completed(proof):
 return (proof.get('schema')=='exact_first_face_actual_X_order_replay.v1' and
  proof.get('status')=='COMPLETE_EXACT_FIRST_FACE_PROOF' and proof.get('complete') is True and
  type(proof.get('pending_cells')) is int and proof['pending_cells']==0 and
  type(proof.get('face_index')) is int and proof['face_index']==0 and
  proof.get('exact_arithmetic_replayed') is True and proof.get('first_face_comparison_partial_proved') is True and
  type(proof.get('leaf_count')) is int and proof['leaf_count']>0 and proof['leaf_count']==proof.get('terminal_leaves') and
  sum(proof.get('exact_counts',{}).values())==proof['leaf_count'] and
  proof.get('all_three_partials_proved') is False and proof.get('unrestricted_native_monotonicity_proved') is False)

def package(proof):
 if not completed(proof):raise ValueError('First-face exact cover is incomplete')
 sources=dict(proof['source_hashes']);sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 return dict(schema='strict_first_face_comparison_certificate.v1',complete=True,pending_cells=0,face_index=0,
  exact_certificate=deepcopy(proof),source_hashes=sources,
  actual_axis=0,qualified_samples=list(range(200)),scalar_kernel_axis_independent=True,
  scope='First scalar face partial under the exact proof comparison bounds; axis qualification requires the aggregate record theorem',
  all_three_partials_proved=False,global_recovery_proved=False)

def derive(record):
 proof=exact.derive(record)
 if not completed(proof) or exact.verify(record,proof) is not True:raise ValueError('Independent exact first-face replay failed')
 return package(proof)

def verify(record,certificate):
 try:
  proof=certificate['exact_certificate']
  # Reject scope/source/status tampering before any expensive leaf replay.
  if not completed(proof) or digest(package(proof))!=digest(certificate):return False
  for name,value in certificate['source_hashes'].items():
   if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:return False
  return exact.verify(record,proof) is True
 except (KeyError,ValueError,TypeError,ArithmeticError,OSError):return False

if __name__=='__main__':
 record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
 proof=derive(record)
 if CERTIFICATE_PATH.exists():raise FileExistsError(CERTIFICATE_PATH)
 CERTIFICATE_PATH.write_text(json.dumps(plain(proof),indent=2)+'\n')
 print(json.dumps(dict(path=str(CERTIFICATE_PATH),complete=proof['complete'],pending_cells=proof['pending_cells'],face_index=0)))
