"""Fail-closed bridge from replayed record-order theorem to pair clauses.

This module does not promote a diagnostic cube. It can authorize only rows
whose two actual observation ports are explicitly covered by the independently
replayed theorem in algebra/record_order_certificate.py. No caller boolean,
assumption flag, numerical derivative experiment, or status string substitutes
for that theorem replay.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,importlib.util,json
from amplitude_phase import ROOT,HERE,RECORD,F,sc,save
PROOF_MODULE=HERE.parent/'algebra/record_order_certificate.py'
_PROOF_MODULES={}

class ProofRefused(ValueError):pass

def qualified_axes(certificate,count):
 rows=certificate.get('axis_proofs')
 if not isinstance(rows,list) or not rows:raise ProofRefused('No explicit proved axes')
 out={}
 for proof in rows:
  partials=proof.get('face_partial_proofs')
  if proof.get('comparison_order_box_proved') is not True:raise ProofRefused('Comparison order-box proof incomplete')
  if not isinstance(partials,list) or len(partials)!=3:raise ProofRefused('Three completed face proofs required')
  faces=set()
  for partial in partials:
   face=partial.get('face_index')
   if type(face) is not int or face not in (0,1,2) or face in faces:raise ProofRefused('Invalid/duplicate face proof')
   if partial.get('complete') is not True or type(partial.get('pending_cells')) is not int or partial['pending_cells']!=0:
    raise ProofRefused('Unresolved derivative proof cells remain')
   faces.add(face)
  axis=proof.get('axis');samples=proof.get('qualified_samples')
  if type(axis) is not int or axis not in (0,1) or axis in out:raise ProofRefused('Invalid/duplicate proved axis')
  if not isinstance(samples,(list,tuple,range)) or not samples:raise ProofRefused('No explicit qualified samples')
  if any(type(k) is not int or not 0<=k<count for k in samples) or len(set(samples))!=len(samples):raise ProofRefused('Invalid qualified samples')
  out[axis]=frozenset(samples)
 return out

class OrderProofGate:
 def __init__(self,record,certificate):
  self.record=deepcopy(record);self.certificate=deepcopy(certificate)
  self.sign_engine=sc.SignConeOracle(self.record) # Original18 prior/model/clock contract.
  if not isinstance(certificate,dict):raise ProofRefused('Actual theorem certificate required')
  if not PROOF_MODULE.is_file():raise ProofRefused('Record-order theorem module is missing')
  self.proof_hash=hashlib.sha256(PROOF_MODULE.read_bytes()).hexdigest()
  module_key=(str(PROOF_MODULE.resolve()),self.proof_hash)
  if module_key not in _PROOF_MODULES:
   spec=importlib.util.spec_from_file_location('_validated_record_order_theorem_'+self.proof_hash,PROOF_MODULE)
   module=importlib.util.module_from_spec(spec)
   spec.loader.exec_module(module)
   _PROOF_MODULES[module_key]=module
  module=_PROOF_MODULES[module_key]
  try:
   if not callable(getattr(module,'derive',None)) or not callable(getattr(module,'verify',None)):
    raise ProofRefused('Theorem replay API missing')
   if module.verify(self.record,self.certificate) is not True:raise ProofRefused('Record-order theorem replay failed')
  except ProofRefused:raise
  except Exception as exc:raise ProofRefused('Record-order theorem replay raised '+type(exc).__name__) from exc
  if hashlib.sha256(PROOF_MODULE.read_bytes()).hexdigest()!=self.proof_hash:raise ProofRefused('Theorem module changed during replay')
  sources=self.certificate.get('source_hashes')
  if not isinstance(sources,dict) or not sources:raise ProofRefused('Theorem source bindings missing')
  self.source_hashes=dict(sources)
  self.axes=qualified_axes(self.certificate,len(self.record['positions']))
  self.y=tuple(tuple(map(F,row)) for row in self.record['positions']);self.eta=F(self.record['eta'])
 def authorize_rows(self,rows):
  if not PROOF_MODULE.is_file() or hashlib.sha256(PROOF_MODULE.read_bytes()).hexdigest()!=self.proof_hash:
   raise ProofRefused('Theorem source changed after replay')
  for name,value in self.source_hashes.items():
   path=ROOT/name
   if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=value:
    raise ProofRefused('A theorem dependency changed after replay')
  checked=[]
  for row in rows:
   if not isinstance(row,(tuple,list)) or len(row)!=4 or any(type(v) is not int for v in row):raise ProofRefused('Malformed pair row')
   k,l,axis,sign=row
   if axis not in self.axes or k not in self.axes[axis] or l not in self.axes[axis]:raise ProofRefused('Pair port outside theorem scope')
   if not 0<=l<k<len(self.y) or sign not in (-1,1):raise ProofRefused('Pair order/sign invalid')
   if sign*(self.y[k][axis]-self.y[l][axis])<=2*self.eta:raise ProofRefused('Observed separation does not exceed twice allowance')
   checked.append(tuple(row))
  return dict(status='PAIR_CLAUSES_AUTHORIZED',rows=checked,axis_scope={axis:sorted(samples) for axis,samples in self.axes.items()},
   theorem_module_sha256=self.proof_hash,theorem_certificate=deepcopy(self.certificate),
   wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
   diagnostic_cube_promoted=False,global_recovery_proved=False)

def authorize(record,certificate,rows):
 try:return OrderProofGate(record,certificate).authorize_rows(rows)
 except ProofRefused as exc:return dict(status='REFUSED',reason=str(exc),diagnostic_cube_promoted=False,global_recovery_proved=False)

if __name__=='__main__':
 record=json.loads(RECORD.read_text());report=authorize(record,None,[(1,0,0,1)])
 assert report['status']=='REFUSED'
 bad=[{},dict(axis_proofs=[]),dict(axis_proofs=[dict(axis=0,qualified_samples=[0,0])]),
      dict(axis_proofs=[dict(axis=True,qualified_samples=[0])]),dict(axis_proofs=[dict(axis=0,qualified_samples=[200])])]
 rejected=0
 for cert in bad:
  try:qualified_axes(cert,200)
  except ProofRefused:rejected+=1
 assert rejected==len(bad)
 save(HERE/'pair_order/proof_gate_controls.json',dict(missing_certificate_refused=report,invalid_scope_controls=rejected,
  caller_boolean_or_assumption_flag_supported=False,proof_module_present=PROOF_MODULE.is_file(),
  wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False))
 print(json.dumps(report))
