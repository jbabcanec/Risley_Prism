"""Exact full-phase rotor magnitude necessities on ordered native speed cells.

The elementary kernel is conditional on three nonnegative optical partial
caps. Only certify_exclusion may promote a contradiction, and it always
replays the fixed composed directed_output_magnitude theorem. Missing or
incomplete optical proofs are refused; callers cannot enable a bypass.

For ideal time k/20 and native phase ay, let
 A=(k+l)*N/40+ay/360 and B=(k-l)*N/40.
Then cos(theta_k)-cos(theta_l)=-2*sin(2*pi*A)*sin(2*pi*B), and the
sine difference is 2*cos(2*pi*A)*sin(2*pi*B). Interval products relax
the shared N dependency outward. Native |sin(ax)|<=sin(18 degrees).
All phase endpoints and quarter-turn extrema are included exactly.
"""
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib,sys,os

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(ROOT),str(HERE.parent/'spectral')]
import fourier_cell as fc
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.exact_prior import export_prior

def sources():
 paths=(Path(__file__),HERE.parent/'spectral/fourier_cell.py',ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/exact_prior.py')
 return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def rational(value):
 if isinstance(value,bool) or not isinstance(value,(int,float,F)):raise ValueError('Finite scalar or exact rational required')
 return F(value)

def pair(value):
 result=tuple(map(rational,value))
 if len(result)!=2 or result[0]>result[1]:raise ValueError('Ordered interval pair required')
 return result

def interval_product(a,b):
 endpoints=tuple(x*y for x in a for y in b)
 return min(endpoints),max(endpoints)

def scale(interval,value):
 a,b=(rational(value)*v for v in interval)
 return min(a,b),max(a,b)

def has_extremum(lo,hi,offset):
 # Exists integer n with lo<=n+offset<=hi, including both endpoints.
 return (lo-offset).__ceil__()<=(hi-offset).__floor__()

class TrigRanges:
 def __init__(self,bits=96):
  if type(bits) is not int or not 64<=bits<=512:raise ValueError('Precision must be64..512 bits')
  self.bits=bits;self.ctx=DyadicContext(bits)
 @lru_cache(maxsize=131072)
 def point(self,turns):
  turns=rational(turns)%1
  exact={F(0):F(0),F(1,4):F(1),F(1,2):F(0),F(3,4):F(-1)}
  if turns in exact:return exact[turns],exact[turns]
  v=self.ctx.sincos_turns(turns)[0]
  return v.lower,v.upper
 @lru_cache(maxsize=262144)
 def sine(self,lo,hi):
  lo,hi=pair((lo,hi))
  if hi-lo>=1:return F(-1),F(1)
  # Period reduction is rational and preserves the original closed width.
  shift=lo.__floor__();lo-=shift;hi-=shift
  left,right=self.point(lo%1),self.point(hi%1)
  lower=min(left[0],right[0]);upper=max(left[1],right[1])
  if has_extremum(lo,hi,F(1,4)):upper=F(1)
  if has_extremum(lo,hi,F(3,4)):lower=F(-1)
  return max(F(-1),lower),min(F(1),upper)
 def cosine(self,lo,hi):return self.sine(rational(lo)+F(1,4),rational(hi)+F(1,4))
 @lru_cache(maxsize=262144)
 def difference(self,speed,k,l,axis):
  speed=pair(speed)
  if type(k) is not int or type(l) is not int or min(k,l)<0 or type(axis) is not int or axis not in (0,1):raise ValueError('Invalid sample/axis')
  A=scale(speed,F(k+l,40));A=(A[0]-F(1,20),A[1]+F(1,20))
  B=scale(speed,F(k-l,40));sB=self.sine(*B)
  a=self.sine(*A) if axis==0 else self.cosine(*A)
  difference=scale(interval_product(a,sB),-2 if axis==0 else 2)
  return A,B,a,sB,difference

class Kernel:
 def __init__(self,record,*,bits=96):
  self.record=deepcopy(record);self.y,self.eta=fc.record_contract(self.record)
  self.prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in export_prior()['coordinates'])
  if tuple(zip(map(rational,record.get('prior_lower',())),map(rational,record.get('prior_upper',()))))!=self.prior:
   raise ValueError('Declared original18 prior changed')
  self.record_binding=fc.digest(dict(y=self.y,eta=self.eta,prior=self.prior,model='independent_axis',clock='ideal_k_over_20'))
  self.trig=TrigRanges(bits);self.bits=bits
  self.wedge_sine_upper=self.trig.point(F(1,20))[1]
  self.source_hashes=sources()
 def check_sources(self):
  if sources()!=self.source_hashes:raise ValueError('Changed magnitude-kernel sources')
 def cell(self,speeds,wedges):
  speeds=tuple(pair(v) for v in speeds);wedges=tuple(wedges)
  if len(speeds)!=3 or len(wedges)!=3:raise ValueError('Three native speed intervals and wedge signs required')
  if any(type(v) is not int or v not in (-1,1) for v in wedges):raise ValueError('Wedge signs must be±1')
  if any(not self.prior[j][0]<=lo<=hi<=self.prior[j][1] for j,(lo,hi) in enumerate(speeds)):raise ValueError('Speed cell leaves original prior')
  return speeds,wedges
 def rows(self,pairs=None):
  if pairs is None:
   for axis in (0,1):
    for k in range(len(self.y)):
     for l in range(k):yield axis,k,l
  else:
   for item in pairs:
    if len(item)!=3:raise ValueError('Each row is(axis,k,l)')
    axis,k,l=item
    if type(axis) is not int or axis not in (0,1) or type(k) is not int or type(l) is not int or not 0<=k<len(self.y) or not 0<=l<len(self.y):
     raise ValueError('Invalid observation row')
    yield axis,k,l
 def evaluate(self,speeds,wedges,caps,*,pairs=None):
  self.check_sources();speeds,wedges=self.cell(speeds,wedges);caps=tuple(map(rational,caps))
  if len(caps)!=3 or any(v<0 for v in caps):raise ValueError('Three nonnegative exact optical partial caps required')
  witness=None;count=0
  for axis,k,l in self.rows(pairs):
   count+=1;delta=self.y[k][axis]-self.y[l][axis];sign=1 if delta>=0 else -1
   observed=sign*delta-2*self.eta
   if observed<=0:continue
   factors=[dict(zip(('A_turn_interval','B_turn_interval','first_factor','second_factor','rotor_difference'),self.trig.difference(speeds[j],k,l,axis))) for j in range(3)]
   faces=tuple(self.wedge_sine_upper*max(F(0),scale(row['rotor_difference'],sign*wedges[j])[1]) for j,row in enumerate(factors))
   upper=sum((cap*face for cap,face in zip(caps,faces)),F(0))
   if observed>upper:
    witness=dict(axis=axis,k=k,l=l,observed_sign=sign,observed_difference_lower=observed,
     positive_face_difference_uppers=faces,weighted_optical_upper=upper,strict_gap=observed-upper,factor_enclosures=factors)
    break
  return dict(schema='conditional_directed_rotor_magnitude.v1',
   status='CONDITIONAL_CONTRADICTION' if witness else 'RETAINED',
   conditional_on_optical_partial_caps=True,actual_exclusion_proved=False,
   speed_intervals=speeds,wedge_signs=wedges,partial_caps=caps,
   native_phase_intervals=((F(-18),F(18)),)*3,wedge_sine_upper=self.wedge_sine_upper,
   all_other_native_priors_full=True,physical_order_preserved=True,unknown_native_parameters=18,
   record_binding=self.record_binding,bits=self.bits,source_hashes=dict(self.source_hashes),
   evaluated_pair_count=count,witness=witness,candidate_or_generator_read=False,global_recovery_proved=False)
 def verify_conditional(self,speeds,wedges,caps,report,*,pairs=None):
  try:return fc.digest(self.evaluate(speeds,wedges,caps,pairs=pairs))==fc.digest(report)
  except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False

def certify_exclusion(record,speeds,wedges,partial_certificates,theorem_certificate,*,pairs=None,bits=96):
 """Actual exclusion requires the fixed authoritative composed optical proof."""
 try:import directed_output_magnitude as gate
 except ImportError as error:raise ValueError('REFUSED: composed directed optical proof is unavailable') from error
 expected=(HERE/'directed_output_magnitude.py').resolve()
 if Path(gate.__file__).resolve()!=expected:raise ValueError('REFUSED: unexpected optical proof module')
 if not gate.verify(record,partial_certificates,theorem_certificate):raise ValueError('REFUSED: incomplete or changed optical partial proofs')
 if theorem_certificate.get('necessary_directed_magnitude_proved') is not True:raise ValueError('REFUSED: magnitude implication is not proved')
 caps=tuple(F(v) for v in theorem_certificate['partial_caps'])
 if len(caps)!=3 or any(v<0 for v in caps):raise ValueError('REFUSED: invalid proved optical caps')
 qualified={}
 for row in theorem_certificate['qualified_samples_by_axis']:
  axis=row['axis']
  if axis not in (0,1) or axis in qualified:raise ValueError('REFUSED: invalid optical qualification')
  qualified[axis]=set(row['qualified_samples'])
 kernel=Kernel(record,bits=bits)
 selected=list(kernel.rows(pairs))
 if pairs is not None and any(k not in qualified.get(axis,set()) or l not in qualified.get(axis,set()) for axis,k,l in selected):
  raise ValueError('REFUSED: observation endpoints lack optical qualification')
 selected=[row for row in selected if row[1] in qualified.get(row[0],set()) and row[2] in qualified.get(row[0],set())]
 conditional=kernel.evaluate(speeds,wedges,caps,pairs=selected)
 # Recheck source-bound descendant proofs after potentially expensive checking.
 if not gate.verify(record,partial_certificates,theorem_certificate):raise ValueError('REFUSED: optical proof changed during checking')
 proved=conditional['status']=='CONDITIONAL_CONTRADICTION'
 return dict(schema='proved_directed_rotor_magnitude_cell.v1',status='EXCLUDED' if proved else 'RETAINED',
  actual_exclusion_proved=proved,conditional_kernel_report=conditional,
  composed_optical_certificate_binding=fc.digest(theorem_certificate),
  composed_gate_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
  selected_rows_binding=fc.digest(selected),all_unselected_cells_retained=True,
  global_recovery_proved=False)

def verify_exclusion(record,speeds,wedges,partial_certificates,theorem_certificate,report,*,pairs=None,bits=96):
 try:
  fresh=certify_exclusion(record,speeds,wedges,partial_certificates,theorem_certificate,pairs=pairs,bits=bits)
  return fresh['actual_exclusion_proved'] and fc.digest(fresh)==fc.digest(report)
 except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False

def certify_batch(record,cells,partial_certificates,theorem_certificate,*,pairs=None,bits=96):
 """Two authoritative theorem checks for an entire explicitly retained batch.

 Each cell has id, speed_intervals, wedge_signs and optionally pairs. An
 unsuccessful chosen witness retains the whole cell; it never establishes
 compatibility. Cells omitted from this batch remain entirely untouched.
 """
 try:import directed_output_magnitude as gate
 except ImportError as error:raise ValueError('REFUSED: composed directed optical proof is unavailable') from error
 expected=(HERE/'directed_output_magnitude.py').resolve()
 if Path(gate.__file__).resolve()!=expected:raise ValueError('REFUSED: unexpected optical proof module')
 record=deepcopy(record);partial_certificates=deepcopy(partial_certificates);theorem_certificate=deepcopy(theorem_certificate)
 if not gate.verify(record,partial_certificates,theorem_certificate):raise ValueError('REFUSED: incomplete or changed optical partial proofs')
 if theorem_certificate.get('necessary_directed_magnitude_proved') is not True:raise ValueError('REFUSED: magnitude implication is not proved')
 caps=tuple(F(v) for v in theorem_certificate['partial_caps'])
 if len(caps)!=3 or any(v<0 for v in caps):raise ValueError('REFUSED: invalid proved optical caps')
 qualified={}
 for row in theorem_certificate['qualified_samples_by_axis']:
  axis=row['axis']
  if type(axis) is not int or axis not in (0,1) or axis in qualified:raise ValueError('REFUSED: invalid optical qualification')
  qualified[axis]=set(row['qualified_samples'])
 kernel=Kernel(record,bits=bits);canonical=[];results=[];identities=set()
 common=list(kernel.rows(pairs))
 for cell in cells:
  identity=cell['id']
  if type(identity) is not int or identity<0 or identity in identities:raise ValueError('Unique nonnegative cell IDs required')
  identities.add(identity);speed,wedges=kernel.cell(cell['speed_intervals'],cell['wedge_signs'])
  custom=cell.get('pairs',pairs);rows=list(kernel.rows(custom)) if 'pairs' in cell else common
  if custom is not None and any(k not in qualified.get(axis,set()) or l not in qualified.get(axis,set()) for axis,k,l in rows):
   raise ValueError('REFUSED: observation endpoints lack optical qualification')
  rows=[row for row in rows if row[1] in qualified.get(row[0],set()) and row[2] in qualified.get(row[0],set())]
  canonical.append(dict(id=identity,speed_intervals=speed,wedge_signs=wedges,selected_rows=rows))
  conditional=kernel.evaluate(speed,wedges,caps,pairs=rows)
  results.append(dict(id=identity,status='EXCLUDED' if conditional['status']=='CONDITIONAL_CONTRADICTION' else 'RETAINED',conditional_kernel_report=conditional))
 if not gate.verify(record,partial_certificates,theorem_certificate):raise ValueError('REFUSED: optical proof changed during batch')
 kernel.check_sources()
 excluded=[r['id'] for r in results if r['status']=='EXCLUDED'];retained=[r['id'] for r in results if r['status']=='RETAINED']
 return dict(schema='proved_directed_rotor_magnitude_batch.v1',record_binding=kernel.record_binding,
  composed_optical_certificate_binding=fc.digest(theorem_certificate),composed_gate_sha256=hashlib.sha256(expected.read_bytes()).hexdigest(),
  input_cells_binding=fc.digest(canonical),input_cells=canonical,results=results,
  cell_count=len(results),excluded_ids=excluded,retained_ids=retained,
  exact_excluded_count=len(excluded),explicit_retained_count=len(retained),
  actual_exclusions_proved=True,all_unselected_cells_retained=True,
  retained_cells_are_not_compatibility_witnesses=True,source_hashes=sources(),global_recovery_proved=False)

def verify_batch(record,cells,partial_certificates,theorem_certificate,report,*,pairs=None,bits=96):
 try:return fc.digest(certify_batch(record,cells,partial_certificates,theorem_certificate,pairs=pairs,bits=bits))==fc.digest(report)
 except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False
