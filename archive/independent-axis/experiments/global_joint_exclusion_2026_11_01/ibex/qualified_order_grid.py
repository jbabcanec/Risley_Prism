"""Replayed actual-record partial exclusion by complete qualified order grid.

All18 original native ranges remain the input domain. The retained set is
every zero bit of the explicit speed/sign cube, times the full original phase
and remaining native intervals. A partial exclusion never means recovery.
"""
from pair_order_grid import *
from record_order_gate import qualified_axes
from copy import deepcopy
import importlib,struct,subprocess
from native_direction_caps import digest,plain
DIAGNOSTIC=HERE/'pair_order/cube_1_100_qualified'
OUT=HERE/'pair_order/proved_1_100_qualified'
ORDER_PATH=HERE.parent/'algebra/record_order_certificate.json'
BINARY_SHA='94a725634a9887776805be514e6d87c63ae275ceed8dc66eeb78604a3317073c'
_VERIFIED={}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def wsl_path(path):
 value=str(path.resolve()).replace('\\','/')
 if len(value)>2 and value[1]==':':return '/mnt/'+value[0].lower()+value[2:]
 return value

def prepare(record):
 engine=sc.SignConeOracle(record)
 if hashlib.sha256(RECORD.read_bytes()).hexdigest()!=json.loads((DIAGNOSTIC/'input.json').read_text())['record_sha256']:
  raise ValueError('Diagnostic frozen record changed')
 if digest(record)!=digest(json.loads(RECORD.read_text())):raise ValueError('Actual record differs from this grid')
 if not ORDER_PATH.is_file():raise ValueError('Completed record-order certificate missing')
 order_certificate=json.loads(ORDER_PATH.read_text());axes=qualified_axes(order_certificate,len(record['positions']))
 step=F(1,100);pairs,_,third,checks,n=masks(record,step);M=2*n;W=(M+63)//64
 selected=[p for p,(k,l,axis,sign) in enumerate(pairs) if axis in axes and k in axes[axis] and l in axes[axis]]
 rows=[pairs[p] for p in selected]
 if [list(r) for r in rows]!=json.loads((DIAGNOSTIC/'pairs.json').read_text()):raise ValueError('Qualified pair row scope changed')
 raw=bytearray(struct.pack('<II',M,len(rows)))
 for p in selected:raw.extend((third[-1][p]|(third[1][p]<<n)).to_bytes(W*8,'little'))
 if raw!=(DIAGNOSTIC/'masks.bin').read_bytes():raise ValueError('Integer mask regeneration mismatch')
 binary=HERE/'binaries'/BINARY_SHA;build=json.loads(binary.with_suffix('.json').read_text())
 if sha(binary)!=BINARY_SHA or sha(binary.with_suffix('.cpp'))!=build['source_sha256']:
  raise ValueError('Archived integer executable/source changed')
 if sha(HERE/'pair_cube.cpp')!=build['source_sha256']:raise ValueError('Cube source differs from archived executable')
 input_meta=json.loads((DIAGNOSTIC/'input.json').read_text())
 for name,value in input_meta['source_sha256'].items():
  if sha(HERE/name)!=value:raise ValueError('Diagnostic input source changed')
 cube=DIAGNOSTIC/'cube.bin'
 with cube.open('rb') as f:header=f.read(8)
 if struct.unpack('<II',header)!=(M,len(rows)):raise ValueError('Grid computation omitted qualified rows')
 if cube.stat().st_size!=8+M*M*W*8:raise ValueError('Cube byte length changed')
 values=np.memmap(cube,dtype='<u8',mode='r',offset=8,shape=(M,M,W));count=0
 table=np.asarray([i.bit_count() for i in range(256)],dtype=np.uint8)
 for start in range(0,M,16):
  chunk=np.asarray(values[start:start+16]);
  if M%64 and np.any(chunk[:,:,-1]>>(M%64)):raise ValueError('Nonzero cube padding bits')
  count+=int(table[chunk.view(np.uint8)].sum(dtype=np.int64))
 sources=dict(order_certificate['source_hashes'])
 for path in (Path(__file__),HERE/'pair_order_grid.py',HERE/'pair_cube.cpp',HERE/'record_order_gate.py'):
  sources[str(path.relative_to(ROOT))]=sha(path)
 for name,value in sources.items():
  if sha(ROOT/name)!=value:raise ValueError('Required proof source changed')
 basis=dict(schema='actual_record_qualified_order_grid.v1',record_binding=digest(record),record_sha256=sha(RECORD),
  order_certificate_sha256=sha(ORDER_PATH),order_certificate_binding=digest(order_certificate),source_hashes=sources,
  speed_step='1/100',speed_bins_per_coordinate=n,speed_domain=['-7/2','7/2'],native_phase_intervals=[[-18,18]]*3,
  wedge_sign_branches=[list(s) for s in product((-1,1),repeat=3)],wedge_sign_intervals=[[-18,0],[0,18]],
  original_native_prior=plain(engine.prior),qualified_samples={str(axis):sorted(ports) for axis,ports in axes.items()},
  qualified_pair_rows=len(rows),pair_rows_sha256=sha(DIAGNOSTIC/'pairs.json'),input_masks_sha256=hashlib.sha256(raw).hexdigest(),
  cube_sha256=sha(cube),binary_sha256=BINARY_SHA,binary_build_sha256=sha(binary.with_suffix('.json')),
  excluded_grid_cells=count,remaining_grid_cells=M**3-count,total_grid_cells=M**3,
  excluded_original_prior_volume_fraction=plain(F(count,M**3)),
  all18_original_unknown_ranges=True,physical_order_preserved=True,all_phase_and_unlisted_native_ranges_full=True,
  closed_grid_and_sign_boundaries_covered=True,implicit_complement='Every zero cube bit is retained, including all original phase/other coordinates',
  complete_global_recovery=False,global_recovery_proved=False)
 return basis,order_certificate,bytes(raw),binary

def derive(record,*,backend_seconds=180):
 basis,certificate,raw,binary=prepare(record);key=digest(basis)
 # Normal module import intentionally shares the aggregate's private replay cache.
 order=importlib.import_module('record_order_certificate')
 if Path(order.__file__).resolve()!=(HERE.parent/'algebra/record_order_certificate.py').resolve():
  raise ValueError('Unexpected aggregate module')
 if order.verify(record,certificate) is not True:raise ValueError('Complete order theorem failed independent replay')
 # Even a cached grid requires current descendant tree/artifact bindings.
 # The authoritative verifier cheaply rechecks them before its own cache hit.
 if key in _VERIFIED:return deepcopy(_VERIFIED[key])
 OUT.mkdir(parents=True,exist_ok=True);input_path=OUT/'replay_masks.bin';output_path=OUT/'replay_scratch.bin'
 input_path.write_bytes(raw)
 command=['wsl','--distribution','Ubuntu','--',wsl_path(binary),wsl_path(input_path),wsl_path(output_path),str(backend_seconds)]
 started=time.perf_counter();process=subprocess.run(command,capture_output=True,text=True,timeout=backend_seconds+15)
 if process.returncode:raise ValueError('Integer replay process failed: '+process.stderr[-1000:])
 execution=json.loads(process.stdout)
 if execution.get('complete') is not True or execution.get('processed_pair_rows')!=basis['qualified_pair_rows']:
  raise ValueError('Integer replay left qualified rows unprocessed')
 if sha(output_path)!=basis['cube_sha256']:raise ValueError('Full integer cube replay mismatch')
 current=prepare(record)[0]
 if digest(current)!=key:raise ValueError('Proof inputs changed during complete replay')
 proof=dict(basis,status='CERTIFIED_PARTIAL_EXCLUSION',actual_record_order_theorem_replayed=True,
  every_integer_mask_regenerated=True,complete_integer_cube_replayed=True,
  no_unresolved_cell_discarded=True,proof_scope='Whole original18 prior minus the explicit retained complementary grid; not recovery')
 (OUT/'execution.json').write_text(json.dumps(dict(command=command,backend=execution,wall_seconds=time.perf_counter()-started,
  output_sha256=sha(output_path),basis_binding=key),indent=2)+'\n')
 _VERIFIED[key]=deepcopy(proof);return deepcopy(proof)

def verify(record,certificate,*,backend_seconds=180):
 try:
  basis,_,_,_=prepare(record)
  expected=dict(basis,status='CERTIFIED_PARTIAL_EXCLUSION',actual_record_order_theorem_replayed=True,
   every_integer_mask_regenerated=True,complete_integer_cube_replayed=True,
   no_unresolved_cell_discarded=True,proof_scope='Whole original18 prior minus the explicit retained complementary grid; not recovery')
  if digest(expected)!=digest(certificate):return False
  return digest(derive(record,backend_seconds=backend_seconds))==digest(certificate)
 except (ValueError,TypeError,KeyError,ArithmeticError,OSError,subprocess.SubprocessError):return False

def main():
 record=json.loads(RECORD.read_text());proof=derive(record);path=OUT/'certificate.json'
 if path.exists():raise FileExistsError(path)
 path.write_text(json.dumps(proof,indent=2)+'\n');assert verify(record,proof)
 rejected=[]
 for kind in ('remaining','scope','grid','source','recovery'):
  bad=deepcopy(proof)
  if kind=='remaining':bad['remaining_grid_cells']-=1
  elif kind=='scope':bad['all18_original_unknown_ranges']=False
  elif kind=='grid':bad['speed_step']='1/1000'
  elif kind=='source':bad['source_hashes']['fake']='0'*64
  else:bad['global_recovery_proved']=True
  if verify(record,bad):raise ValueError('Tampered grid proof accepted')
  rejected.append(kind)
 controls=dict(status='pass',tampering_rejected=rejected,certificate_sha256=sha(path),
  retained_cells=proof['remaining_grid_cells'],excluded_cells=proof['excluded_grid_cells'],global_recovery_proved=False)
 (OUT/'controls.json').write_text(json.dumps(controls,indent=2)+'\n');print(json.dumps(controls),flush=True)

if __name__=='__main__':main()
