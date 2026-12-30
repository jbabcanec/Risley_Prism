"""Conditional order/sign-cone overlap; complete original sign branches retained."""
from pair_order_grid import *
from check_sampled_sign_cones import decode
import struct
ap=argparse.ArgumentParser();ap.add_argument('--folder',required=True);a=ap.parse_args();out=HERE/'pair_order'/a.folder
meta=json.loads((out/'input.json').read_text());step=decode(meta['step']);n=meta['bins'];M=2*n;W=(M+63)//64
raw=(out/'cube.bin').read_bytes();assert struct.unpack('<II',raw[:8])[0]==M
base=np.frombuffer(raw[8:],dtype='<u8').reshape(M,M,W)
record=json.loads(RECORD.read_text());engine=sc.SignConeOracle(record)
tables=[sc.factor_masks((F(-7,2)+i*step,F(-7,2)+(i+1)*step),(F(-18),F(18)),engine.count) for i in range(n)]
third={(axis,sign):[0]*engine.count for axis in (0,1) for sign in (-1,1)}
for i,t in enumerate(tables):
 for key,mask in t.items():
  while mask:
   bit=mask&-mask;third[key][bit.bit_length()-1]|=1<<i;mask-=bit
start=time.perf_counter();reports=[];total=cone_total=0
for beams in product((-1,1),repeat=2):
 cone=np.zeros_like(base);rows=[]
 for axis in (0,1):
  trigger=engine.trigger[axis,beams[axis]]
  while trigger:
   bit=trigger&-trigger;k=bit.bit_length()-1;trigger-=bit
   mask=third[axis,-beams[axis]][k]|(third[axis,beams[axis]][k]<<n)
   ids=[];temp=mask
   while temp:bit=temp&-temp;ids.append(bit.bit_length()-1);temp-=bit
   words=np.frombuffer(mask.to_bytes(W*8,'little'),dtype='<u8')
   cone[np.ix_(ids,ids,range(W))]|=words
   rows.append((axis,k))
 only=union=0
 for i in range(0,M,8):
  c=cone[i:i+8];b=base[i:i+8]
  only+=int(np.unpackbits(c.view(np.uint8),axis=2,bitorder='little')[:,:,:M].sum(dtype=np.int64))
  union+=int(np.unpackbits((c|b).view(np.uint8),axis=2,bitorder='little')[:,:,:M].sum(dtype=np.int64))
 total+=union;cone_total+=only;reports.append(dict(beam_signs=beams,cone_excluded=only,combined_conditional_excluded=union,trigger_rows=len(rows)))
reference=HERE.parent/'spectral'/f'speed_sign_grid_0p{str(float(step)).split(".")[1]}.json'
reference_count=None
if reference.exists():
 r=decode(json.loads(reference.read_text()));reference_count=r.get('excluded_grid_sign_cells')
 if reference_count is not None:assert reference_count==cone_total
save(out/'sign_overlap.json',dict(status='conditional_diagnostic',assumption='UNPROVED_FACE_MONOTONICITY',
 monotonicity_proved=False,exclusion_certificate_allowed=False,step=step,bins=n,branches=reports,
 conditional_excluded_triples=total,all_grid_sign_triples=4*M**3,conditional_excluded_fraction=F(total,4*M**3),
 sign_only_excluded_triples=cone_total,sign_only_fraction=F(cone_total,4*M**3),sign_reference_count=reference_count,
 cube_sha256=hashlib.sha256(raw).hexdigest(),record_sha256=hashlib.sha256(RECORD.read_bytes()).hexdigest(),
 sign_certificate=engine.certificate,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 seconds=time.perf_counter()-start,global_recovery_proved=False,no_actual_frontier_cells_removed=True))
print(json.dumps(dict(total=total,denominator=4*M**3,fraction=float(F(total,4*M**3)),cone_fraction=float(F(cone_total,4*M**3)),seconds=time.perf_counter()-start)),flush=True)
