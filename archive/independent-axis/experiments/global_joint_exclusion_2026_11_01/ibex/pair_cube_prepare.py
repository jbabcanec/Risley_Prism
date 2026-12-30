"""Prepare/replay conditional exact pair-order cube diagnostics, no proof promotion."""
from pair_order_grid import *
import struct

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--step',default='.05');ap.add_argument('--axis',choices=('x','y','both'),default='both');ap.add_argument('--read',action='store_true');a=ap.parse_args()
 step=F(a.step);out=HERE/'pair_order'/f'cube_{step.numerator}_{step.denominator}_{a.axis}';out.mkdir(exist_ok=True,parents=True)
 if not a.read:
  start=time.perf_counter();record=json.loads(RECORD.read_text());sc.SignConeOracle(record)
  rows,rb,third,checks,n=masks(record,step);M=2*n;W=(M+63)//64
  selected=[p for p,r in enumerate(rows) if a.axis=='both' or r[2]==(0 if a.axis=='x' else 1)]
  raw=bytearray(struct.pack('<II',M,len(selected)))
  for p in selected:raw.extend((third[-1][p]|(third[1][p]<<n)).to_bytes(W*8,'little'))
  path=out/'masks.bin';path.write_bytes(raw)
  report=dict(step=step,bins=n,axis=a.axis,pair_rows=len(selected),scalar_exact_controls=checks,mask_seconds=time.perf_counter()-start,
    assumption='UNPROVED_FACE_MONOTONICITY',monotonicity_proved=False,exclusion_certificate_allowed=False,
    phases=[-18,18],ordered_prisms_preserved=True,candidate_or_generator_read=False,
    input_sha256=hashlib.sha256(raw).hexdigest(),record_sha256=hashlib.sha256(RECORD.read_bytes()).hexdigest(),
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'pair_order_grid.py',HERE/'pair_cube.cpp')})
  save(out/'input.json',report);save(out/'pairs.json',[rows[p] for p in selected]);print(json.dumps(report,default=encode),flush=True)
 else:
  meta=json.loads((out/'input.json').read_text());raw=(out/'cube.bin').read_bytes();M,done=struct.unpack('<II',raw[:8]);n=meta['bins'];assert M==2*n
  W=(M+63)//64;cube=np.frombuffer(raw[8:],dtype='<u8').reshape(M,M,W)
  bits=np.unpackbits(cube.view(np.uint8),axis=2,bitorder='little')[:,:,:M];branches=[];total=0
  for signs in product((-1,1),repeat=3):
   sl=[slice(0,n) if s==-1 else slice(n,M) for s in signs];count=int(bits[tuple(sl)].sum());total+=count
   branches.append(dict(wedge_signs=signs,excluded_triples=count,all_triples=n**3))
  report=dict(meta,processed_pair_rows=done,complete_grid=done==meta['pair_rows'],branches=branches,
    conditional_excluded_triples=total,all_grid_triples=M**3,conditional_excluded_fraction=F(total,M**3),
    output_sha256=hashlib.sha256(raw).hexdigest(),all_unexcluded_cells_retained=True,global_recovery_proved=False,
    no_actual_frontier_cells_removed=True)
  prior=HERE/'pair_order'/f'step_{step.numerator}_{step.denominator}'/'branch_0.npz'
  if a.axis=='both' and prior.exists():
   old=np.load(prior)['excluded_third_bins'];oldbits=np.unpackbits(old,axis=2,bitorder='little')[:,:,:n]
   report['old_complete_negative_branch_identical']=bool(np.array_equal(oldbits,bits[:n,:n,:n]));assert report['old_complete_negative_branch_identical']
  save(out/'summary.json',report);print(json.dumps(report,default=encode),flush=True)
if __name__=='__main__':main()
