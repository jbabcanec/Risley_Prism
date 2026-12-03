"""Memory-bounded counting and point retention for conditional order grids."""
from pair_order_grid import *
import struct
ap=argparse.ArgumentParser();ap.add_argument('--folder',required=True);a=ap.parse_args();out=HERE/'pair_order'/a.folder
meta=json.loads((out/'input.json').read_text());path=out/'cube.bin'
with path.open('rb') as f:M,done=struct.unpack('<II',f.read(8))
n=meta['bins'];assert M==2*n;W=(M+63)//64
cube=np.memmap(path,dtype='<u8',mode='r',offset=8,shape=(M,M,W));counts=np.zeros((2,2,2),dtype=np.int64)
for s0 in range(2):
 for start in range(s0*n,(s0+1)*n,8):
  stop=min((s0+1)*n,start+8);bits=np.unpackbits(np.asarray(cube[start:stop]).view(np.uint8),axis=2,bitorder='little')[:,:,:M]
  for s1 in range(2):
   for s2 in range(2):counts[s0,s1,s2]+=bits[:,s1*n:(s1+1)*n,s2*n:(s2+1)*n].sum(dtype=np.int64)
branches=[dict(wedge_signs=tuple(2*s-1 for s in signs),excluded_triples=int(counts[signs]),all_triples=n**3) for signs in product((0,1),repeat=3)]
candidate_path=RECORD.parent/'candidate.json';candidate=json.loads(candidate_path.read_text())['result']['parameters']
step=F(7,n);ids=[]
for j in range(3):
 v=F(candidate[j]);i=int((v+F(7,2))//step);assert 0<=i<n;ids.append(i+(n if candidate[3+j]>=0 else 0))
word=int(cube[ids[0],ids[1],ids[2]//64]);candidate_excluded=bool((word>>(ids[2]%64))&1)
total=int(counts.sum());run=json.loads((out/'run.json').read_text())
report=dict(meta,processed_pair_rows=done,complete_grid=done==meta['pair_rows'],branches=branches,
 conditional_excluded_triples=total,all_grid_triples=M**3,conditional_excluded_fraction=F(total,M**3),
 output_sha256=run['output_sha256'],all_unexcluded_cells_retained=True,global_recovery_proved=False,
 no_actual_frontier_cells_removed=True,blind_candidate_retained=not candidate_excluded,candidate_used_only_for_posthoc_control=True,
 candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
assert not candidate_excluded
save(out/'summary.json',report);print(json.dumps(report,default=encode),flush=True)
