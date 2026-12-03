"""Deterministic native controls on retained fine-grid cells, no truth selection."""
from amplitude_phase import *
import math,struct
import numpy as np
import zero_time_beam_bound as beam
OUT=HERE/'fine_native';OUT.mkdir(exist_ok=True)
GRID=HERE/'pair_order/cube_1_100_qualified'
def outer(v,upper):
 v=F(v);x=float(v)
 if F(x)<v if upper else F(x)>v:x=math.nextafter(x,math.inf if upper else -math.inf)
 return x
def requests(path,cells,rounds=1):
 with path.open('w',newline='\n') as f:
  f.write(f'RISLEY_IBEX_REPLAY_V1 {len(cells)}\n')
  for row in cells:f.write(f"{row['id']} {rounds} "+' '.join(float(v).hex() for p in row['box'] for v in p)+'\n')
def selection():
 record=json.loads(RECORD.read_text());engine=sc.SignConeOracle(record)
 beam_path=HERE.parent/'algebra/zero_time_beam_certificate.json';bc=json.loads(beam_path.read_text())['certificate'];assert beam.verify(record,bc)
 raw=(GRID/'cube.bin').open('rb');M,P=struct.unpack('<II',raw.read(8));raw.close();n=M//2;W=(M+63)//64
 assert n==700 and P==22750
 cube=np.memmap(GRID/'cube.bin',dtype='<u8',mode='r',offset=8,shape=(M,M,W));table=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
 counts=np.empty((M,M),dtype=np.int64)
 for i in range(0,M,16):counts[i:i+16]=M-table[np.asarray(cube[i:i+16]).view(np.uint8)].sum(axis=2,dtype=np.int64)
 cumulative=np.cumsum(counts.reshape(-1));total=int(cumulative[-1]);assert total==16813896
 chosen=[]
 for p in range(512):
  rank=(2*p+1)*total//1024;row=int(np.searchsorted(cumulative,rank,side='right'));offset=rank-(int(cumulative[row-1]) if row else 0)
  i,j=divmod(row,M);bits=np.unpackbits(np.asarray(cube[i,j]).view(np.uint8),bitorder='little')[:M];k=int(np.flatnonzero(bits==0)[offset])
  native=list(engine.prior);coords=(i,j,k)
  for axis,q in enumerate(coords):
   index=q%n;native[axis]=(F(-7,2)+F(index,100),F(-7,2)+F(index+1,100));native[3+axis]=(F(-18),F(0)) if q<n else (F(0),F(18))
  native[15]=(F(-5,4),native[15][1]);box=[(outer(lo,False),outer(hi,True)) for lo,hi in native]
  chosen.append(dict(id=p,retained_lexicographic_rank=rank,cube_categories=coords,exact_native_cell=native,box=box))
 requests(OUT/'original.tsv',chosen)
 report=dict(selection='512 midpoints of equal-count strata across ALL retained cube bits in lexicographic category order',
  cells=chosen,total_retained=total,record_sha256=sha(RECORD),cube_sha256=sha(GRID/'cube.bin'),
  beam_certificate_sha256=sha(beam_path),beam_proof=bc,source_sha256=sha(Path(__file__)),
  full_original_phases=True,all_other_native_ranges_original=True,candidate_or_truth_used=False,
  selected_fraction_is_not_a_probability=True,unselected_cells_preserved=True,
  grid_scope_at_selection='Conditional until aggregate/order-grid theorem replay completes; individual native interval checks are independent',global_recovery_proved=False)
 save(OUT/'selection.json',report);print(json.dumps(dict(cells=512,all_retained=total,path=str(OUT/'original.tsv'))),flush=True)
def t0():
 report=json.loads((OUT/'t0beam.json').read_text());events=report['result']['events'];selection=json.loads((OUT/'selection.json').read_text())['cells']
 chosen=[];empty=changed=0
 for row,event in zip(selection,events):
  assert row['id']==event['id']
  if event['empty']:empty+=1;continue
  changed+=event['contracted']!=row['box'];chosen.append(dict(id=row['id'],box=event['contracted']))
 requests(OUT/'after_t0.tsv',chosen)
 save(OUT/'t0_summary.json',dict(empty=empty,changed=changed,remaining=len(chosen),seconds=report['result']['seconds'],global_recovery_proved=False))
 print(json.dumps(dict(empty=empty,changed=changed,remaining=len(chosen))),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('selection','t0'));a=ap.parse_args();selection() if a.mode=='selection' else t0()
