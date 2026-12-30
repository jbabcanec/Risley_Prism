"""Exact duplicate/overlap/boundary/permutation controls; no optical premise."""
from grid_exclusion_overlay import *
import copy,time

def main():
 started=time.perf_counter();size=8;stride=8;rectangles=[((1,3),(2,4),(0,2)),((2,4),(3,5),(1,4)),((1,3),(2,4),(0,2))]
 expected=set()
 for (a,b),(c,d),(e,f) in rectangles:
  expected.update((i,j,k) for i in range(a,b) for j in range(c,d) for k in range(e,f))
 original={(1,2,0),(2,3,1),(7,7,7)};raw=bytearray(struct.pack('<II',size,0)+bytes(size*size*stride))
 for i,j,k in original:
  offset=8+(i*size+j)*stride;old=int.from_bytes(raw[offset:offset+stride],'little');raw[offset:offset+stride]=(old|(1<<k)).to_bytes(stride,'little')
 rows=union_masks(rectangles,size);addition,counts=account(raw,size,rows)
 decoded={(key//size,key%size,k) for key,mask in addition.items() for k in range(size) if (mask>>k)&1}
 assert decoded==expected-original and counts['unique_new_cells']==len(expected-original)
 assert counts['base_excluded_cells']==len(original)
 assert union_masks([((5,6),(6,7),(7,8))],size)=={5*size+6:1<<7}
 assert union_masks([((5,5),(0,8),(0,8))],size)=={}
 assert serialize_sparse(size,0,addition)==serialize_sparse(size,0,dict(reversed(list(addition.items()))))
 atzero=dict(speed_intervals=[['-1/100','1/100'],['0','0'],['0','1/100']],wedge_signs=[-1,1,-1])
 normal=normalize_box(atzero,0)
 assert normal['category_index_ranges']==((349,351),(1050,1050),(350,351))
 opposite=dict(atzero,wedge_signs=[1,1,-1]);other=normalize_box(opposite,1)
 assert other['category_index_ranges'][0]==(1049,1051)
 invalid=0
 for changed in (dict(atzero,speed_intervals=[['0','1/1000'],['0','0'],['0','1/100']]),
                 dict(atzero,wedge_signs=[0,1,-1]),dict(atzero,wedge_signs=[True,1,-1])):
  try:normalize_box(changed,0)
  except ValueError:invalid+=1
  else:raise AssertionError('Malformed box accepted')
 narrowed=dict(atzero,native_intervals=[list(p) for p in normal['native_intervals']]);narrowed['native_intervals'][15]=[F(-5,4),F(25)]
 try:normalize_box(narrowed,0)
 except ValueError:invalid+=1
 else:raise AssertionError('Narrow hardware box accepted as full prior')
 output=HERE/'magnitude_overlay';inputs=json.loads((output/'inputs_conditional.json').read_text())
 report=json.loads((output/'report_conditional.json').read_text());cube=HERE.parent/'ibex/pair_order/cube_1_100_qualified/cube.bin'
 assert verify(cube,inputs['boxes'],report,output/'overlay_conditional.bin')
 changed=copy.deepcopy(report);changed['unique_new_cells']+=1
 assert not verify(cube,inputs['boxes'],changed,output/'overlay_conditional.bin')
 # Optical promotion is not a supported result of this accounting utility.
 changed=copy.deepcopy(report);changed['actual_exclusions_proved']=True
 assert not verify(cube,inputs['boxes'],changed,output/'overlay_conditional.bin')
 result=dict(schema='exact_grid_overlay_controls.v1',source_hashes=sources(),control_source_sha256=sha(Path(__file__)),
  report_sha256=sha(output/'report_conditional.json'),explicit_set_union_matches=True,
  duplicates_and_overlap_counted_once=True,physical_permutations_not_mirrored=True,
  zero_frequency_boundaries_exact=True,opposite_wedge_orthants_separate=True,zero_width_removes_no_cell=True,
  sparse_serialization_order_independent=True,malformed_scope_rejections=invalid,
  full_real_overlay_replayed=True,count_tamper_rejected=True,optical_promotion_rejected=True,
  seconds=time.perf_counter()-started,actual_exclusions_proved=False,global_recovery_proved=False)
 path=output/'controls.json'
 if path.exists():raise FileExistsError(path)
 path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
