"""Union accounting inputs from frozen conditional proposals and one cell proof."""
from grid_exclusion_overlay import *
import time

def prepare():
 algebra=HERE.parent/'algebra';ibex=HERE.parent/'ibex'
 conditional=algebra/'directed_rotor_magnitude_selected_conditional.json'
 growth=algebra/'directed_magnitude_grown_regions_conditional.json'
 tree=ibex/'normalized/tree480/certificate_v3.json'
 rows=json.loads(conditional.read_text());grown=json.loads(growth.read_text());certificate=json.loads(tree.read_text())
 boxes=[];unique=set()
 for row in rows['results']:
  proof=row['report']
  if proof['status']!='CONDITIONAL_CONTRADICTION':continue
  speed=tuple(tuple(q(v) for v in p) for p in proof['speed_intervals']);wedges=tuple(proof['wedge_signs'])
  key=digest((speed,wedges))
  if key in unique:continue
  unique.add(key);boxes.append(dict(label='single:'+str(row['id']),speed_intervals=speed,wedge_signs=wedges))
 singles=len(boxes)
 for row in grown['regions']:
  if row['conditional_kernel_report']['status']!='CONDITIONAL_CONTRADICTION':raise ValueError('Unproved conditional grown rectangle')
  boxes.append(dict(label='grown:'+str(row['id']),speed_intervals=row['speed_intervals'],wedge_signs=row['wedge_signs']))
 native=certificate['exact_native_full_cell'];wedges=[]
 for pair in native[3:6]:
  pair=tuple(q(v) for v in pair)
  if pair==(F(-18),F(0)):wedges.append(-1)
  elif pair==(F(0),F(18)):wedges.append(1)
  else:raise ValueError('Tree proof did not restore full wedge orthant')
 boxes.append(dict(label='tree:480',speed_intervals=native[:3],wedge_signs=wedges,native_intervals=native))
 return dict(schema='conditional_native_overlay_inputs.v1',boxes=boxes,distinct_single_cells=singles,
  grown_rectangles=len(grown['regions']),completed_tree_cells=1,
  input_artifact_hashes={str(p.relative_to(ROOT)):sha(p) for p in (conditional,growth,tree)},
  source_sha256=sha(Path(__file__)),individual_optical_gates_replayed_here=False,
  status='CONDITIONAL_ACCOUNTING_INPUTS',actual_exclusions_proved=False,global_recovery_proved=False)

if __name__=='__main__':
 started=time.perf_counter();output=HERE/'magnitude_overlay';output.mkdir(exist_ok=True)
 inputs=prepare();input_path=output/'inputs_conditional.json'
 if input_path.exists():raise FileExistsError(input_path)
 input_path.write_text(json.dumps(canonical(inputs),indent=2)+'\n')
 cube=HERE.parent/'ibex/pair_order/cube_1_100_qualified/cube.bin'
 report=build(cube,inputs['boxes'],output/'overlay_conditional.bin')
 report_path=output/'report_conditional.json';report_path.write_text(json.dumps(canonical(report),indent=2)+'\n')
 print(json.dumps(dict(boxes=report['supplied_boxes'],union_cells=report['supplied_box_union_cells'],new=report['unique_new_cells'],remaining=report['combined_retained_cells'],seconds=time.perf_counter()-started,status=report['status'])),flush=True)
