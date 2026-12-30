"""Exact conditional replay of numeric-selected rows; never a proof promotion."""
from directed_rotor_magnitude import *
import json,time
from check_sampled_sign_cones import encode

def main():
 started=time.perf_counter();path=HERE/'secant_magnitude_selected_cells.json';schedule=json.loads(path.read_text())
 record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
 kernel=Kernel(record);caps=tuple(map(F,schedule['caps']));results=[]
 for identity,cell in enumerate(schedule['cells']):
  speeds=tuple(tuple(F(v) for v in p) for p in cell['speed_intervals']);row=cell['proposed_witness']
  if cell['phase_intervals']!=[['-18','18']]*3:raise ValueError('Changed full-phase scheduling scope')
  report=kernel.evaluate(speeds,cell['wedge_signs'],caps,pairs=[(row['axis'],row['k'],row['l'])])
  results.append(dict(id=identity,cube_ids=cell['cube_ids'],report=report))
  if len(results)%200==0:print(json.dumps(dict(processed=len(results),conditional_positive=sum(x['report']['status']=='CONDITIONAL_CONTRADICTION' for x in results),seconds=time.perf_counter()-started)),flush=True)
 result=dict(schema='exact_conditional_magnitude_schedule_replay.v1',schedule_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),source_hashes=sources(),
  caps=caps,cells=len(results),conditional_positive_ids=[r['id'] for r in results if r['report']['status']=='CONDITIONAL_CONTRADICTION'],
  retained_ids=[r['id'] for r in results if r['report']['status']=='RETAINED'],results=results,
  numeric_gaps_and_bounds_ignored=True,all_unselected_cells_retained=True,
  actual_exclusions_proved=False,global_recovery_proved=False,seconds=time.perf_counter()-started)
 output=HERE/'directed_rotor_magnitude_selected_conditional.json'
 if output.exists():raise FileExistsError(output)
 output.write_text(json.dumps(result,indent=2,default=encode)+'\n')
 print(json.dumps(dict(cells=len(results),conditional_positive=len(result['conditional_positive_ids']),retained=len(result['retained_ids']),seconds=result['seconds'],actual_exclusions_proved=False)),flush=True)

if __name__=='__main__':main()
