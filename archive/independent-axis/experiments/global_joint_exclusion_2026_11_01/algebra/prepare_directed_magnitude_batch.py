"""Deduplicate native cells while preserving every numeric proposal row."""
from directed_rotor_magnitude import *
import json,struct
from check_sampled_sign_cones import encode

def main():
 path=HERE/'secant_magnitude_selected_cells.json';schedule=json.loads(path.read_text())
 record=ROOT/schedule['record_path'];cube=ROOT/schedule['cube_path']
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 if sha(record)!=schedule['record_sha256'] or sha(cube)!=schedule['cube_sha256']:raise ValueError('Changed schedule record/cube')
 kernel=Kernel(json.loads(record.read_text()));cells=[];seen={};mapping=[]
 with cube.open('rb') as binary:
  M,P=struct.unpack('<II',binary.read(8));W=(M+63)//64
  if M!=1400 or P!=22750:raise ValueError('Changed cube dimensions')
  for identity,row in enumerate(schedule['cells']):
   speeds,wedges=kernel.cell(tuple(tuple(F(v) for v in p) for p in row['speed_intervals']),row['wedge_signs'])
   if row['phase_intervals']!=[['-18','18']]*3:raise ValueError('Changed full native phases')
   categories=tuple(row['cube_ids'])
   for j,category in enumerate(categories):
    signbin,b=divmod(category,700)
    if not 0<=category<1400 or speeds[j]!=(F(-7,2)+F(b,100),F(-7,2)+F(b+1,100)) or wedges[j]!=(-1 if signbin==0 else 1):
     raise ValueError('Numeric category does not identify native cell')
   i,j,k=categories;binary.seek(8+8*((i*M+j)*W+k//64));word=struct.unpack('<Q',binary.read(8))[0]
   if (word>>(k%64))&1:raise ValueError('Scheduled native cell is not in retained cube')
   proposal=row['proposed_witness'];pairrow=(proposal['axis'],proposal['k'],proposal['l'])
   list(kernel.rows([pairrow])) # exact sample/axis validation
   key=fc.digest(dict(speed_intervals=speeds,wedge_signs=wedges))
   if key not in seen:
    seen[key]=len(cells);cells.append(dict(id=identity,speed_intervals=speeds,wedge_signs=wedges,pairs=[],proposal_rows=[],cube_categories=categories))
   cell=cells[seen[key]];cell['proposal_rows'].append(identity)
   if pairrow not in cell['pairs']:cell['pairs'].append(pairrow)
   mapping.append(dict(proposal_row=identity,unique_cell_id=cell['id']))
 result=dict(schema='deduplicated_directed_magnitude_batch_input.v1',cells=cells,
  original_proposal_rows=len(mapping),distinct_native_cells=len(cells),proposal_to_unique_cell=mapping,
  schedule_sha256=sha(path),schedule_source_sha256=schedule['source_sha256'],schedule_helper_sha256=schedule['helper_sha256'],
  record_sha256=sha(record),cube_sha256=sha(cube),source_sha256=sha(Path(__file__)),kernel_source_hashes=sources(),
  every_original_proposal_row_accounted_for=True,all_native_cells_checked_retained_in_cube=True,
  numeric_bounds_are_not_proof=True,actual_exclusions_proved=False,all_unselected_cells_retained=True,global_recovery_proved=False)
 output=HERE/'directed_magnitude_batch_input.json'
 if output.exists():raise FileExistsError(output)
 output.write_text(json.dumps(result,indent=2,default=encode)+'\n')
 print(json.dumps(dict(path=str(output),original_rows=len(mapping),distinct_cells=len(cells),duplicate_groups=[c['proposal_rows'] for c in cells if len(c['proposal_rows'])>1],sha256=sha(output))),flush=True)

if __name__=='__main__':main()
