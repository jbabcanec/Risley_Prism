from amplitude_phase import *
from math import prod
OUT=HERE/'fine_native';selection=json.loads((OUT/'selection.json').read_text());cells=selection['cells'];reports=[]
names=('base12','stage12','stage200','portcaps200');base=json.loads((OUT/'base12.json').read_text())['result']['events']
for name in names:
 artifact=json.loads((OUT/(name+'.json')).read_text());data=artifact['result'];events=data['events'];assert len(events)==len(cells)
 changed=[0]*18;retained=F(0);empty=0
 for row,event in zip(cells,events):
  assert row['id']==event['id']
  if event['empty']:empty+=1;continue
  factor=F(1)
  for j,((lo,hi),(a,b)) in enumerate(zip(event['contracted'],row['box'])):
   assert F(a)<=F(lo)<=F(hi)<=F(b);changed[j]+=(lo,hi)!=(a,b);factor*=(F(hi)-F(lo))/(F(b)-F(a))
  retained+=factor
 reports.append(dict(method=name,cells=len(cells),excluded=empty,changed_native_coordinate_cells=changed,
  retained_selected_volume_fraction=retained/len(cells),seconds=data['seconds'],node_visits=data['interval_node_visits'],
  visit_cap_hits=data['visit_cap_hits'],events_differing_from_base=sum(a!=b for a,b in zip(base,events)),
  input_and_output_source_binding_sha256=sha(OUT/(name+'.json'))))
report=dict(selection_sha256=sha(OUT/'selection.json'),selection='Uniform deterministic count-strata of all16,813,896 retained cubes; no truth/candidate',
 native_cells=512,phases='Full[-18,18] in every native phase',all_other_unknowns_original_except_proved_global_beam_y=True,
 reports=reports,all_unselected_cells_retained=True,no_checkpoint_promoted_from_control=True,global_recovery_proved=False)
save(OUT/'summary.json',report);print(json.dumps({**report,'reports':[{**r,'retained_selected_volume_fraction':float(r['retained_selected_volume_fraction'])} for r in reports]}),flush=True)
