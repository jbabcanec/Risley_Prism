"""Finite exact scope controls; no compatible-set conclusion from selected LPs."""
from pathlib import Path
from fractions import Fraction as F
import copy,json,sys,time
import temporal_lp_selection as s
from linear_probe import save,decode

def run():
    started=time.perf_counter()
    choices=[dict(id=1,fine_key=1996374615,phase=32),dict(id=2,fine_key=16844513800,phase=31),dict(id=3,fine_key=1971505980,phase=5)]
    selection=s.build_selection(choices);proof=s.verify_selection(selection)
    restored=decode(json.loads(json.dumps(selection,default=lambda v:dict(numerator=v.numerator,denominator=v.denominator) if isinstance(v,F) else v)))
    assert s.verify_selection(restored)==proof
    assert all(cell['exact_native_cell'][15]==(F(-5,4),F(25)) for cell in selection['cells'])
    assert all(all(F(o[0])<=a<=b<=F(o[1]) for (a,b),o in zip(cell['exact_native_cell'],cell['box'])) for cell in selection['cells'])
    for cell in selection['cells']:
        assert cell['full_original_native_cell'][:15]==cell['exact_native_cell'][:15]
        assert cell['full_original_native_cell'][16:]==cell['exact_native_cell'][16:]
    no_clip=s.build_selection(choices[:1],False);assert s.verify_selection(no_clip)['global_beam_complement_proved_incompatible'] is False
    assert no_clip['cells'][0]['full_original_native_cell']==no_clip['cells'][0]['exact_native_cell']
    bad=[]
    def reject(name,value):
        try:s.verify_selection(value)
        except (ValueError,KeyError,TypeError):bad.append(name)
        else:raise AssertionError('Accepted '+name)
    altered=copy.deepcopy(selection);altered['cells'][0]['exact_native_cell']=list(altered['cells'][0]['exact_native_cell']);altered['cells'][0]['exact_native_cell'][12]=(F(100),F(200));reject('nuisance_narrowing',altered)
    altered=copy.deepcopy(selection);altered['cells'][0]['box']=list(altered['cells'][0]['box']);altered['cells'][0]['box'][0]=(0.,0.);reject('inward_request',altered)
    altered=copy.deepcopy(selection);altered['cells'][0]['full_original_native_cell']=list(altered['cells'][0]['full_original_native_cell']);altered['cells'][0]['full_original_native_cell'][3]=(F(0),F(18));reject('changed_wedge_scope',altered)
    altered=copy.deepcopy(selection);altered['completed_frontier_binding']['quarter_receipt_sha256']='0'*64;reject('receipt_tamper',altered)
    altered=copy.deepcopy(selection);altered['source_hashes'][str(Path(s.__file__).relative_to(s.ROOT))]='0'*64;reject('source_tamper',altered)
    altered=copy.deepcopy(selection);altered['choices'][0]['fine_key']=0;reject('absent_native_label',altered)
    invalid=[]
    for name,choices0 in [('repeated_id',[choices[0],choices[0]]),('invalid_phase',[dict(id=1,fine_key=choices[0]['fine_key'],phase=64)]),('extra_scope',[dict(**choices[0],box=[])])]:
        try:s.build_selection(choices0)
        except (ValueError,KeyError,TypeError):invalid.append(name)
        else:raise AssertionError('Accepted '+name)
    return dict(status='PASS',source_sha256=s.sha(Path(s.__file__)),quarter_receipt_sha256=s.QUARTER_RECEIPT_SHA,
        verified_choices=choices,positive_controls=5,tamper_controls=bad,invalid_inputs=invalid,
        selection_proof=proof,actual_global_recovery_proved=False,seconds=time.perf_counter()-started)

if __name__=='__main__':
    p=Path(__file__).with_name('temporal_lp_selection_controls.json')
    if p.exists():raise FileExistsError(p)
    result=run();save(p,result);print(json.dumps({k:result[k] for k in ('status','positive_controls','tamper_controls','invalid_inputs','seconds')}),flush=True)
