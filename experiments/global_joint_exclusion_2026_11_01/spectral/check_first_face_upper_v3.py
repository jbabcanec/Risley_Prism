"""Narrow source/interval controls; no completed first1024 theorem is claimed."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(HERE),str(HERE.parent/'algebra')]
import first_face_output_upper_v3 as v3


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());proof=v3.foundations(record);radius=proof['output_radius']
    old_source=Path(v3.previous.__file__);old_hash=sha(old_source)
    old_stage=v3.rays.stage;old_environment=v3.previous.enclosure.__globals__['rays']
    points_path=HERE.parent/'algebra/first_upper_pending_lp_probe_v2.json'
    points=json.loads(points_path.read_text())['results'];point_checks=0;stage_checks=0
    I=v3.DyadicContext(96).interval
    for row in points:
        if not row['numerical_physical_feasible']:continue
        box=tuple((F(x),F(x)) for x in row['air_point'])
        before=v3.previous.enclosure(box,radius);after=v3.enclosure(box,radius)
        if before!=after:raise AssertionError('Point enclosure changed beyond redundant proven gain intersection')
        values=[I(a,b) for a,b in box]
        for j,(floor,upper,vertical) in enumerate(zip(v3.FLOORS,(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20)))):
            original=old_stage(values[j],values[j+1],values[j+4],floor,upper,vertical)
            tightened=v3.stage(values[j],values[j+1],values[j+4],floor,upper,vertical)
            if not original['A'].lower<=tightened['A'].lower<=tightened['A'].upper<=original['A'].upper:raise AssertionError('Gain adapter widened interval')
            if tightened['A'].lower<v3.LOWERS[j]:raise AssertionError('Gain lower was omitted')
            for key in original:
                if key!='A' and (original[key].lower,original[key].upper)!=(tightened[key].lower,tightened[key].upper):raise AssertionError('Adapter changed an unrelated stage identity')
            stage_checks+=1
        point_checks+=1
    pending_path=HERE.parent/'ibex/first_face_upper/weighted_60s.json'
    pending=json.loads(pending_path.read_text())['result']['frontier'];diagnostic=[]
    for row in pending:
        box=tuple(tuple(F(v) for v in pair) for pair in row['box'])
        before=v3.previous.enclosure(box,radius);after=v3.enclosure(box,radius)
        diagnostic.append(dict(path=row['path'],old_kind=before['kind'],new_kind=after['kind'],
            old_upper=before.get('derivative_upper'),new_upper=after.get('derivative_upper')))
    rejected=False
    try:v3.stage(I(0),I(0),I(F(3,2)),F(1,5),F(2),F(1,5))
    except ValueError:rejected=True
    if not rejected:raise AssertionError('Unproved margin accepted')
    if sha(old_source)!=old_hash or v3.rays.stage is not old_stage or v3.previous.enclosure.__globals__['rays'] is not old_environment:
        raise AssertionError('Frozen v2 environment mutated')
    return dict(schema='first_face_gain_lower_adapter_controls.v1',status='PASS',point_enclosure_identity_checks=point_checks,
        stage_intersection_checks=stage_checks,unproved_floor_rejected=rejected,frozen_v2_environment_unchanged=True,
        lower_gain_proof_verified=v3.gain_proof.verify(record,proof['positive_gain_lower_proof']),
        previous_pending_cells=len(pending),pending_diagnostic=diagnostic,
        source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(v3.__file__),old_source)},
        input_hashes={str(p.relative_to(ROOT)):sha(p) for p in (record_path,points_path,pending_path)},
        complete_certificate_emitted=False,first1024_partial_upper_proved=False,global_recovery_proved=False)


if __name__=='__main__':
    started=time.perf_counter();result=run();result['seconds']=time.perf_counter()-started
    output=HERE/'first_face_upper_v3_controls.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(v3.plain(result),indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','point_enclosure_identity_checks','stage_intersection_checks','previous_pending_cells','seconds')}))
