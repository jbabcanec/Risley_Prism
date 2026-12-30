"""Memoized exact temporal sign tests on the actual retained native frontier."""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,os,sys,time
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE.parent/'spectral'))
import sampled_sign_cones as sc
import sign_coherence_lra as sl
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode
OUT=HERE/'temporal_signatures';OUT.mkdir(exist_ok=True)
RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
SOURCE=HERE/'t0beam_sweep_verified.json'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def sign(pair):
    lo,hi=pair
    return 1 if lo>=0 else -1 if hi<=0 else None
def volume(cell):
    v=F(1)
    for lo,hi in cell:v*=hi-lo
    return v
def save(path,value):
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(value,indent=2,default=encode)+'\n')
def prepare():
    engine=sc.SignConeOracle(json.loads(RECORD.read_text()));checkpoint=json.loads(SOURCE.read_text())
    assert checkpoint['status']=='TRUSTED_PARTIAL_COVER'
    groups={};crossing=[];prior_volume=volume(engine.prior)
    for entry in checkpoint['frontier']:
        cell=engine.cell([(F(float.fromhex(a)),F(float.fromhex(b))) for a,b in entry['box_hex']])
        signs=tuple(sign(cell[j]) for j in (3,4,5,14,15))
        if None in signs:crossing.append(entry['id']);continue
        key=tuple(cell[j] for j in (0,1,2,6,7,8))+signs
        if key not in groups:
            broad=list(engine.prior)
            for j in (0,1,2,6,7,8):broad[j]=cell[j]
            for j,s in zip((3,4,5,14,15),signs):broad[j]=(max(F(0),engine.prior[j][0]),engine.prior[j][1]) if s>0 else (engine.prior[j][0],min(F(0),engine.prior[j][1]))
            broad=engine.cell(broad)
            groups[key]=dict(signature_sha256=fc.digest(key),scope_cell=broad,native_ids=[],native_volume=F(0))
        g=groups[key]
        assert all(a<=lo<=hi<=b for (lo,hi),(a,b) in zip(cell,g['scope_cell']))
        g['native_ids'].append(entry['id']);g['native_volume']+=volume(cell)/prior_volume
    ordered=sorted(groups.values(),key=lambda g:(-g['native_volume'],g['signature_sha256']))
    for i,g in enumerate(ordered):g['index']=i
    selected=ordered[:32]
    rest=ordered[32:]
    if rest:selected +=[rest[j*(len(rest)-1)//min(31,len(rest)-1)] for j in range(min(32,len(rest)))] if len(rest)>1 else rest
    result=dict(format='actual_frontier_temporal_signature_inventory.v1',checkpoint_sha256=sha(SOURCE),record_sha256=sha(RECORD),
        source_hashes=sl.sources(),frontier_count=len(checkpoint['frontier']),unique_signatures=len(ordered),
        crossing_sign_cells_retained=crossing,groups=ordered,selected_indices=[g['index'] for g in selected],
        signature_fields='Ordered N1..3 intervals, ay1..3 intervals, wedge1..3 signs, beamX/Y signs',
        query_scope='Full original ranges of unlisted native coordinates, with closed sign half-priors',
        selection='32 largest aggregate native-volume signatures plus32 spread through remaining signatures',
        full_prior_partition_preserved=True,candidate_or_generator_read=False,global_recovery_proved=False)
    save(OUT/'inventory.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('groups','source_hashes','crossing_sign_cells_retained')},default=encode),flush=True)
def probe():
    inventory=decode(json.loads((OUT/'inventory.json').read_text()))
    assert inventory['checkpoint_sha256']==sha(SOURCE) and inventory['record_sha256']==sha(RECORD)
    assert inventory['source_hashes']==sl.sources()
    engine=sc.SignConeOracle(json.loads(RECORD.read_text()));start=time.perf_counter();rows=[]
    for index in inventory['selected_indices']:
        if time.perf_counter()-start>=90:break
        group=inventory['groups'][index];cell=group['scope_cell']
        report,query=sl.decide(engine,cell,timeout_ms=250)
        qpath=OUT/f'query_{index:04d}.smt2';qpath.write_text(query,encoding='utf8',newline='\n')
        assert sha(qpath)==report['scope']['query_sha256']
        replayed=False
        if report['status']=='excluded':
            replayed=sl.replay_exclusion(engine,report,expected_cell=cell,timeout_ms=1000)
            assert replayed
        row=dict(signature_index=index,signature_sha256=group['signature_sha256'],native_cells=len(group['native_ids']),
            matched_native_volume=group['native_volume'],result=report,exclusion_replayed=replayed)
        save(OUT/f'report_{index:04d}.json',row);rows.append(row)
        print(json.dumps(dict(signature=index,matched_cells=len(group['native_ids']),status=report['status'],build_seconds=report['build_seconds'],solve_seconds=report['solve_seconds'])),flush=True)
    summary=dict(inventory_sha256=sha(OUT/'inventory.json'),tested_signatures=len(rows),
        status_counts={status:sum(r['result']['status']==status for r in rows) for status in ('excluded','necessary_conditions_satisfiable','unresolved')},
        matched_native_cells_excluded=sum(r['native_cells'] for r in rows if r['exclusion_replayed']),
        matched_native_volume_excluded=sum((r['matched_native_volume'] for r in rows if r['exclusion_replayed']),F(0)),
        source_hashes=sl.sources(),backend=sl.backend()[1],runtime_seconds=time.perf_counter()-start,
        wall_budget_seconds=90,selected_signatures=len(inventory['selected_indices']),
        all_unexamined_cells_retained=True,not_yet_applied_to_primary_cover=True,
        candidate_or_generator_read=False,global_recovery_proved=False)
    save(OUT/'probe_summary.json',summary);print(json.dumps(summary,default=encode),flush=True)
ap=argparse.ArgumentParser();ap.add_argument('action',choices=('prepare','probe'));a=ap.parse_args()
prepare() if a.action=='prepare' else probe()
