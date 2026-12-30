"""Bounded observation-only probe on retained0.01 Hz speed/sign cells."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import hashlib,json
from pathlib import Path
import sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import sign_coherence_lra as sl
import sampled_sign_cones as sc
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode


def cell_for(engine,bins,wedges,beams):
    cell=list(engine.prior)
    for j,k in enumerate(bins):cell[j]=(F(-7,2)+F(k,100),F(-7,2)+F(k+1,100))
    for j,sign in enumerate(wedges):cell[3+j]=(F(0),F(18)) if sign>0 else (F(-18),F(0))
    for axis,sign in enumerate(beams):cell[14+axis]=(F(0),F(25)) if sign>0 else (F(-25),F(0))
    return tuple(cell)


def main():
    started=time.perf_counter();source=sl.sources()
    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=sc.SignConeOracle(record)
    assert sl.strict_bands(F(0),F(0),1)==sl.strict_bands(F(0),F(0),-1)==()
    assert sl.strict_bands(F(1,2),F(1,2),1)==sl.strict_bands(F(1,2),F(1,2),-1)==()
    assert sl.strict_bands(F(0),F(1,4),1)==((F(0),F(1,2)),)
    assert sl.strict_bands(F(-1,4),F(0),-1)==((F(-1,2),F(0)),)
    assert sl.strict_bands(F(-1,4),F(1,4),1)==((F(0),F(1,2)),)
    assert sl.strict_bands(F(-1,4),F(1,4),-1)==((F(-1,2),F(0)),)
    sign_orthants=tuple((w,b) for w in product((-1,1),repeat=3) for b in product((-1,1),repeat=2))
    selected=[];seed=20261101;examined=0;seen=set()
    # Deterministic finite LCG enumeration; no fitted parameter input.
    while len(selected)<24 and examined<3000:
        numbers=[]
        for _ in range(4):seed=(1664525*seed+1013904223)%(2**32);numbers.append(seed)
        bins=tuple(v%700 for v in numbers[:3]);branch=(numbers[3]>>16)%32
        if (bins,branch) in seen:continue
        seen.add((bins,branch));examined+=1
        wedges,beams=sign_orthants[branch];cell=cell_for(engine,bins,wedges,beams)
        if engine.contract(cell)['status']=='retained':selected.append((cell,bins,branch))
    assert len(selected)==24
    output_dir=HERE/'lra_sign_queries';output_dir.mkdir(exist_ok=True)
    cases=[];replays=0;tamper=[]
    for i,(cell,bins,branch) in enumerate(selected):
        result,query=sl.decide(engine,cell,timeout_ms=1500)
        path=output_dir/f'case_{i:03d}.smt2';path.write_text(query,encoding='utf-8',newline='\n')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==result['scope']['query_sha256']
        if result['status']=='excluded':
            assert sl.replay_exclusion(engine,result,expected_cell=cell,timeout_ms=1500);replays+=1
            if not tamper:
                changed=list(cell);lo,hi=changed[0];changed[0]=(lo,(lo+hi)/2)
                assert not sl.replay_exclusion(engine,result,expected_cell=changed)
                tamper.append('expected_cell')
                for field in ('query_sha256','source_hashes','certificate_binding'):
                    bad=deepcopy(result)
                    bad['scope'][field]={'fake':'0'} if field=='source_hashes' else '0'*64
                    assert not sl.replay_exclusion(engine,bad,expected_cell=cell);tamper.append(field)
        cases.append(dict(index=i,speed_bins=bins,sign_orthant_index=branch,result=result,
            query_file=str(path.relative_to(HERE)),direct_interval_oracle_status='retained'))
        print(json.dumps(dict(case=i,speed_bins=bins,orthant=branch,status=result['status'],
            nontrivial_clauses=len(result['scope']['retained_nontrivial_sample_clauses']),
            solve_seconds=result['solve_seconds'])),flush=True)
    # Analytic flat/noisy control: no sample contradicts either signed cone.
    flat=deepcopy(record);flat['positions']=[[0,0]]*200;flat['eta']=0
    flat_engine=sc.SignConeOracle(flat)
    control,_=sl.decide(flat_engine,selected[0][0],timeout_ms=1500)
    assert control['status']=='necessary_conditions_satisfiable'
    assert source==sl.sources()
    summary=dict(format='sign_coherence_qf_lra_probe.v1',status='pass',source_hashes_at_execution=source,
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        selection='LCG seed20261101; first24 cells retained by exact interval sign oracle; all phases full; no candidate input',
        cells_examined=examined,cells_tested=len(cases),new_exclusions=replays,
        necessary_conditions_satisfiable=sum(c['result']['status']=='necessary_conditions_satisfiable' for c in cases),
        unresolved=sum(c['result']['status']=='unresolved' for c in cases),
        strict_endpoint_controls=8,fresh_exclusion_replays=replays,tampering_rejected=tamper,
        analytic_flat_control_status=control['status'],cases=cases,
        runtime_seconds=time.perf_counter()-started,python=sys.version,
        all_unexamined_cells_retained=True,full_prior_volume_claim=False,
        trusted_exact_backend=True,independent_formal_proof_check=False,
        candidate_or_generator_read=False,global_recovery_proved=False)
    path=HERE/'sign_coherence_lra_checks.json';path.write_text(json.dumps(summary,indent=2,default=encode)+'\n',encoding='utf-8')
    assert fc.digest(decode(json.loads(path.read_text())))==fc.digest(summary)
    print(json.dumps(dict(status='pass',output=str(path),new_exclusions=replays,
        tested=len(cases),runtime_seconds=summary['runtime_seconds'],global_recovery_proved=False),indent=2),flush=True)


if __name__=='__main__':main()
