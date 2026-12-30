"""Recompute recovery evidence and keep mathematical/local/global claims apart."""
from lisa_failure_probe import *
from risley_lattice.fmodel import forward_point
from risley_lattice.ivx import MarginError

SOURCES=[
 'archive_fit_recovery_v1.jsonl','extended_archive_v1.jsonl','glass_archive_v1.jsonl',
 'gain_refinement_v1.jsonl','residual_frequency_v1.jsonl','remaining_collision_ladder_v1.jsonl',
 'weak_collision_v1.jsonl','relation_recovery_v1.jsonl','glass_grid_357166.jsonl',
 'frequency_candidates_v1.jsonl','cluster_recovery_v1.jsonl','weak_line_recovery_v1.jsonl',
 'ladder_integration_v1.jsonl','ladder_fresh16_v1.jsonl']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();base=ROOT/'experiments/results/lisa_2026_09_10'
    candidates=defaultdict(list);by_source={};hashes={}
    for source in SOURCES:
        rows=load_rows(base/source);hashes[source]=hashlib.sha256((base/source).read_bytes()).hexdigest()
        count=0
        for row in rows:
            if row.get('x18') is None:continue
            truth=case_at(row['case']);x=np.array(row['x18']);error=float(np.max(abs(x-truth)))
            assert abs(error-row['error'])<1e-12,'Stored error mismatch'
            count+=error<1e-3;candidates[row['case']].append(dict(source=source,x=x,error=error))
        by_source[source]=dict(records=len(rows),numerical_success_records=count)
    winners=[];any_recovery=set()
    for case,proposals in sorted(candidates.items()):
        truth=case_at(case);y=vec2pat(truth,1600,80.)
        for p in proposals:
            if p['error']<1e-3:any_recovery.add(case)
            p['mse']=float(np.mean((vec2pat(p['x'],1600,80.)-y)**2))
        # This rule sees only residuals. Scoring against truth occurs afterward.
        chosen=min(proposals,key=lambda p:p['mse'])
        try:
            _,_,margins=forward_point(chosen['x'],1600,80.)
            physical=dict(status='certified_admissible',margins=margins)
        except MarginError as exc:physical=dict(status='refused',reason=str(exc))
        winners.append(dict(case=case,source=chosen['source'],x18=chosen['x'].tolist(),
            mse=chosen['mse'],error=chosen['error'],recovered=chosen['error']<1e-3,
            physical=physical,candidate_count=len(proposals)))
    recovered={r['case'] for r in winners if r['recovered']}
    near=set(json.loads((base/'archive_fit_recovery_v1.manifest.json').read_text())['cases'])
    strat={r['case'] for r in load_rows(base/'frequency_candidates_v1.jsonl')}
    exact={r['case'] for r in load_rows(base/'relation_recovery_v1.jsonl')}
    fresh={r['case'] for r in load_rows(base/'ladder_fresh16_v1.jsonl')}
    proof=json.loads((base/'local_identifiability_audit.json').read_text())
    records_path=args.output.with_suffix('.cases.jsonl')
    with records_path.open('x',encoding='utf-8') as out:
        for r in winners:out.write(json.dumps(r)+'\n')
    result=dict(mathematical_population=dict(total=18402,proved_physical_violations=2643,
        certified_locally_injective=proof['explicit_injective_boxes'],global_uniqueness_proved=False),
        numerical_cohorts={label:dict(total=len(ids),recovered=len(ids&recovered),
            any_method_recovered=len(ids&any_recovery),not_recovered=sorted(ids-recovered))
            for label,ids in [('near_fits',near),('stratified_development',strat),('exact_collisions',exact),('fresh_frozen_pilot',fresh)]},
        unique_cases_rerun=len(candidates),unique_recovered=len(recovered),
        all_recovered_pass_full_physics=all(r['physical']['status']=='certified_admissible' for r in winners if r['recovered']),
        numerical_not_recovered=[r['case'] for r in winners if not r['recovered']],
        methods=by_source,source_hashes=hashes,
        recovery_scope='Adaptive union of development methods, chosen by lowest recomputed unmasked MSE; fresh16 uses one frozen integrated solver',
        full_15759_blind_recovery_run_performed=False,
        certificate_scope='Explicit local boxes at all admissible simulation truths; no global uniqueness or full-population blind recovery claim')
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('methods','source_hashes')},indent=2),flush=True)


if __name__=='__main__':main()
