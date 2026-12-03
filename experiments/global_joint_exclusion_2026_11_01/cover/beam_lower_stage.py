"""Intersect a verified cover with the globally proved t0 beam lower bound.

The entire inherited frontier is transformed by the SAME exact necessary
half-space. No branch list is supplied by a search or silently omitted.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys
from verify_cover import HERE,ROOT,hexbox,sha
from verify_chain import decoded_frontier,local,same_checkpoint
from native_cut_stage import verified_initial,write_frontier
sys.path.insert(0,str(HERE.parent/'algebra'))
from zero_time_beam_bound import ZeroTimeBeamContractor

def assemble(initial_path,initial):
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    engine=ZeroTimeBeamContractor(record)
    prior=engine.prior;frontier=[];excluded=[];changed=0;volume=F(0)
    for identity,before in decoded_frontier(initial).items():
        proof=engine.contract(before)
        if proof['after'] is None:excluded.append(identity);continue
        after=proof['after'];changed+=after!=before
        # -5/4 and all inherited endpoints are exactly representable.
        assert all(F(float(v))==v for pair in after for v in pair)
        frontier.append(dict(id=identity,box_hex=hexbox(after)))
        v=F(1)
        for (lo,hi),(a,c) in zip(after,prior):v*=(hi-lo)/(c-a)
        volume+=v
    return dict(schema='risley.exact_global_beam_cover.v1',status='TRUSTED_PARTIAL_COVER',
        inputs=dict(initial=str(Path(initial_path).resolve())),initial_sha256=sha(initial_path),
        global_beam_certificate_digest=engine.binding,global_beam_source_hashes=engine.certificate['source_hashes'],
        strict_native_beam_lower=str(engine.lower),closed_outer_lower=float(engine.lower),
        binding=initial['binding'],contractor_arithmetic_replayed=True,global_recovery_proved=False,
        trust_scope='Exact global native beam theorem and inherited full-cover replay',
        processed_cells=len(initial['frontier']),excluded_leaves=len(excluded),excluded_ids=excluded,
        changed_cells=changed,frontier_count=len(frontier),frontier_empty=not frontier,
        next_id=initial['next_id'],remaining_prior_volume_fraction=str(volume),remaining_prior_volume_float=float(volume),
        volume_interpretation='Geometric coverage diagnostic, not probability or recovery confidence',
        native_prior_hex=initial['native_prior_hex'],target_hex=initial['target_hex'],frontier=frontier)

def verify(path,ancestors=()):
    path=Path(path)
    if path.resolve() in ancestors:raise ValueError('Cyclic global-beam provenance')
    saved=json.loads(path.read_text())
    if saved['schema']!='risley.exact_global_beam_cover.v1':raise ValueError('Wrong global-beam schema')
    initial_path=local(saved['inputs']['initial'])
    initial=verified_initial(initial_path,(*ancestors,path.resolve()))
    return assemble(initial_path,initial)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    initial=verified_initial(a.initial)
    result=assemble(a.initial,initial)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    assert same_checkpoint(result,json.loads(a.output.read_text()))
    write_frontier(a.output.with_suffix('.frontier.tsv'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('frontier','excluded_ids','binding','native_prior_hex','target_hex','global_beam_source_hashes')},indent=2))
