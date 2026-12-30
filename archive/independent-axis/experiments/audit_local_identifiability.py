"""Verify full population accounting and replay the local-injectivity proofs."""
from lisa_failure_probe import *
from risley_lattice.fmodel import forward_iv
from risley_lattice.certify_det import _box_E
from risley_lattice.certify_det2 import beta_weighted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();base=ROOT/'experiments/results/lisa_2026_09_10'
    source=base/'local_identifiability_all.jsonl'
    expected={r['case'] for r in load_rows(base/'classification_all/cases.jsonl') if r['physical']['status']=='certified_admissible'}
    records=load_rows(source);ids=[r['case'] for r in records]
    assert len(ids)==len(set(ids)) and set(ids)==expected
    weighted={r['case']:r for r in json.loads((base/'local_identifiability_weighted.json').read_text())}
    needed={r['case'] for r in records if r['explicit_box'] is None}
    assert set(weighted)==needed
    for r in records:
        box=r['explicit_box']
        assert (box is not None and box['beta']<1) or (r['case'] in weighted and weighted[r['case']]['beta']<1)
    selected=sorted(records,key=lambda r:hashlib.sha256(f"local-proof-audit:{r['case']}".encode()).hexdigest())[:16]
    selected.extend(r for r in records if r['case'] in needed)
    replays=[]
    for r in selected:
        x=np.array(r['center']);_,_,J,_,_=forward_iv(x,np.zeros(18))
        C=np.linalg.pinv(J*RG,rcond=1e-16)
        assert hashlib.sha256(C.tobytes()).hexdigest()==r['preconditioner_sha256']
        if r['case'] in weighted:
            original=weighted[r['case']];rad=np.array(original['r_scaled']);w=np.array(original['weights'])
        else:
            original=r['explicit_box'];rad=np.full(18,original['scaled_radius']);w=np.ones(18)
        E,_,margins=_box_E(C,abs(C),x,rad,np.ones(200,bool),400)
        beta=beta_weighted(E,w)
        assert beta<1 and abs(beta-original['beta'])<1e-12
        replays.append(dict(case=r['case'],beta=beta,weighted=r['case'] in needed))
    output=dict(total=len(records),all_admissible_cases_accounted_for=True,
        unique=True,explicit_injective_boxes=len(records),weighted_cases=sorted(needed),
        original_unweighted_boxes=sum(r['explicit_box'] is not None for r in records),
        original_point_rank_pass=sum(r['point_full_rank'] for r in records),
        no_runtime_errors=all('runtime_error' not in r for r in records),
        replays=replays,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        weighted_sha256=hashlib.sha256((base/'local_identifiability_weighted.json').read_bytes()).hexdigest(),
        scope='Every admissible synthetic truth has an explicit locally injective box; not global uniqueness or blind recovery')
    args.output.write_text(json.dumps(output,indent=2));print(json.dumps(output),flush=True)


if __name__=='__main__':main()
