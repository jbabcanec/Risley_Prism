"""Account for every input and replay witnesses via full interval AD."""
from lisa_failure_probe import *
from risley_lattice.fmodel import forward_iv
from risley_lattice.ivx import MarginError, msub, ihi, ilo


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=json.loads((args.directory/'manifest.json').read_text())
    input_rows=load_rows(manifest['input']);rows=load_rows(args.directory/'cases.jsonl')
    assert len(rows)==manifest['selected_count']==len(input_rows)
    expected={(r['seed0'],r['case']) for r in input_rows}
    actual={(r['seed0'],r['case']) for r in rows}
    assert len(actual)==len(rows) and actual==expected
    assert not any('runtime_error' in r for r in rows)
    for name,digest in manifest['source_hashes'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    assert hashlib.sha256(Path(manifest['input']).read_bytes()).hexdigest()==manifest['input_sha256']
    statuses=Counter(r['physical']['status'] for r in rows)
    checked=[]
    for status in sorted(statuses):
        candidates=sorted([r for r in rows if r['physical']['status']==status],
            key=lambda r:hashlib.sha256(f"independent-replay:{r['case']}".encode()).hexdigest())[:24]
        for r in candidates:
            truth=np.asarray(r['truth']);y=vec2pat(truth,1600,80.)
            if status=='proved_violation':
                try:forward_iv(truth,np.zeros(18),1600,80.)
                except MarginError as error:
                    assert error.proved_violation and error.certified_upper<0
                    assert error.name==r['physical']['condition']
                    assert error.certified_upper==r['physical']['upper']
                    assert error.sample_index==r['physical']['sample']
                else:raise AssertionError(('physical violation did not replay',r['case']))
                checked.append(dict(case=r['case'],kind='proven violation'));continue
            if status!='certified_admissible':continue
            for w in r.get('witnesses',[]):
                a=np.asarray(w['a']);b=np.asarray(w['b']);c=w['certificate']
                assert np.all(a>=LO) and np.all(a<=HI) and np.all(b>=LO) and np.all(b<=HI)
                fa,ra,_,_,_=forward_iv(a,np.zeros(18),1600,80.)
                fb,rb,_,_,_=forward_iv(b,np.zeros(18),1600,80.)
                observation_bounds=[]
                for f,rad in [(fa,ra),(fb,rb)]:
                    dm,dr=msub(f,rad,y.ravel(),0.)
                    observation_bounds.append(float(np.max(ihi(abs(dm),dr))))
                assert max(observation_bounds)<=c['actual_observation_eta']
                dm,dr=msub(fa,ra,fb,rb)
                assert float(np.max(ihi(abs(dm),dr)))<=c['separation_upper']
                dm,dr=msub(a,0.,b,0.)
                lower=np.maximum(0.,np.nextafter(.5*np.maximum(0.,ilo(abs(dm),dr)),-np.inf))
                assert np.all(np.asarray(c['coordinate_floors'])<=lower)
            checked.append(dict(case=r['case'],kind='full AD endpoint replay',witnesses=len(r.get('witnesses',[]))))
    report=dict(total=len(rows),unique=len(actual),all_input_cases_accounted_for=True,
        runtime_errors=0,source_and_input_hashes_match=True,physical_statuses=dict(statuses),replays=checked,
        replay_scope='Same interval primitives/trace, full 18-seed AD path instead of zero-seed endpoint path')
    with args.output.open('x',encoding='utf-8') as out:json.dump(report,out,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='replays'}),flush=True)

if __name__=='__main__':main()
