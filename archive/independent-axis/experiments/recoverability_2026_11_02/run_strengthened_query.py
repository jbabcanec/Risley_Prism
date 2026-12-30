"""One supervised full-record proof query; no numerical reconstruction."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.recoverability import _authenticate_query, _attach_necessary_cuts, _reduce_query, _authenticated_status
from risley_lattice.recoverability_query import build_ambiguity_query, build_feasibility_query
from risley_lattice.recoverability_prior_cuts import prepare_necessary_speed_cuts
from risley_lattice.recoverability_backend import solve_smt2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=int,default=300)
    parser.add_argument('--kind',choices=('ambiguity','feasibility'),default='ambiguity')
    parser.add_argument('--separator',choices=('outer','inner','exact'),default='outer')
    args = parser.parse_args()
    data = json.loads(args.record.read_text(encoding='utf-8-sig'))
    if data.get('model')!='independent_axis' or data.get('clock')!='ideal_k_over_20':
        parser.error('Expected independent_axis and exact k/20 clock')
    args.output.mkdir(parents=True,exist_ok=False)
    y = tuple(tuple(F(v) for v in row) for row in data['positions'])
    noise = F(data['eta']); tol = (F(1,1000),)*18
    separator = None if args.kind=='feasibility' else args.separator
    began=time.monotonic()
    query = (build_feasibility_query(y,eta=noise) if args.kind=='feasibility' else
             build_ambiguity_query(y,eta=noise,tolerance=tol,separator=separator))
    _authenticate_query(query,y,noise,tol,args.kind,separator)
    prepared=prepare_necessary_speed_cuts(y,eta=noise)
    _attach_necessary_cuts(query,prepared,y,noise)
    _reduce_query(query)
    _authenticate_query(query,y,noise,tol,args.kind,separator)
    (args.output/'query.smt2').write_text(query['smt2'],encoding='utf8')
    (args.output/'query.json').write_text(json.dumps({k:v for k,v in query.items() if k!='smt2'},indent=2),encoding='utf8')
    print(json.dumps(dict(event='compiled',seconds=time.monotonic()-began,
        query_sha256=query['query_sha256'],bytes=len(query['smt2'].encode()),
        lifted_real_variables=query['metadata']['circuit_reduction']['resulting_lifted_real_variables'],
        data_cut_status=prepared.status,kind=args.kind,separator=separator)),flush=True)
    reply=solve_smt2(query['smt2'],model_names=query['model_names'],
        timeout_ms=max(1,(args.seconds-10)*1000),hard_wall_seconds=args.seconds,memory_mb=2048)
    status=_authenticated_status(query,reply)
    result=dict(accepted_status=status,kind=args.kind,separator=separator,
        source_record_sha256=hashlib.sha256(args.record.read_bytes()).hexdigest(),
        query_sha256=query['query_sha256'],backend=reply,
        interpretation=(query['metadata']['sat_interpretation'] if status=='sat' else
                        query['metadata']['unsat_interpretation'] if status=='unsat' else
                        'No decision: this resource-limited result proves neither recoverability nor impossibility.'),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(dict(event='finished',status=status,reason=reply.get('reason'),
        process_seconds=reply.get('process_seconds'),phase_events=reply.get('phase_events'))),flush=True)


if __name__=='__main__':
    main()
