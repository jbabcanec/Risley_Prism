"""Second symbolic construction: share one threshold template across axes.

Preserves the earlier limited full-band construction. No model/case evaluation.
"""
import gzip
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'experiments/results/universal_symbolic_2026_09_16'
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'risley_lattice'/f'{name}.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
base=load('exact_optical_predicate');axis=load('exact_optical_axis')


def main():
    output=FOLDER/'axis_construction.json'
    if output.exists():raise FileExistsError('Preserve previous symbolic result')
    start=time.monotonic();c=base.Circuit(max_nodes=500000,seconds=42)
    relation=axis.axis_relation(c);compiler=base.SignCompiler(c)
    guards=relation['guards']+[('threshold-comparison',relation['comparison'],(-1,0,1))]
    completed=[];current=None
    sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
             ['risley_lattice/exact_optical_predicate.py','risley_lattice/exact_optical_axis.py',
              'experiments/compile_optical_axis.py']}
    try:
        for name,expression,allowed in guards:
            current=name
            print(json.dumps(dict(guard=name,nodes=len(c.nodes),seconds=time.monotonic()-start)),flush=True)
            compiler.sign(expression);completed.append(name)
        result=compiler.export(guards)
        result.update(source_hashes=sources,template_contract=axis.full_record_template_contract(),
                      comparison_sign_node=compiler.sign(relation['comparison']),
                      radical_count=9,full18_prior_required=True)
        data=gzip.compress(json.dumps(result,default=base.exact_json,separators=(',',':')).encode(),mtime=0)
        target=FOLDER/'optical_axis.polynomial.json.gz';target.write_bytes(data)
        report=dict(complete=True,**result['stats'],output_file=target.name,
                    output_sha256=hashlib.sha256(data).hexdigest(),compressed_bytes=len(data))
    except base.ConstructionLimit as exc:
        report=dict(complete=False,reason=str(exc),stopped_at_guard=current)
    report.update(seconds=time.monotonic()-start,completed_guards=completed,
                  constructed_arithmetic_nodes=len(c.nodes),constructed_sign_nodes=len(compiler.nodes),
                  source_hashes=sources,optical_forward_evaluations=0,inverse_optimizer_calls=0,
                  archive_records_read=0)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
