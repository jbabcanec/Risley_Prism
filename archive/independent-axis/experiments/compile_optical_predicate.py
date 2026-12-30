"""Bounded symbolic construction of the universal instantaneous predicate.

No optical forward evaluation, numerical inverse or archived record is used.
The parent enforces a 60-second wall limit on the symbolic worker.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def load_symbolic(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'risley_lattice'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module
_symbolic=load_symbolic('exact_optical_predicate')
Circuit,SignCompiler,ConstructionLimit,exact_json,optical_relation=(_symbolic.Circuit,
    _symbolic.SignCompiler,_symbolic.ConstructionLimit,_symbolic.exact_json,_symbolic.optical_relation)
export_prior=load_symbolic('exact_prior').export_prior

FOLDER = ROOT/'experiments/results/universal_symbolic_2026_09_16'


def save(path,value,compressed=False):
    data = json.dumps(value,default=exact_json,separators=(',',':') if compressed else None,
                      indent=None if compressed else 2,allow_nan=False).encode()
    if compressed: data = gzip.compress(data,mtime=0)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def worker():
    started = time.monotonic()
    c = Circuit(max_nodes=500000,seconds=42)
    relation = optical_relation(c)
    hashes = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
              ['risley_lattice/exact_optical_predicate.py','risley_lattice/exact_prior.py',
               'experiments/compile_optical_predicate.py','paper/EXPLICIT_OPTICAL_RELATION.md',
               'risley_lattice/fmodel.py']}
    radical_path = FOLDER/'instantaneous_optics.radical.json.gz'
    radical_hash = save(radical_path,dict(
        format='exact-homogeneous-optical-circuit-v1',nodes=c.nodes,roots=c.roots,
        relation=relation,source_hashes=hashes,internal_position_variables=0,
        field_divisions=0,strict_transmitted_branch=True,
        inverse_optimizer_calls=0,optical_forward_evaluations=0),True)
    prior_path = FOLDER/'transformed_prior.json'
    prior_hash = save(prior_path,export_prior())
    compiler = SignCompiler(c); completed = []; last_guard = None
    try:
        for name,expression,allowed in relation['guards']:
            last_guard = name
            print(json.dumps(dict(stage='eliminate-guard',guard=name,
                                  arithmetic_nodes=len(c.nodes),seconds=time.monotonic()-started)),flush=True)
            compiler.sign(expression)
            completed.append(name)
        result = compiler.export(relation['guards'])
        result.update(source_hashes=hashes,radical_source_sha256=radical_hash,
                      prior_file=prior_path.name,prior_sha256=prior_hash,
                      prior_must_be_conjoined=True,
                      instantaneous_inputs=sorted(relation['variables']),
                      original_physical_unknowns=18,internal_position_variables=0)
        output = FOLDER/'instantaneous_optics.polynomial.json.gz'
        output_hash = save(output,result,True)
        status = dict(complete=True,output_file=output.name,output_sha256=output_hash,
                      compressed_bytes=output.stat().st_size,**result['stats'])
    except ConstructionLimit as error:
        status = dict(complete=False,reason=str(error),stopped_at_guard=last_guard,
                      partial_guards_are_not_a_complete_predicate=True)
    status.update(seconds=time.monotonic()-started,completed_guards=completed,
                  input_guard_count=len(relation['guards']),radical_count=len(c.roots),
                  constructed_arithmetic_nodes=len(c.nodes),constructed_sign_nodes=len(compiler.nodes),
                  split_cache_entries=len(compiler.splits),source_hashes=hashes,
                  radical_file=radical_path.name,radical_sha256=radical_hash,
                  prior_file=prior_path.name,prior_sha256=prior_hash,
                  optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0)
    save(FOLDER/'construction.json',status)
    print(json.dumps(status),flush=True)


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    if (FOLDER/'construction.json').exists() or (FOLDER/'supervisor.json').exists():
        raise FileExistsError('Symbolic construction evidence exists; preserve it before a new version')
    started = time.monotonic()
    options = {'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
    child = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker'],cwd=ROOT,
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',**options)
    timed_out=False
    try: stdout,stderr = child.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        timed_out=True;child.kill();stdout,stderr=child.communicate()
    (FOLDER/'construction.stdout.log').write_text(stdout,encoding='utf-8')
    (FOLDER/'construction.stderr.log').write_text(stderr,encoding='utf-8')
    save(FOLDER/'supervisor.json',dict(seconds=time.monotonic()-started,
        hard_wall_seconds=60,worker_timed_out=timed_out,exit_code=child.returncode,
        optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0))
    print(stdout[-6000:],end='');print(stderr,end='',file=sys.stderr)
    if child.returncode: raise SystemExit(child.returncode)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    if parser.parse_args().worker:worker()
    else:main()
