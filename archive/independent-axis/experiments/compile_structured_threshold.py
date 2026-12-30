"""One capped exact eight-root threshold compilation; no optical evaluation."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'experiments/results/decision_2026_09_16'
STEM='structured_threshold'


def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'risley_lattice'/f'{name}.py')
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module
    spec.loader.exec_module(module); return module


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def worker():
    output=FOLDER/f'{STEM}.json'; target=FOLDER/f'{STEM}.polynomial.json.gz'
    if output.exists() or target.exists(): raise FileExistsError('Preserve previous attempt')
    base=load('exact_optical_predicate'); generic=load('exact_optical_axis')
    simplify=load('exact_sign_simplify'); axis=load('exact_threshold_axis')
    paths=['risley_lattice/exact_optical_predicate.py','risley_lattice/exact_optical_axis.py',
           'risley_lattice/exact_sign_simplify.py','risley_lattice/exact_threshold_axis.py',
           'experiments/compile_structured_threshold.py']
    sources={path:digest(ROOT/path) for path in paths}; started=time.monotonic()
    c=base.Circuit(max_nodes=500000,seconds=42); relation=axis.axis_relation(c)
    compiler=simplify.SimplifyingSignCompiler(c); stage='physical guards'
    try:
        predicates=[(name,compiler.sign(expression),accepted) for name,expression,accepted in relation['guards']]
        stage='structured comparison'
        comparison=axis.comparison_sign(compiler,relation)
        predicates.append(('threshold-comparison',comparison,(-1,0,1)))
        stage='root-free export'
        result=axis.export_sign_predicates(compiler,predicates)
        result.update(source_hashes=sources,template_contract=generic.full_record_template_contract(),
            comparison_sign_node=comparison,radical_count=8,full18_prior_required=True,prior_specialized=True,
            required_domain=relation['required_domain'],radial_nodes=relation['radial_nodes'],
            nontrivial_physical_guards=relation['nontrivial_physical_guards'],
            eliminated_last_exit_root=True,
            guard_reduction_proof='paper/EXACT_SIMPLIFICATION_LEMMAS.md',
            threshold_elimination_proof='paper/STRUCTURED_THRESHOLD_ELIMINATION.md')
        data=gzip.compress(json.dumps(result,default=base.exact_json,separators=(',',':')).encode(),mtime=0)
        target.write_bytes(data)
        report=dict(complete=True,**result['stats'],output_file=target.name,
                    output_sha256=digest(target),compressed_bytes=len(data))
    except (base.ConstructionLimit,RecursionError) as exc:
        report=dict(complete=False,reason=type(exc).__name__+': '+str(exc),stopped_stage=stage)
    report.update(seconds=time.monotonic()-started,source_hashes=sources,radical_count=relation['radical_count'],
        constructed_arithmetic_nodes=len(c.nodes),constructed_sign_nodes=len(compiler.nodes),
        max_arithmetic_nodes=500000,internal_time_limit_seconds=42,
        optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0,observation_data_used=False)
    output.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report),flush=True)


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    if '--worker' in sys.argv: worker(); return
    output=FOLDER/f'{STEM}.supervisor.json'
    if output.exists() or (FOLDER/f'{STEM}.json').exists(): raise FileExistsError('Preserve prior attempt')
    started=time.monotonic()
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker'],cwd=ROOT,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    timed_out=False
    try: stdout,stderr=child.communicate(timeout=55)
    except subprocess.TimeoutExpired:
        timed_out=True; child.kill(); stdout,stderr=child.communicate()
    (FOLDER/f'{STEM}.stdout.log').write_text(stdout)
    (FOLDER/f'{STEM}.stderr.log').write_text(stderr)
    report=dict(timed_out=timed_out,exit_code=child.returncode,seconds=time.monotonic()-started,
                wall_clock_limit_seconds=55,optical_forward_evaluations=0,inverse_optimizer_calls=0,archive_records_read=0)
    output.write_text(json.dumps(report,indent=2)+'\n')
    if timed_out and not (FOLDER/f'{STEM}.json').exists():
        (FOLDER/f'{STEM}.json').write_text(json.dumps(dict(complete=False,reason='External55secondwatchdog',**report),indent=2)+'\n')
    print(stdout,end=''); print(stderr,end='',file=sys.stderr); print(json.dumps(report))
    if timed_out or child.returncode: raise SystemExit(1)


if __name__=='__main__': main()
