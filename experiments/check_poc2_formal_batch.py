"""Bounded parallel compiler processes for independent optical certificates."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numeric',action='store_true')
    parser.add_argument('--instance',type=Path,default=ROOT/'experiments/results/lean_2026_09_29/p2_seven_instance.json')
    parser.add_argument('--workers',type=int)
    parser.add_argument('--memory',type=int,default=4096)
    parser.add_argument('--skip',action='append',default=[])
    parser.add_argument('--run-proof-list',type=Path)
    args=parser.parse_args()
    if args.run_proof_list:
        if args.numeric:parser.error('--numeric and --run-proof-list select different batches')
        modules=json.loads(args.run_proof_list.read_text())
    else:
        data=json.loads(args.instance.read_text())
        if args.numeric:
            from check_closed_optical_recovery import passed
            if not passed(data.get('prefix','P2Seven')+'Numbers'):
                raise SystemExit('Compile the Numbers module successfully before its matrix rows.')
            modules=[f'{data.get("prefix","P2Seven")}Matrix{i:02d}'for i in range(len(data['C']))]
        else:
            # The original first box is checked before its batch.
            modules=[item[k]['module']for item in data['records']for k in ('box','point')
                     if item[k]['module']!='P2SevenS000A0Box']
    modules=[module for module in modules if module not in args.skip]
    def compile_module(module):
        result=subprocess.run([sys.executable,str(ROOT/'experiments/check_lean_generated.py'),
            module,'--memory',str(args.memory),'--resume'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
        return module,result.returncode,result.stdout+result.stderr
    failed=[]
    with ThreadPoolExecutor(max_workers=args.workers or (2 if args.numeric else 3)) as pool:
        for future in as_completed([pool.submit(compile_module,module)for module in modules]):
            module,code,log=future.result()
            print(module,'PASS'if code==0 else 'FAIL',flush=True)
            if code:
                failed.append(module)
                print(log[-6000:],flush=True)
    print(json.dumps(dict(failed=failed,checked=len(modules))),flush=True)
    raise SystemExit(bool(failed))


if __name__=='__main__':main()
