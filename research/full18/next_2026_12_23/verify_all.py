"""Clean parallel replay. Rebuild every local theorem from source, once per run."""
import argparse,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'optics'))
import verify_slots
import verify_compression as replay

targets={**verify_slots.TARGETS,
    'LaunchAngles.lean':{'snell_tan_bound','snell_r_tan_bound','snell_q_angles'},
    'LaunchGuard.lean':{'snell_launch_guard'},
    'Kernel.lean':{'tick_mass','tick_mean_mono','quartic_tick_bounds'},
    'Turn.lean':{'band_selection','band_join','turn_floor_zone'},
    'Sort.lean':{'hit_on_one_turn'},
    'Subset.lean':{'subset_lower','subset_exact'},
    'Field.lean':{'field_'+t+str(j) for t in 'DST' for j in range(1,5)}}

def source(name):
    if name in verify_slots.TARGETS:
        return verify_slots.Sources()/name
    return HERE/('gains' if name.startswith('Launch') else '.')/name

def run(root,jobs):
    tools=replay.tool_dir()
    lean=shutil.which('lean',path=str(tools))
    version=subprocess.check_output([lean,'--version'],text=True).strip()
    if 'version 4.33.0,' not in version: raise RuntimeError(version)
    print(version,flush=True)
    cache=Path.home()/'AppData/Local/Temp/WedgeGerms-841aa197d6'
    if not root and (cache/'.lake/build/lib/lean/Mathlib.olean').exists():
        root=cache
    data={k:source(k).read_bytes() for k in targets}
    todo={k:{s+'.lean' for s in re.findall(r'^import (\w+)$',v.decode(),re.M) if s!='Mathlib'}
          for k,v in data.items()}
    done=set()
    count=0
    with tempfile.TemporaryDirectory(prefix='OpticalReplay-') as tmp:
        tmp=Path(tmp)
        with replay.mathlib(root,tmp,tools) as path, ThreadPoolExecutor(jobs) as pool:
            env=dict(os.environ,LEAN_PATH=str(tmp)+os.pathsep+path)
            running={}
            while todo or running:
                for k in list(todo):
                    if len(running)==jobs: break
                    if todo[k]<=done:
                        running[pool.submit(replay.check,lean,source(k),targets[k],tmp,env)]=k
                        del todo[k]
                if not running: raise ValueError(todo)
                for fut in wait(running,return_when=FIRST_COMPLETED).done:
                    count+=fut.result()
                    done.add(running.pop(fut))
            for k,v in data.items():
                if source(k).read_bytes()!=v or (tmp/k).read_bytes()!=v:
                    raise RuntimeError('changed input '+k)
    print('PASS',count,'axiom reports across',len(done),'fresh modules')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mathlib-root',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args()
    run(args.mathlib_root,args.jobs)
