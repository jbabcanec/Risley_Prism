"""Read compact source-matched progress for a generated optical instance."""
import argparse
import hashlib
import json
from pathlib import Path
from check_closed_optical_recovery import ROOT,EVIDENCE,passed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=EVIDENCE/'p3_native_instance.json')
    args=parser.parse_args()
    data=json.loads(args.instance.read_text());prefix=data.get('prefix','P2Seven')
    groups=dict(matrix=[prefix+f'Matrix{i:02d}'for i in range(len(data['C']))],
                optical_boxes=[r['box']['module']for r in data['records']],
                optical_points=[r['point']['module']for r in data['records']])
    run_list=EVIDENCE/(prefix+'_run_modules.json')
    if run_list.exists():groups['run_optical']=json.loads(run_list.read_text())
    progress={name:dict(passed=sum(passed(m)for m in modules),total=len(modules))
              for name,modules in groups.items()}
    complete=total=0
    for modules in groups.values():
        for module in modules:
            sources=sorted((ROOT/'formal/Risley').glob(module+'Part*.lean'))+[ROOT/'formal/Risley'/(module+'.lean')]
            report=EVIDENCE/(module+'.json')
            try:entries=json.loads(report.read_text())if report.exists()else []
            except json.JSONDecodeError:entries=[]  # A compiler may be updating it.
            entries={entry['file']:entry for entry in entries}
            for path in sources:
                total+=1;item=entries.get(str(path.relative_to(ROOT)))
                if item and item['exit_code']==0 and item['source_copy_matches'] and not item.get('rejected_axiom_found',False) and item.get('dependencies_unchanged',True) and item['sha256']==hashlib.sha256(path.read_bytes()).hexdigest():
                    complete+=1
    progress['compilation_units']=dict(passed=complete,total=total)
    progress['closed_recovery_report_exists']=(EVIDENCE/(prefix+'_closed.json')).exists()
    progress['closed_computed_report_exists']=(EVIDENCE/(prefix+'_computed_closed.json')).exists()
    print(json.dumps(progress))


if __name__=='__main__':main()
