"""Stable exporter and verifier for completed necessary native group inputs."""
from pathlib import Path
import argparse,json
import current_native_group_selection as selection
from check_sampled_sign_cones import encode,decode


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=4);p.add_argument('--output',type=Path,required=True);p.add_argument('--verify-existing',action='store_true');a=p.parse_args()
    if a.verify_existing:
        proof=decode(json.loads((a.output/'selection.json').read_text()))
        if proof['count']!=a.count or not selection.verify(proof):raise ValueError('Existing selection does not reconstruct')
    else:
        if a.output.exists():raise FileExistsError(a.output)
        proof=selection.build(a.count);assert selection.verify(proof);a.output.mkdir()
        (a.output/'selection.json').write_text(json.dumps(proof,default=encode,indent=2)+'\n')
        for group in proof['groups']:
            (a.output/f"group_{group['id']}.tsv").write_text(selection.root_text(group),encoding='utf8',newline='\n')
            (a.output/f"group_{group['id']}.union.tsv").write_text(selection.union_text(group),encoding='utf8',newline='\n')
    for group in proof['groups']:
        if (a.output/f"group_{group['id']}.tsv").read_text()!=selection.root_text(group) or (a.output/f"group_{group['id']}.union.tsv").read_text()!=selection.union_text(group):raise ValueError('Group request or member union differs')
    report=dict(status='VERIFIED_NECESSARY_NATIVE_GROUP_EXPORT',groups=a.count,members=[g['member_count'] for g in proof['groups']],
        selection_sha256=selection.current.completed.sha(a.output/'selection.json'),source_sha256=selection.current.completed.sha(__file__),
        existing_files_only_verified=a.verify_existing,global_recovery_proved=False)
    path=a.output/'export_validation.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
