"""Save a bounded derivative proof checkpoint without losing pending cells."""
from pathlib import Path
import argparse,json
import second_face_x_monotonicity as proof

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',type=Path)
    p.add_argument('--seconds',type=float,default=55);p.add_argument('--nodes',type=int,default=65535)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((proof.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    resume=json.loads(a.resume.read_text()) if a.resume else None
    result=proof.build(record,max_nodes=a.nodes,seconds=a.seconds,resume=resume)
    a.output.write_text(json.dumps(proof.plain(result),indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:proof.plain(result[k]) for k in ('status','visited_nodes','positive_leaves','nonphysical_leaves','pending_count','closed_auxiliary_fraction','last_build_seconds','complete','global_recovery_proved')}),flush=True)
