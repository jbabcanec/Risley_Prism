"""Separate actual-X order kernel with audited comparison direction caps.

The transport expansion is inherited byte-for-byte from the frozen normal-
margin kernel. A private globals dictionary supplies the sharper stage
function without mutating either imported source or its module globals.
"""
from fractions import Fraction as F
from pathlib import Path
from types import FunctionType
import argparse,hashlib,json,time
import first_face_x_order_probe as normal
import comparison_direction_caps as comparison

HERE=Path(__file__).resolve().parent;ROOT=normal.ROOT;base=normal.base
CAPS=(F(4,5),F(24,25),F(15,16))
VERTICAL=(F(3,5),F(7,25),F(7,20))


def capped_stage(x,s,n,cap,normal_floor,gain):
    j={F(4,5):0,F(124,125):1,F(1):2}[cap]
    result=normal.stage(x,s,n,CAPS[j],normal_floor,gain)
    result['v']=normal.intersect(result['v'],x.context.interval(VERTICAL[j],1))
    return result


enclosure=FunctionType(normal.enclosure.__code__,dict(normal.enclosure.__globals__,stage=capped_stage),
    'enclosure',normal.enclosure.__defaults__)


def foundations(record,bits=128):
    proof=comparison.derive(record,bits=bits)
    if proof['outgoing_abs_caps']!=CAPS or proof['outgoing_vertical_lowers']!=VERTICAL:
        raise ValueError('Changed comparison direction caps')
    hashes=dict(proof['source_hashes'])
    for path in (Path(__file__),Path(normal.__file__),Path(base.__file__)):
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(source_hashes=hashes,comparison_direction_binding=comparison.digest(proof),
        record_binding=comparison.digest(record),actual_axis=0,qualified_samples=list(range(200)),
        normal_root_closed_lowers=['0','1/6','2/5'],outgoing_abs_caps=list(map(str,CAPS)),
        outgoing_vertical_lowers=list(map(str,VERTICAL)),
        scope='Comparable actual compatible X-record traces and their coordinatewise ordered physical paths')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--nodes',type=int,default=20000);args=ap.parse_args()
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    binding=foundations(record);old=base.enclosure;start=time.perf_counter();base.enclosure=enclosure
    try:report=base.probe(bits=96,node_limit=args.nodes)
    finally:base.enclosure=old
    for name,digest in binding['source_hashes'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed probe source')
    result=dict(status='conditional_X_order_capped_kernel_probe',**binding,probe=report,
        wall_seconds=time.perf_counter()-start,complete_certificate_emitted=False,
        temporal_order_disjunction_proved=False,global_recovery_proved=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],probe=report,wall_seconds=result['wall_seconds'])))


if __name__=='__main__':main()
