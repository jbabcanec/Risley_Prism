"""Same verified five-variable projection, for a canonical observation subset."""
from pathlib import Path
import hashlib
import make_shared_power_lp_source as previous
HERE=Path(__file__).resolve().parent


def make():
    source=previous.make()
    old='if(tag!="RISLEY_SHARED_POWER_V1"||count!=400)return false;'
    new='if(tag!="RISLEY_SHARED_POWER_V1"||count<1||count>400)return false;'
    if source.count(old)!=1:raise ValueError('Projection parser changed')
    return source.replace(old,new)


if __name__=='__main__':
    path=HERE/'shared_power_lp_subset_cover.cpp'
    if path.exists():raise FileExistsError(path)
    path.write_text(make(),encoding='utf8',newline='\n');print(hashlib.sha256(path.read_bytes()).hexdigest())
