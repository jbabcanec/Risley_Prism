"""Numerical LP failure keeps the necessary box and any already verified cuts."""
from pathlib import Path
import hashlib
import make_shared_power_lp_subset_source as previous
HERE=Path(__file__).resolve().parent


def make():
    source=previous.make()
    start='    LPSolver solver(5,2000,1.,1e-9);'
    stop='    return true;\n  }\n};\n\nint main'
    if source.count(start)!=1 or source.count(stop)!=1:raise ValueError('Unexpected power projection method')
    source=source.replace(start,'    try {\n'+start)
    source=source.replace(stop,'    } catch(const LPException&) { /* Numerical proposal failed; retain every compatible point. */ }\n'+stop)
    return source


if __name__=='__main__':
    path=HERE/'shared_power_lp_resilient_cover.cpp'
    if path.exists():raise FileExistsError(path)
    path.write_text(make(),encoding='utf8',newline='\n');print(hashlib.sha256(path.read_bytes()).hexdigest())
