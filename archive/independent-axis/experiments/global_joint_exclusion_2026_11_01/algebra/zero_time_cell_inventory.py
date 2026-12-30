"""Inventory the monotone cell oracle and its exact replay evidence."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
names=('probe_zero_time_cell.py','check_zero_time_cell_guard.py','check_zero_time_beam_only.py')
paths=[p for p in HERE.iterdir() if p.is_file() and (p.name in names or p.name.startswith('zero_time_cell')) and p.name!='zero_time_cell_MANIFEST.json']
(HERE/'zero_time_cell_MANIFEST.json').write_text(json.dumps(dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
    active_processes=False,global_recovery_proved=False),indent=2)+'\n')
print(json.dumps(dict(files=len(paths))))
