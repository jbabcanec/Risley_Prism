"""Inventory the ordered signed-prefix continuation."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
paths=[p for p in HERE.iterdir() if p.is_file() and (p.name.startswith('prefix_amplitude') or p.name=='check_prefix_amplitude.py') and p.name!='prefix_amplitude_MANIFEST.json']
(HERE/'prefix_amplitude_MANIFEST.json').write_text(json.dumps(dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
    active_processes=False,global_recovery_proved=False),indent=2)+'\n')
print(json.dumps(dict(files=len(paths))))
