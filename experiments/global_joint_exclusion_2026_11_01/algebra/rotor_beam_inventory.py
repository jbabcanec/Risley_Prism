"""Inventory the frozen rotor/beam proof continuation."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
checks=('check_rotor_amplitude.py','check_zero_time_beam.py')
paths=[p for p in HERE.iterdir() if p.is_file() and (p.name in checks or p.name.startswith(('rotor_amplitude_','zero_time_','rotor_beam_'))) and p.name!='rotor_beam_MANIFEST.json']
(HERE/'rotor_beam_MANIFEST.json').write_text(json.dumps(dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
    model='independent_axis',paper_edited=False,global_recovery_proved=False),indent=2)+'\n')
print(json.dumps(dict(files=len(paths))))
