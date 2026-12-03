"""Inventory the new native-cut evidence without another solver query."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
names=('native_signed_cone.py','check_native_signed_cone.py','amplitude_tradeoff.py','check_amplitude_tradeoff.py')
paths=[p for p in HERE.iterdir() if p.is_file() and (p.name in names or p.name.startswith(('native_cone_','native_cuts_','amplitude_'))) and p.name!='native_cuts_MANIFEST.json']
report=dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
    all_new_evidence_is_independent_axis=True,paper_edited=False,global_recovery_proved=False)
(HERE/'native_cuts_MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(files=len(paths))))
