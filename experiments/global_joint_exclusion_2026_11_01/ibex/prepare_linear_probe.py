from amplitude_phase import *
from fine_native_probe import requests
OUT=HERE/'linear_relaxation';OUT.mkdir(exist_ok=True)
source=HERE/'fine_native/selection.json';full=json.loads(source.read_text())['cells'];indices=tuple(32+64*j for j in range(8));chosen=[full[i] for i in indices]
requests(OUT/'requests.tsv',chosen)
save(OUT/'selection.json',dict(cells=chosen,indices_in_uniform512=indices,parent_selection_sha256=sha(source),
 selection='Eight uniformly spaced strata representatives from the fixed512 no-truth selection',
 candidate_or_truth_used=False,all_unselected_cells_preserved=True,source_sha256=sha(Path(__file__)),global_recovery_proved=False))
print(json.dumps(dict(cells=8,ids=[r['id'] for r in chosen])),flush=True)
