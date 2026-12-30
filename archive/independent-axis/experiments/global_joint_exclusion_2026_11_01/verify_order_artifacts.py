"""Replay the existing order theorem and partial original-prior grid cover."""
from pathlib import Path
import json,sys,time
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'algebra'),str(HERE/'ibex'),str(HERE/'spectral')]
import record_order_certificate as theorem
import qualified_order_grid as grid


if __name__=='__main__':
    started=time.perf_counter()
    record=json.loads((theorem.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    order=json.loads((HERE/'algebra/record_order_certificate.json').read_text())
    cover=json.loads((grid.OUT/'certificate.json').read_text())
    if not theorem.verify(record,order):raise ValueError('The complete optical order theorem did not replay')
    if not grid.verify(record,cover):raise ValueError('The partial original-prior grid did not replay')
    print(json.dumps(dict(status='CERTIFIED_PARTIAL_EXCLUSION',
        excluded_grid_cells=cover['excluded_grid_cells'],retained_grid_cells=cover['remaining_grid_cells'],
        total_grid_cells=cover['total_grid_cells'],all18_parameters_unknown=True,
        original_broad_priors_retained=True,global_recovery_proved=False,
        seconds=time.perf_counter()-started)),flush=True)
