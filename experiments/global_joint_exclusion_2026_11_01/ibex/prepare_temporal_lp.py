"""Prepare three observation-selected native cells for the temporal LP control."""
from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(HERE))
from linear_probe import save
import temporal_lp_selection as selection
import normalized_temporal_native_graph as graph

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 target=HERE/'temporal_lp3';target.mkdir(exist_ok=True)
 selected=selection.build_selection([
  dict(id=1,fine_key=1996374615,phase=32),
  dict(id=2,fine_key=16844513800,phase=31),
  dict(id=3,fine_key=1971505980,phase=5),
 ],beam_clip=True)
 validation=selection.verify_selection(selected)
 canonical=HERE/'normalized_temporal/graph_12_matched.tsv'
 if not graph.verify(canonical):raise ValueError('Temporal graph does not freshly rederive')
 path=target/'requests.tsv'
 if path.exists():raise FileExistsError(path)
 lines=['RISLEY_IBEX_REPLAY_V1 '+str(len(selected['cells']))]
 for cell in selected['cells']:
  lines.append(str(cell['id'])+' 1 '+' '.join(float(x).hex() for pair in cell['box'] for x in pair))
 path.write_text('\n'.join(lines)+'\n')
 save(target/'selection.json',selected)
 save(target/'selection_validation.json',validation)
 save(target/'preparation.json',dict(graph_sha256=sha(canonical),graph_metadata_sha256=sha(canonical.with_suffix('.json')),
  selection_sha256=sha(target/'selection.json'),request_sha256=sha(path),source_sha256=sha(Path(__file__)),
  choices=selected['choices'],global_recovery_proved=False))
 print(json.dumps(dict(cells=len(selected['cells']),requests_sha256=sha(path),graph_sha256=sha(canonical))),flush=True)
if __name__=='__main__':main()
