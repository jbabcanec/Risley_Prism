"""Sequential bounded runtime comparison on an identical saved512-cell selection."""
from pathlib import Path
import subprocess,sys
HERE=Path(__file__).resolve().parent
BINARY=HERE/'binaries/960c2108d935395948adbcf29bcf4a1eeee9bdc3f5278db34abff11c75593bdc'
cases=(('beam_repeat','zero_time_beam',3,'graph_12_t0cell_v2.tsv'),
       ('full_t0','zero_time',1,'graph_12_t0cell_v2.tsv'),
       ('temporal_hc4','hc4',1,'graph_12_t0cell_v2.tsv'),
       ('temporal_3bcid','3bcid_stateless',1,'graph_12_t0cell_v2.tsv'),
       ('prefix_hc4','hc4',1,'graph_12_prefix.tsv'),
       ('beam_temporal','zero_time_beam_then_hc4',1,'graph_12_t0cell_v2.tsv'))
for name,strategy,rounds,graph in cases:
    command=[sys.executable,str(HERE/'build_run.py'),'--binary',str(BINARY),'--graph',str(HERE/graph),
        '--mode','replay','--resume',str(HERE/f'survivor_probe_{rounds}.tsv'),'--strategy',strategy,
        '--slices','10','--seconds','20','--output',str(HERE/f'survivor_{name}.json')]
    subprocess.run(command,check=True,timeout=40)
