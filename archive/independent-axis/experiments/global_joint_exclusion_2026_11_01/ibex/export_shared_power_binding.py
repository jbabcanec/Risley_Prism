"""Canonical original-DAG node bindings for the five-variable power projection."""
from pathlib import Path
import json,argparse
import shared_power_native_graph as graph


def render(path):
    metadata=json.loads(path.with_suffix('.json').read_text())
    first=18+int(next(r.split()[1] for r in path.read_text().splitlines() if r.startswith('CONSTANTS ')))
    def node(name):
        if not name.startswith('e') or not name[1:].isdigit():raise ValueError('Unexpected node name')
        return first+int(name[1:])
    bindings=metadata['shared_power_bindings'];stages={(r['sample'],r['axis'],r['prism']):r for r in metadata['stage_bindings']}
    rotors={(r['sample'],r['prism']):r for r in metadata['rotor_bindings']}
    names=list(bindings[0]['screen_powers'])+[next(r['screen_beam'] for r in bindings if r['axis']==axis) for axis in (0,1)]
    rows=['RISLEY_SHARED_POWER_V1 '+str(len(bindings)),' '.join(str(node(n)) for n in names)]
    for r in bindings:
        k,axis=r['sample'],r['axis'];last=stages[k,axis,2]
        if r['screen_powers']!=names[:3] or r['screen_beam']!=names[3+axis]:raise ValueError('Non-shared optical powers')
        row=[axis,*[node(n) for n in (last['position'],last['v'],r['terminal_upstream'],r['screen_horizontal'])]]
        for j in range(3):row.extend((node(rotors[k,j]['cosine' if axis==0 else 'sine']),node(r['corrections'][j])))
        rows.append(' '.join(map(str,row)))
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not graph.verify(a.graph):raise ValueError('Canonical physical graph failed')
    a.output.write_text(render(a.graph),encoding='utf8',newline='\n')
    print(graph.sha(a.output))
