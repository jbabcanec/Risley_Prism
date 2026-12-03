"""Read-only audit sources at the commit declared by the pinned IBEX package."""
from pathlib import Path
import hashlib,json,urllib.request
HERE=Path(__file__).resolve().parent;DEST=HERE/'upstream_audit';DEST.mkdir(exist_ok=True)
commit='352eeeb2345fb2b7a7ec248b44770d8cdc4a5d67'
api='https://api.github.com/repos/ibex-team/ibex-lib/git/trees/'+commit+'?recursive=1'
request=urllib.request.Request(api,headers={'User-Agent':'Risley-local-proof-audit'})
tree=json.loads(urllib.request.urlopen(request,timeout=30).read())
paths=[x['path'] for x in tree['tree'] if x['type']=='blob' and
       ('LPSolver' in x['path'] or 'CtcPolytopeHull' in x['path'] or 'LinearizerXTaylor' in x['path'])
       and x['path'].endswith(('.cpp','.h','.cpp.in','.h.in')) and 'tests/' not in x['path']]
manifest=[]
for name in paths:
    url='https://raw.githubusercontent.com/ibex-team/ibex-lib/'+commit+'/'+name
    data=urllib.request.urlopen(url,timeout=30).read();path=DEST/name.replace('/','__')
    path.write_bytes(data)
    manifest.append(dict(source=name,url=url,file=path.name,sha256=hashlib.sha256(data).hexdigest()))
(DEST/'manifest.json').write_text(json.dumps(dict(commit=commit,files=manifest),indent=2)+'\n')
print(json.dumps(dict(commit=commit,paths=paths),indent=2),flush=True)
