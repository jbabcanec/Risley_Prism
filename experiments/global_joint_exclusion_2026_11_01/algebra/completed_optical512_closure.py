"""Current full dependency closure for two literal completed optical lemmas.

Cold validation reconstructs the old gates and their native foundations. It
also collects nested source/artifact maps from every referenced JSON proof
and input manifest. Every subsequent call rehashes that entire closure; no
same-record auxiliary file is permitted to escape the warm-cache guard.
"""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json
import directed_output_magnitude_v4 as upper
import directed_signed_output_magnitude_v2 as signed
from native_direction_caps import ROOT,HERE,digest

UPPER_PATH=HERE/'directed_magnitude_v4_proved/optical_certificate.json'
UPPER_SUMMARY=HERE/'directed_magnitude_v4_proved/summary.json'
SIGNED_PATH=HERE/'directed_signed_magnitude_v2_proved/optical_certificate.json'
SIGNED_SUMMARY=HERE/'directed_signed_magnitude_v2_proved/summary.json'
UPPER_SHA='84114e13c6706c41f21f6f6e43810c261646d6cbc3ecaa8f31539b1eef4f3f19'
SIGNED_SHA='e1768d1560d8a51034ebdd38476766cfd211c4334443ff54bc476a0c0a1fcacb'
PINS=((UPPER_PATH,UPPER_SHA),(UPPER_SUMMARY,'739f857a8aae1842b3f036fd910d87cde93594da33057fb5e4d194b0fa6a413d'),
      (SIGNED_PATH,SIGNED_SHA),(SIGNED_SUMMARY,'314fa92c94f0a3d7eac4cb34c48b4d35ee15b4d1f09b909db8fac205f618b027'),
      (Path(upper.__file__),'91024a74f42de689f896ad3f1d1b983752eb41770a5d1f95b625ef3e37cbf02c'),
      (Path(signed.__file__),'e5f44aa74fd8193ef33aa3460fdd731a21c43e2eafe055d46b1e9e82ff4cd759'))
_CACHE={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def resolve(name):return ROOT/str(name).replace('\\','/')


def check(closure):
    for name,h in closure.items():
        if sha(resolve(name))!=h:raise ValueError('Changed optical closure dependency: '+name)


def collect(values,maps=()):
    closure={};pending=[];visited=set()
    def add(name,h):
        name=str(resolve(name).relative_to(ROOT))
        if name in closure and closure[name]!=h:raise ValueError('Conflicting optical closure')
        if name not in closure:
            if sha(resolve(name))!=h:raise ValueError('Changed cold optical dependency: '+name)
            closure[name]=h
            if resolve(name).suffix.lower()=='.json':pending.append(name)
    def visit(value):
        if isinstance(value,dict):
            for k,v in value.items():
                if k=='source_hashes' or k.endswith('artifact_hashes'):
                    if not isinstance(v,dict):raise ValueError('Malformed nested optical map')
                    for name,h in v.items():add(name,h)
                else:visit(v)
        elif isinstance(value,(list,tuple)):
            for v in value:visit(v)
    for mapping in maps:
        for name,h in mapping.items():add(name,h)
    for value in values:visit(value)
    while pending:
        name=pending.pop()
        if name in visited:continue
        visited.add(name);visit(json.loads(resolve(name).read_text()))
    return closure


def verified(record):
    key=digest(record)
    if key in _CACHE:
        stored=_CACHE[key];check(stored['closure']);return deepcopy(stored)
    if any(sha(p)!=h for p,h in PINS):raise ValueError('Changed literal completed optical receipt')
    a=json.loads(UPPER_PATH.read_text());b=json.loads(SIGNED_PATH.read_text())
    expected=((-F(7,2),F(7,2)),)*3+((-F(18),F(18)),)*6+((F(1.3),F(1.8)),)*3+((F(50),F(200)),(F(2),F(15)))+((-F(25),F(25)),)*2+((-F(5),F(5)),)*2
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    for value in (a,b):
        if (value['record_binding']!=key or value['model']!='independent_axis' or value['clock']!='ideal_k_over_20' or
            tuple(tuple(map(F,p)) for p in value['original_prior'])!=expected or F(value['output_strip_abs_upper'])!=radius or
            tuple(map(F,value['partial_caps']))!=(F(512),)*3 or value['global_recovery_proved'] is not False):
            raise ValueError('Completed optical receipt has another native problem')
    if (a['necessary_directed_magnitude_proved'] is not True or b['necessary_signed_magnitude_proved'] is not True or
        tuple(map(F,b['partial_lowers']))!=(F(0),F(0),F(10))):raise ValueError('Wrong completed pointwise lemmas')
    ua=upper.current_key(record);sa=signed.current_key(record)
    if digest(upper.derive(record))!=digest(a) or digest(signed.derive(record))!=digest(b):
        raise ValueError('Cold completed optical foundation reconstruction failed')
    pins={str(p.relative_to(ROOT)):h for p,h in PINS};pins[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    closure=collect((a,b,ua,sa),maps=(pins,ua[-1],sa[-1]))
    # These dependencies caused or would cause genuine stale-cache regressions.
    mandatory=(HERE/'later_partial_lower_v1.py',HERE/'record_order_certificate.py',
        ROOT/'experiments/global_joint_exclusion_2026_11_01/ibex/first_face_upper_v7/cover60.jsonl')
    if any(str(p.relative_to(ROOT)) not in closure for p in mandatory):raise ValueError('Incomplete optical descendant closure')
    check(closure)
    result=dict(upper=a,signed=b,closure=closure,closure_binding=digest(closure),record_binding=key,
        cold_upper_key=ua[0],cold_signed_key=sa[0],all_current_nested_dependencies_checked=True,
        unchanged_first_leaf_replay_repeated=False)
    _CACHE[key]=deepcopy(result);return deepcopy(result)
