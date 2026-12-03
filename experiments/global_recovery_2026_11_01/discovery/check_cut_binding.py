"""Bounded exact source-binding controls for observation-derived cuts."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from risley_lattice.exact_smt_graph import export_graph
from record_cuts import assertions


def refused(call):
    try:
        call()
    except ValueError:
        return True
    raise AssertionError("Invalid cut source was accepted")


if __name__ == "__main__":
    record = json.loads((HERE/"record.json").read_text())
    certificate = json.loads((HERE/"record_cuts.json").read_text())
    y = [[F(v) for v in row] for row in record["positions"]]
    eta = F(record["eta"])
    indices = (0, 1, 2)
    graph = export_graph(indices, observations={k:y[k] for k in indices},
                         eta=eta, prefix="cutcheck_")
    meta = graph["metadata"]
    full = assertions(certificate, meta, eta, source_observations=y)
    subset = assertions(certificate, meta, eta)
    assert full["collective_cut_added"] and not subset["collective_cut_added"]
    altered = deepcopy(certificate)
    altered["root_margin_ports"][0]["third_normalized_E_lower"] = "1"
    wrong_record = deepcopy(y)
    wrong_record[-1][0] += 1
    wrong_observation = deepcopy(y)
    wrong_observation[0][0] += 1
    wrong_graph = export_graph(indices,
        observations={k:wrong_observation[k] for k in indices}, eta=eta)
    larger_allowance_graph = export_graph(indices,
        observations={k:y[k] for k in indices}, eta=10*eta)
    altered_source = deepcopy(meta)
    source_name = next(iter(altered_source["source_hashes"]))
    altered_source["source_hashes"][source_name] = "0"*64
    checks = dict(
        tampered_bound_refused=refused(lambda: assertions(altered, meta, eta)),
        wrong_full_record_refused=refused(lambda: assertions(certificate, meta,
            eta, source_observations=wrong_record)),
        wrong_sample_observation_refused=refused(lambda: assertions(certificate,
            wrong_graph["metadata"], eta, source_observations=y)),
        wrong_eta_argument_refused=refused(lambda: assertions(certificate,
            meta, 10*eta)),
        larger_actual_graph_allowance_refused=refused(lambda: assertions(certificate,
            larger_allowance_graph["metadata"], eta, source_observations=y)),
        altered_graph_source_refused=refused(lambda: assertions(certificate,
            altered_source, eta)))
    result = dict(checks=checks, full_assertions=len(full["assertions"]),
        subset_assertions=len(subset["assertions"]),
        full_collective_cut=full["collective_cut_added"],
        subset_collective_cut=subset["collective_cut_added"],
        record_sha256=hashlib.sha256((HERE/"record.json").read_bytes()).hexdigest(),
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__), HERE/"record_cuts.py")})
    (HERE/"cut_binding_final.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
