"""Exact data-only necessary cuts; no candidate or generation-file access.

Uses the prior-wide independent-axis optical theorems in scan_excursion.py
and output_transmission_margins_2026_09_27.py. All orders remain in the prior.
The normalized-root bounds must be rescaled before use in exact_smt_graph:
E_graph = sqrt(H_before) E_normalized, with
H_before = (1+b_axis**2) product_{i<j}(1+a_i**2)**2.
Thus E_graph**2 >= lower**2 H_before is a necessary polynomial inequality.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from risley_lattice.scan_excursion import certified_radius_on_grid, exclude_small_wedges
from risley_lattice.output_transmission_margins_2026_09_27 import exit_margins_from_amplitude


def plain(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def derive(record):
    if record.get("model") != "independent_axis" or record.get("clock") != "ideal_k_over_20":
        raise ValueError("Expected the declared independent-axis ideal-clock record")
    y = [[F(value) for value in row] for row in record["positions"]]
    eta = F(record["eta"])
    if not y or any(len(row) != 2 for row in y) or eta < 0:
        raise ValueError("Invalid exact observation record")
    excursion = certified_radius_on_grid(y, eta, denominator=1000000)
    ports = []
    for k, row in enumerate(y):
        for axis, observed in zip(("x", "y"), row):
            bounds = exit_margins_from_amplitude(abs(observed)+eta)
            ports.append(dict(sample=k, axis=axis, observation=str(observed),
                              output_abs_upper=str(abs(observed)+eta),
                              second_normalized_E_lower=str(bounds["second_E_lower"]),
                              third_normalized_E_lower=str(bounds["third_E_lower"])))
    sources = [ROOT/"risley_lattice/scan_excursion.py",
               ROOT/"risley_lattice/output_transmission_margins_2026_09_27.py",
               ROOT/"paper/SCAN_EXCURSION_BOUND.md",
               ROOT/"paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md"]
    return dict(model="independent_axis", clock="ideal_k_over_20", n_samples=len(y),
                eta=str(eta), observations=[[str(v) for v in row] for row in y],
                collective_wedge=plain(excursion), root_margin_ports=ports,
                source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                assumptions="original native prior (or its containing rational angular outer prior); transmitted fmodel branch",
                candidate_parameters_read=False, truth_parameters_read=False,
                prism_order_restricted=False, individual_wedge_lower_bound=False,
                parameter_envelopes_computed=False, global_recovery=False)


def rational(value):
    value = F(value)
    numerator = abs(value.numerator)
    body = str(numerator) if value.denominator == 1 else f"(/ {numerator} {value.denominator})"
    return f"(- {body})" if value < 0 else body


def assertions(certificate, graph_metadata, graph_eta, *, source_observations=None):
    """Bind cuts to an exact_smt_graph metadata instance and its exact eta.

    Caller must supply metadata from the graph actually being checked. This
    function recomputes the certificate and checks its source hashes, observed
    constants and allowance. A full-record collective cut requires the caller's
    matching full source_observations. Otherwise that cut must also follow from
    just the graph's sampled observations, or it is omitted.
    """
    if (graph_metadata.get("format") != "exact-optical-qf-nra-graph-v1"
            or graph_metadata.get("exact_uniform_dt") != [1, 20]
            or graph_metadata.get("observations_are_symbolic")
            or graph_metadata.get("allowance_is_symbolic")
            or F(graph_eta) != F(certificate["eta"])):
        raise ValueError("The cut record/clock/allowance must match the graph")
    allowances = [row for row in graph_metadata.get("constraints", [])
                  if row.get("label") == "allowance_nonnegative"]
    if (len(allowances) != 1 or allowances[0].get("relation") != ">="
            or allowances[0].get("left") != rational(certificate["eta"])
            or allowances[0].get("right") != "0"):
        raise ValueError("The optical graph has a different actual allowance")
    source = [[F(v) for v in row] for row in certificate["observations"]]
    rebuilt = derive(dict(model="independent_axis", clock="ideal_k_over_20",
                          positions=source, eta=F(certificate["eta"])))
    for key in ("model", "clock", "n_samples", "eta", "observations",
                "collective_wedge", "root_margin_ports", "source_hashes"):
        if certificate.get(key) != rebuilt[key]:
            raise ValueError("Cut certificate failed exact source replay: "+key)
    for name, digest in graph_metadata.get("source_hashes", {}).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Optical graph source changed: "+name)
    if not graph_metadata.get("source_hashes"):
        raise ValueError("Missing optical graph source binding")
    if source_observations is not None:
        supplied = [[F(v) for v in row] for row in source_observations]
        if supplied != source:
            raise ValueError("Full source observations do not match the cut record")
        collective_source = source
    else:
        collective_source = [source[k] for k in graph_metadata["sample_indices"]]
    physical = graph_metadata["physical_symbol_mapping"]
    out, bindings = [], []
    wedge = certificate["collective_wedge"]
    collective_valid = (wedge["excluded"] and len(collective_source) >= 2
        and exclude_small_wedges(collective_source, F(certificate["eta"]),
                                 F(wedge["radius"]))["excluded"])
    if collective_valid:
        r2 = rational(F(wedge["radius"])**2)
        out.append("(assert (or "+" ".join(
            f"(> (* {physical['a'+str(i)]} {physical['a'+str(i)]}) {r2})"
            for i in (1, 2, 3)) + "))")
    ports = {(row["axis"], row["sample"]): row for row in certificate["root_margin_ports"]}
    for record in graph_metadata["records"]:
        k = record["index"]
        for axis_record in record["axes"]:
            axis = axis_record["axis"]
            port = ports[(axis, k)]
            if axis_record["observation_expression"] != rational(port["observation"]):
                raise ValueError("Observation constants do not match the cut source")
            beam = physical["b_"+axis]
            H = f"(+ 1 (* {beam} {beam}))"
            for j in (1, 2, 3):
                if j > 1:
                    a = physical['a'+str(j-1)]
                    R = f"(+ 1 (* {a} {a}))"
                    H = f"(* {H} {R} {R})"
                if j == 1:
                    continue
                key = "second_normalized_E_lower" if j == 2 else "third_normalized_E_lower"
                lower = F(port[key])
                if lower <= 0:
                    continue
                E = axis_record["positive_roots"][(j-1)*3+2]
                out.append(f"(assert (>= (* {E} {E}) (* {rational(lower**2)} {H})))")
                bindings.append(dict(axis=axis, sample=k, prism=j, scaled_root=E,
                                     normalized_lower=str(lower), scale_squared=H))
    return dict(assertions=out, bindings=bindings, original_equations_removed=0,
                full_original_prior_retained=True, candidate_box_used=False,
                certificate_recomputed=True, collective_cut_added=bool(collective_valid),
                collective_source="full_record" if source_observations is not None else "query_samples")


if __name__ == "__main__":
    record_path, output = HERE/"record.json", HERE/"record_cuts.json"
    if output.exists():
        raise FileExistsError("Completed cut evidence is not overwritten")
    raw = record_path.read_bytes()
    result = derive(json.loads(raw))
    result["record_sha256"] = hashlib.sha256(raw).hexdigest()
    output.write_text(json.dumps(result, indent=2))
    ports = result["root_margin_ports"]
    summary = dict(collective_wedge_radius=result["collective_wedge"]["radius"],
        small_wedge_region_excluded=result["collective_wedge"]["excluded"],
        positive_E2_ports=sum(F(p["second_normalized_E_lower"]) > 0 for p in ports),
        positive_E3_ports=sum(F(p["third_normalized_E_lower"]) > 0 for p in ports),
        min_E3_lower=float(min(F(p["third_normalized_E_lower"]) for p in ports)))
    print(json.dumps(summary))
