"""Replay independent rational ray solutions and adversarial rational clocks."""

from fractions import Fraction as F
from math import prod

from algebraic_witness import IsolatedRoot, add, divide, multiply as poly_mul, verify_yes
from optical_graph import Build, CAP_GROUPS, NATIVE, OpticalGraph, build_graph, cap_descriptors


def cayley(t):
    return (1-t*t)/(1+t*t), 2*t/(1+t*t)


def multiply(a, b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def power(a, exponent):
    # The test clocks have small exponents. Use repeated multiplication
    # independently of the compiler's binary gates.
    result = (F(1), F(0))
    for _ in range(abs(exponent)):
        result = multiply(result, a)
    return result if exponent >= 0 else (result[0], -result[1])


def rational_trace(times, denominator):
    """One tilted first prism followed by two physical plane-parallel slabs.

    Offset illumination changes the moving exit-plane intersection. The
    resulting nonzero transverse ray propagates separately in glass and air.
    The construction makes every direction, distance and sample rational.
    """
    tick = cayley(F(-1, 128))
    standard = power(tick, denominator//20)
    phase = cayley(F(1, 20))
    tau = F(1, 10)
    z = (1-tau*tau)/(1+tau*tau)
    bmag = 2*tau/(1+tau*tau)
    n = F(9, 5)
    wedge = bmag/(n-z)
    slab_n = (3+bmag*bmag/3)/2
    slab_h = 3-slab_n
    assert slab_h*slab_h == slab_n*slab_n-bmag*bmag
    values = dict.fromkeys(NATIVE, F(0))
    values.update(v1=standard[1]/(1+standard[0]), r1=wedge, p1=F(1, 20),
                  n1=n, n2=slab_n, n3=slab_n, d=F(142), g=F(5),
                  bx=F(2, 3), by=F(-1, 2), incident_z=F(1))
    for j in (1, 2, 3):
        for name, rotation in (("phase", phase), ("standard", standard), ("tick", tick)):
            if name == "tick" and denominator == 20:
                continue
            re, im = rotation if j == 1 else (F(1), F(0))
            values[f"s{j}_{name}_re"], values[f"s{j}_{name}_im"] = re, im
    pairs = []
    for row, t in enumerate(times):
        k = t*denominator
        assert k.denominator == 1
        direction = multiply(phase, power(tick, int(k)))
        outgoing = tuple(bmag*c for c in direction)
        source = (values["bx"], values["by"])
        height = wedge*sum(c*p for c, p in zip(direction, source))
        first_air = (values["g"]-height)/z
        total = first_air + 6/slab_h + (values["g"]+values["d"])/z
        pairs.append(tuple(p+total*q for p, q in zip(source, outgoing)))
        if t in times[:row]:
            continue
        for j in (1, 2, 3):
            tag = f"k{row}_j{j}"
            for name, component in zip(("X", "Y", "Z"), (*outgoing, z)):
                values[f"{tag}_{name}"] = component
            values[tag+"_H"] = n if j == 1 else slab_h
            values[tag+"_glass_flight"] = (3+height)/n if j == 1 else 3/slab_h
            values[tag+"_air_flight"] = (first_air if j == 1 else
                                         values["g"]/z if j == 2 else values["d"]/z)
    return pairs, values


def evaluate(poly, values):
    return sum(c*prod(values[name]**power for name, power in monomial)
               for monomial, c in poly.items())


def certificate(times, denominator):
    """Build a purely rational full graph assignment with a moving tilted prism."""
    from decision_backend import KIND, verify_algebraic_model

    pairs, values = rational_trace(times, denominator)
    graph = build_graph(times, pairs, 0)
    assert graph.denominator == denominator
    for name, spec in cap_descriptors().items():
        squares = [spec.lower**2]
        for key in CAP_GROUPS[name]:
            squares.append(values[key]**2)
            values[f"limit_{name}_{key}_max"] = max(squares)
    for label, (rel, poly) in zip(graph.labels, graph.atoms):
        if rel == "eq" and label in graph.variables and label not in values:
            assignment = dict(poly)
            assert assignment.pop(((label, 1),)) == 1
            values[label] = (-1)*evaluate(assignment, values)
        value = evaluate(poly, values)
        assert {"eq": value == 0, "gt": value > 0, "ge": value >= 0}[rel], label
    assert set(values) == set(graph.variables)
    assert all(isinstance(v, (F, int)) for v in values.values())
    raw = {name: str(value) for name, value in values.items()}
    receipt = {"kind": KIND, "values": raw}
    assert verify_algebraic_model(graph, receipt)
    # A rational assignment also fits the pure Python primitive-element
    # verifier. The linear polynomial below simply names the scalar zero.
    assert verify_yes(graph, {"kind": "primitive_element_v1", "polynomial": [0, 1],
                              "interval": ["-1", "1"],
                              "coordinates": {name: [v] for name, v in raw.items()}})
    return pairs, graph, receipt


def angular_checks():
    """Compare the new rational gates with the original isolated tangent roots."""
    for name, spec in cap_descriptors().items():
        b = Build()
        keys = CAP_GROUPS[name]
        chart = {key: b.var(key) for key in keys}
        b.angular_bound(spec, chart)
        graph = OpticalGraph(tuple(b.names), tuple(b.atoms), tuple(b.labels), keys, 20, ())
        root = IsolatedRoot(spec.polynomial, spec.lower, spec.upper)
        for value in (F(0), F(1, 10), F(3, 10), spec.lower, spec.upper,
                      (spec.lower+spec.upper)/2, F(1), F(-1, 10), -spec.upper):
            values = dict.fromkeys(keys, F(0))
            values[keys[-1]] = value
            largest = spec.lower**2
            for key in keys:
                largest = max(largest, values[key]**2)
                values[f"limit_{name}_{key}_max"] = largest
            held = True
            for label, (rel, poly) in zip(graph.labels, graph.atoms):
                if label in graph.variables and label not in values:
                    rhs = dict(poly)
                    assert rhs.pop(((label, 1),)) == 1
                    values[label] = -evaluate(rhs, values)
                v = evaluate(poly, values)
                held &= v == 0 if rel == "eq" else v >= 0
            assert held == (root.sign((-abs(value), 1)) >= 0), (name, value)

        # The primitive element is the true positive algebraic cap itself.
        # Check both exact physical endpoints, including all max/Horner gates.
        for endpoint_sign in (1, -1):
            square = (0, 0, 1)
            coords = {keys[0]: [0, endpoint_sign]}
            coords[f"limit_{name}_{keys[0]}_squared"] = list(square)
            for key in keys:
                coords[f"limit_{name}_{key}_max"] = list(square)
            coeff = spec.polynomial[::2]
            acc = (coeff[-1],)
            for j in range(len(coeff)-2, 0, -1):
                acc = divide(add(poly_mul(acc, square), (coeff[j],)), spec.polynomial)[1]
                coords[f"limit_{name}_h{j}"] = list(map(str, acc))
            assert verify_yes(graph, {"kind": "primitive_element_v1",
                                      "polynomial": list(spec.polynomial),
                                      "interval": [str(spec.lower), str(spec.upper)],
                                      "coordinates": coords})
    print("36 rational prior probes agreed with Sturm comparisons; "
          "all eight signed algebraic endpoints passed exact replay")


def run():
    from decision_backend import verify_algebraic_model
    angular_checks()
    times = [F(3, 80), F(-1, 16), F(0), F(1, 5), F(3, 80)]
    pairs, graph, receipt = certificate(times, 80)
    assert len(set(pairs)) == 4 and graph.outputs[0] == graph.outputs[-1]
    assert len(set(graph.labels)) == len(graph.atoms)
    assert len(set(graph.variables)) == len(graph.variables)
    assert max(sum(e for _, e in mon) for _, p in graph.atoms for mon in p) == 2
    # Corrupt just the duplicate observation, while keeping all chart values.
    pairs[-1] = pairs[-1][0]+F(1, 10**32), pairs[-1][1]
    assert not verify_algebraic_model(build_graph(times, pairs, 0), receipt)
    print(f"irregular clock D=80: all {len(graph.atoms)} atoms and {len(graph.variables)} "
          "coordinates verified at epsilon=0; altered duplicate rejected")

    # An exact false alias in the first quadrant passes the coarse equation
    # and the first real-part test. Its square must be excluded.
    tick = cayley(F(-1, 128))
    alias = -tick[1], tick[0]
    assert power(tick, 4) == power(alias, 4)
    assert alias[0] > 0 and power(alias, 2)[0] < 0
    atoms = dict(zip(graph.labels, graph.atoms))
    relation, polynomial = atoms["s1_principal_1"]
    assert relation == "gt" and evaluate(polynomial, {"s1_sq1_re": power(alias, 2)[0]}) < 0
    print("clock alias with the same fourth power excluded by its squared real part")

    for denominator, schedule in ((20, [F(-1, 10), F(0), F(1, 20)]),
                                  (60, [F(-1, 3), F(1, 4), F(1, 5)])):
        _, g, _ = certificate(schedule, denominator)
        print(f"D={denominator}: all {len(g.atoms)} original atoms verified")

    large = F(2**129+1, 2**83)
    g = build_graph([large], [(0, 0)], 0)
    assert len(g.variables) < 1300 and max(sum(e for _, e in mon)
                                           for _, p in g.atoms for mon in p) == 2
    print(f"130-bit numerator and 84-bit denominator compiled to {len(g.variables)} "
          f"variables and {len(g.atoms)} quadratic-or-lower atoms")


if __name__ == "__main__":
    run()
