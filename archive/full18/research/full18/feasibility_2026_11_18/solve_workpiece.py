"""Find one physical three-prism scanner within a workpiece error allowance."""

import sys

from impossibility_checks import fast_checks
from witness import FULL18, MODEL, check, record_digest

sys.path.insert(0, str(FULL18 / "global_2026_11_18"))
sys.path.insert(0, str(FULL18 / "total_decision_2026_11_18"))


def single_corotation_candidate(pairs, _epsilon):
    from corotation_decide import find_proposal
    proposal = find_proposal(pairs)
    if proposal is None:
        return None
    chart = {"bx": proposal["b_x"], "by": proposal["b_y"], "tx": "0", "ty": "0",
             "g": "8", "d": proposal["d_at_gap_8"]}
    for j, (r, n) in enumerate(zip(("1/20","1/16","1/24"), ("7/5","3/2","8/5")), 1):
        chart.update({f"r{j}": r, f"n{j}": n, f"p{j}": proposal["phase_chart"],
                      f"v{j}": proposal["speed_chart"]})
    return chart


def bounded_solve(pairs, epsilon):
    """Internal proposal stage for the original clock. Failure continues the decision."""
    direct = fast_checks(pairs, epsilon)
    if direct is not None:
        if direct["status"] == "NO":
            return {**direct, "model": MODEL, "clock": "k/20, k=0..199",
                    "epsilon": str(epsilon), "observations_sha256": record_digest(pairs)}
        checked = check(pairs, epsilon, direct["chart"])
        if checked["status"] == "YES":
            return {**checked, "search_method": direct["method"]}

    attempted = []
    try:
        from blind_fit import propose as fit_all
        from profile_fit import propose as fit_profile
        for name, propose in [("signed spectrum and coupled minimax fit", fit_all),
                              ("matrix pencil and profiled fit", fit_profile),
                              ("synchronous rotor fit", single_corotation_candidate)]:
            try:
                candidate = propose(pairs, epsilon)
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                attempted.append({"method": name, "reason": str(exc)})
                continue
            if candidate is not None:
                checked = check(pairs, epsilon, candidate)
                if checked["status"] == "YES":
                    return {**checked, "search_method": name}
            attempted.append({"method": name, "reason": "no verified witness"})
    except ImportError as exc:
        attempted.append({"method": "numerical search", "reason": str(exc)})

    return {"status": "PENDING", "model": MODEL, "clock": "k/20, k=0..199",
            "epsilon": str(epsilon), "observations_sha256": record_digest(pairs),
            "reason": "bounded search did not establish feasibility or infeasibility",
            "attempts": attempted}


def solve(pairs, epsilon, exact_seconds=None):
    from decide_workpiece import CLOCK20, decide
    return decide(CLOCK20, pairs, epsilon, exact_seconds=exact_seconds)


if __name__ == "__main__":
    from decide_workpiece import main
    main()
