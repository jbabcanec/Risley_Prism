"""Lossless scan input. Time is measured from the motor phase origin."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path


def number(x):
    if type(x).__module__=="numpy" and hasattr(x,"item"):
        x=x.item()
    if type(x) not in (Q, str, Decimal, float, int):
        raise ValueError("expected a finite decimal, rational or integer")
    # Text JSON is parsed as Decimal. Python floats mean their shortest decimal.
    try:
        return Q(str(x)) if isinstance(x, float) else Q(x)
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational number") from exc


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _object(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return out


def read_json(path, *, decimal=False):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_float=Decimal if decimal else float, object_pairs_hook=_object)


@dataclass(frozen=True, init=False)
class Problem:
    points: tuple
    epsilon: Q
    deadline: Q | None
    times: tuple | None
    ordered: bool
    prior: str
    mode: str
    ticks: tuple | None

    def __init__(self, points, epsilon, *, deadline=None, times=None, ordered=True,
                 prior="december", mode=None, ticks=None):
        if type(ordered) is not bool or prior not in ("december", "october"):
            raise ValueError("expected boolean ordered and prior december or october")
        if mode is None:
            mode = "timed" if times is not None else ("grid" if ticks is not None else "free")
        if mode not in ("timed", "grid", "free") or (mode == "timed") != (times is not None):
            raise ValueError("timestamps apply exactly to timed mode")
        if mode == "timed" and not ordered:
            raise ValueError("timestamps already specify row assignments")
        if isinstance(points, (str, bytes, dict)):
            raise ValueError("expected an array of coordinate pairs")
        pts = []
        for row in points:
            if isinstance(row, (str, bytes, dict)) or len(row) != 2:
                raise ValueError("each point must be an [x,y] pair")
            pts.append(tuple(map(number, row)))
        eps = number(epsilon)
        tmax = None if deadline is None else number(deadline)
        if eps < 0 or (tmax is not None and tmax < 0):
            raise ValueError("negative tolerance or deadline")
        if isinstance(times, (str, bytes, dict)):
            raise ValueError("expected an array of timestamps")
        ts = None if times is None else tuple(map(number, times))
        if ts is not None and (len(ts) != len(pts) or
                               (tmax is not None and any(t < 0 or t > tmax for t in ts))):
            raise ValueError("timestamps must match readings and any supplied deadline")
        if ticks is not None and (mode!="grid" or isinstance(ticks,(str,bytes,dict))):
            raise ValueError("tick indices require grid mode and an integer array")
        if mode=="grid":
            ticks = tuple(range(len(pts))) if ticks is None else tuple(ticks)
            if (len(ticks)!=len(pts) or (ticks and ticks[0]!=0)
                    or any(type(v) is not int for v in ticks)
                    or any(a>=b for a,b in zip(ticks,ticks[1:]))):
                raise ValueError("use one strictly increasing integer tick per row, starting at 0")
        for k, v in zip(("points","epsilon","deadline","times","ordered","prior","mode","ticks"),
                        (tuple(pts), eps, tmax, ts, ordered, prior, mode,ticks)):
            object.__setattr__(self, k, v)

    @property
    def slots(self):
        if self.mode != "grid":
            return self.times
        dt = Q(1, 7) if self.deadline is None else self.deadline/max(1,max(self.ticks,default=0))
        return tuple(i*dt for i in self.ticks)

    @property
    def stamp(self):
        fields = (self.prior,self.mode,self.ticks,self.ordered,str(self.epsilon),str(self.deadline),
                  None if self.times is None else list(map(str,self.times)),
                  [[str(x),str(y)] for x,y in self.points])
        return sha256(encode(fields).encode()).hexdigest()

    def legal_times(self, times):
        if len(times) != len(self.points):
            return False
        if not times:
            return True
        if self.mode == "timed":
            return tuple(times) == self.times
        if (min(times) < 0 or (self.deadline is not None and max(times) > self.deadline)
                or len(set(times)) != len(times)):
            return False
        sequence = tuple(times) if self.ordered else tuple(sorted(times))
        if any(b <= a for a,b in zip(sequence, sequence[1:])):
            return False
        if self.mode == "grid":
            return sequence[0]==0 and all(t*self.ticks[1]==k*sequence[1]
                                           for k,t in zip(self.ticks[1:],sequence[1:]))
        return True


def load(path, **overrides):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            header = tuple(c.strip().lower() for c in next(rows, []))
            aliases = {"x_mm":"x","y_mm":"y","t":"time","time_s":"time"}
            names = tuple(aliases.get(k,k) for k in header)
            if len(set(names)) != len(names) or not {"x","y"} <= set(names) or set(names)-{"x","y","index","time"}:
                raise ValueError("CSV columns must be x,y with optional time and index")
            data = [dict(zip(names, row, strict=True)) for row in rows if row]
        obj = {"observations": [(r["x"],r["y"]) for r in data]}
        if "time" in names:
            obj["timestamps"] = [r["time"] for r in data]
    else:
        obj = read_json(path, decimal=True)
    if not isinstance(obj,dict):
        raise ValueError("provide a JSON object")
    extra = set(obj)-{"observations","timestamps","ticks","epsilon","deadline","ordered","mode","prior"}
    if extra:
        raise ValueError("unsupported input fields: "+", ".join(sorted(extra)))
    obj.update({k:v for k,v in overrides.items() if v is not None})
    if "observations" not in obj or "epsilon" not in obj:
        raise ValueError("observations and epsilon are required")
    return Problem(obj.pop("observations"), times=obj.pop("timestamps",None), **obj)
