"""Joint first stage: the three rotor speeds are located together.

certified.spectral_stage needs three strong tones that are clearly apart. This stage does not.
It looks at cells: a cell is three intervals [w_i - h, w_i + h], one for each rotor speed, the
rotors not yet labelled. Every cell it drops is dropped by one inequality that holds for all class
settings (PROOFS.md, section 10):

    for any vector r:   |<r, y>|  <=  sum_k X_k |<r, b_k>|  +  noise * mean|r|            (*)

where y is the data, the b_k are the columns that a setting with speeds in the cell can use
(constant, the three tones and their first two speed derivatives, the 24 combination tones), the
X_k are class bounds on their coefficients, and noise bounds everything else. If (*) fails for
some r, no class fit has its speeds in the cell.  r comes from a least squares solve; any r is
valid, so the solve is not trusted.

Cells are found top down (explain): a large value of a windowed sum of the data that the columns
of the rotors placed so far cannot produce forces one of the remaining rotors into a set of
intervals. Surviving cells are halved five times, tested again each time, and what is left is
handed to the box stage of certified.py with a disk for each tone.

Status "OUT": nothing is claimed (two rotors cannot be located, or too many cells survive).
"""
import itertools
import time

import numpy as np

import certified
import chart
from certified import Region, class_constants, expansion
from chart import DOWN, KAPPA0, N

H0 = 0.25                    # half width of the coarse cells, in W (one turn over the record = pi)
LEVELS = 5                   # halvings: the final half width is H0 / 32
NUM = 1e-9                   # mm: allowance for float evaluation of the sums in (*)
CHUNK = 160
RIDGES = (1e-9, 0.05, 1.0, 30.0, 1e9)     # weights that produce the trial vectors r; any choice is valid
MAX_NODES = 1200             # limits; beyond them the stage answers OUT
MAX_LEAVES = 40000
MAX_SURVIVORS = 2500
MAX_REGIONS = 150
BLOCK = 4                    # final cells per block and speed when boxes are formed
RETRY_REGIONS = 600          # box limit and linear program limit of a retry with smaller blocks
RETRY_BUDGET = 2000
R_DEG = 0.3                  # mm: two tone disks wider than this mark a pair cell (split_regions)
SQUARE = 0.3                 # mm: side of the squares that cover one tone of a pair
NG = 2                       # parts into which the gap range is cut for a pair of rotors
SUB = 3                      # each square is tested on SUB x SUB smaller squares
SPLIT_BLOCK = 2              # cells per block and speed for the boxes of split_regions
SPLIT_REGIONS = 6000         # box limit and linear program limit of that last attempt
SPLIT_BUDGET = 9000
PAIR_HEAD = 8                # pair boxes that get the full box stage first
PAIR_LEAF = 2e-4             # mm: a pair box with a smaller linearization error is not split further
PAIR_DEPTH = 14
PAIR_OPEN = 150              # more boxes than this left after the first program each: no attempt at a NO
PAIR_STARTS = 48             # starting points for the direct search of a fit
FREE = (0, 1, 2, 3)          # constant and the three tones


def mode_constants(cls):
    """Class bounds for the combination tones, one per mode, and for all remaining tones together.

    A mode is the integer vector k of a monomial (it rotates at k . W). The bound for a mode is the
    sum of |coefficient| times class radii over its monomials through degree nine. Rotors are not
    labelled in this stage, so each mode gets the largest bound in its orbit under permutations."""
    ex = expansion(cls)
    con = class_constants(cls)
    r = np.array([cls["r_hi"]] * 3)
    size = (ex.coef * np.prod(r[None, :] ** ex.m, axis=1) * con["qmax"] ** ex.pq * con["cmax"] ** ex.pc
            * cls["g_hi"] ** ex.pg * cls["d_hi"] ** ex.pd)
    per = {}
    for k, s in zip(map(tuple, ex.k[ex.tone]), size[ex.tone]):
        per[k] = per.get(k, 0.0) + float(s)
    listed = sorted(k for k, v in per.items() if v > 1e-4)
    chosen = set(listed)
    orbit = {}
    for k in listed:
        images = set(itertools.permutations(k))
        assert images <= chosen, "the list of modes must be closed under permutations"
        orbit[k] = max(per[p] for p in images) * (1 + 1e-12)
    rest = sum(v for k, v in per.items() if k not in chosen) * (1 + 1e-12) + ex.tail + 1e-12
    if cls.get("wedges", 3) == 2:
        # One element is flat, so only modes with a zero entry occur. Written for the two wedges in
        # any order; the bounds for three wedges remain valid (the monomials that survive are the
        # same, the others vanish).
        two = sorted({k[:i] + k[i + 1:] for k in listed for i in range(3) if k[i] == 0})
        rho = [max(orbit[k] for k in listed for i in range(3) if k[i] == 0 and k[:i] + k[i + 1:] == v) for v in two]
        return dict(modes=np.array(two, dtype=float), rho=np.array(rho), rest=float(rest),
                    per_slot={k: per[k] for k in listed})
    return dict(modes=np.array(listed, dtype=float), rho=np.array([orbit[k] for k in listed]), rest=float(rest),
                per_slot={k: per[k] for k in listed})


class Joint:
    def __init__(self, clock, z, eps, cls):
        self.clock, self.cls = clock, cls
        self.wedges = int(cls.get("wedges", 3))
        self.free = tuple(range(self.wedges + 1))            # constant and the tones
        self.tau = clock.tau
        self.n = len(self.tau)
        self.z = np.asarray(z, dtype=complex)
        self.con = class_constants(cls)
        self.mc = mode_constants(cls)
        self.A = float(self.con["A_hi"])
        self.A_lo = float(self.con["A_lo"])
        self.cmax = float(self.con["cmax"] + self.con["const"])
        self.w_cap = 2 * np.pi * cls["f_cap"] * clock.half
        self.base_crude = float(self.con["rho"] + np.sqrt(2) * eps + NUM)
        self.base_sharp = float(self.mc["rest"] + np.sqrt(2) * eps + NUM)
        self.slope_sharp = float(np.sum(self.mc["rho"] * abs(self.mc["modes"]).sum(axis=1)))
        self.count = dict(nodes=0, leaves=0, tests=0)

    # -----------------------------------------------------------------------------------------
    def columns(self, centres, h, sharp):
        """Scaled columns (coefficient bounds 1) for cells with the given centres, and the noise.

        centres: (M, 3). Returns (M, ncol, n) and a number. Column order: constant, three tones,
        three first derivatives, three second derivatives, then the combination tones."""
        tau = self.tau
        e = np.exp(1j * centres[:, :, None] * tau)
        parts = [np.full((len(centres), 1, self.n), self.cmax, dtype=complex), self.A * e,
                 (self.A * h) * (1j * tau) * e, (self.A * h * h) * (-0.5 * tau * tau) * e]
        noise = self.wedges * self.A * h ** 3 / 6
        if sharp:
            freq = centres @ self.mc["modes"].T
            parts.append(self.mc["rho"][None, :, None] * np.exp(1j * freq[:, :, None] * tau))
            noise += self.base_sharp + h * self.slope_sharp
        else:
            noise += self.base_crude
        return np.concatenate(parts, axis=1), float(noise)

    def excess(self, cols, noise):
        """Largest value over the trial vectors of  |<r,y>| - sum_k |<r,b_k>| - noise mean|r|.

        A positive value proves that no class fit has its speeds in the cell."""
        z, n = self.z, self.n
        conj = cols.conj()
        gram = conj @ cols.transpose(0, 2, 1) / n
        rhs = conj @ z / n
        ncol = cols.shape[1]
        best = np.full(len(cols), -np.inf)
        for ridge in RIDGES:
            lam = np.full(ncol, ridge * noise * noise)
            lam[list(self.free)] = 1e-11
            x = np.linalg.solve(gram + np.diag(lam)[None], rhs[..., None])
            r = z[None, :] - (x.transpose(0, 2, 1) @ cols)[:, 0, :]
            value = (abs(r.conj() @ z) / n - abs(conj @ r[:, :, None])[:, :, 0].sum(axis=1) / n
                     - noise * abs(r).mean(axis=1))
            best = np.maximum(best, np.where(np.isfinite(value), value, -np.inf))
        self.count["tests"] += len(cols)
        return best

    def disks(self, cols, noise, free):
        """For each free column m: its scaled coefficient lies in the disk (centre, radius)."""
        z, n = self.z, self.n
        f = cols[:, list(free), :]
        gram = f.conj() @ f.transpose(0, 2, 1) / n
        rows = np.linalg.solve(gram + 1e-11 * np.eye(len(free))[None], f.conj() / n)      # (M, F, n)
        centre = rows @ z
        resp = rows @ cols.transpose(0, 2, 1)
        for pos, col in enumerate(free):
            resp[:, pos, col] -= 1.0
        radius = abs(resp).sum(axis=2) + noise * abs(rows).sum(axis=2)
        return centre[:, :self.wedges + 1], radius[:, :self.wedges + 1]

    def admissible(self, cols, noise):
        """Tone and constant disks from two choices of rows, and whether the class allows them."""
        w = self.wedges
        c1, r1 = self.disks(cols, noise, self.free)
        c2, r2 = self.disks(cols, noise, self.free + tuple(range(w + 1, 2 * w + 1)))
        better = r2 < r1
        centre, radius = np.where(better, c2, c1), np.where(better, r2, r1)
        size, spread = abs(centre[:, 1:]) * self.A, radius[:, 1:] * self.A
        ok = np.all((size - spread <= self.A) & (size + spread >= self.A_lo), axis=1)
        ok &= abs(centre[:, 0]) - radius[:, 0] <= 1.0
        scale = np.r_[self.cmax, np.full(w, self.A)]
        return ok, centre * scale, radius * scale

    def examine(self, keys, h):
        """Test cells with centres keys * h. Returns the surviving keys with tone and constant disks."""
        keep, cen, rad = [], [], []
        for start in range(0, len(keys), CHUNK):
            certified.check_time()
            part = keys[start:start + CHUNK]
            for sharp in (False, True):
                if len(part) == 0:
                    break
                cols, noise = self.columns(part * h, h, sharp)
                alive = self.excess(cols, noise) <= 0
                part, cols = part[alive], cols[alive]
                if len(part) == 0:
                    break
                ok, centre, radius = self.admissible(cols, noise)
                part, centre, radius = part[ok], centre[ok], radius[ok]
            if len(part):
                keep.append(part)
                cen.append(centre)
                rad.append(radius)
        if not keep:
            w = self.wedges
            return np.zeros((0, w), dtype=int), np.zeros((0, w + 1), complex), np.zeros((0, w + 1))
        return np.concatenate(keep), np.concatenate(cen), np.concatenate(rad)

    # -----------------------------------------------------------------------------------------
    def explain(self, placed, ctx, h):
        """Coarse cells that must contain one of the rotors not yet placed.

        Returns an array of keys (empty: the placement is impossible), or None when nothing forces
        the remaining rotors anywhere. Each set found below must contain a rotor that is not yet
        placed (Lemma 15); sets that do not overlap need different rotors."""
        certified.check_time()
        keys, phase, mid, tapers = ctx
        tau, z, n = self.tau, self.z, self.n
        cols = [np.full(n, self.cmax, dtype=complex)]
        for m in placed:
            e = np.exp(1j * m * h * tau)
            cols += [self.A * e, (self.A * h) * (1j * tau) * e, (self.A * h * h) * (-0.5 * tau * tau) * e]
        b = np.array(cols).T
        noise = self.base_crude + len(placed) * self.A * h ** 3 / 6
        # Trial vectors y = g - b P g for three choices of P. Any y is valid in Lemma 15; removing
        # the bounded columns only partly keeps what a neighbouring rotor leaves behind visible.
        gram = b.conj().T @ b / n
        free = np.zeros(b.shape[1], dtype=bool)
        free[0], free[1::3] = True, True
        solvers = [np.linalg.solve(gram + np.diag(np.where(free, 1e-11, ridge * noise * noise)), b.conj().T / n)
                   for ridge in (1e-9, 1.0, 1e9)]
        resid = z - b @ (solvers[-1] @ z)
        left = self.wedges - len(placed)
        self.count["nodes"] += 1
        sets, blocked = [], np.zeros(len(keys), dtype=bool)
        for _ in range(left + 1):
            best = None
            for taper in tapers:
                spec = abs(mid.conj() @ (taper * resid))
                spec[blocked] = -1.0
                g = taper * np.exp(1j * keys[int(np.argmax(spec))] * h * tau)
                room, y = -np.inf, None
                for solver in solvers:
                    trial = g - b @ (solver @ g)
                    value = (abs(np.vdot(trial, z)) - abs(b.conj().T @ trial).sum()) / n - noise * abs(trial).mean()
                    value /= max(float(abs(trial).mean()), 1e-300)          # compare trial vectors at equal size
                    if value > room:
                        room, y = value, trial / max(float(abs(trial).mean()), 1e-300)
                if room <= 0:
                    continue
                level = room / (left * self.A)
                kern = abs(phase @ y.conj()) / n
                sup = kern.reshape(len(keys), -1).max(axis=1) + 0.2 * h * float((abs(y) * abs(tau)).mean()) + 1e-12
                cand = sup >= level
                if best is None or cand.sum() < best.sum():
                    best = cand
                if best.sum() <= 14:
                    break
            if best is None:
                break
            if not best.any():
                return keys[:0]          # a rotor is forced, and no cell of the motor range can hold it
            sets.append(best)
            hit = np.flatnonzero(best)
            reach = len(hit) // 2 + 1
            blocked[max(hit.min() - reach, 0):hit.max() + reach + 1] = True
            if blocked.all():
                break
        if not sets:
            return keys if left == 1 else None
        apart = []
        for s in sets:
            if not any((s & other).any() for other in apart):
                apart.append(s)
        if len(apart) > left:
            return keys[:0]
        if left == 1:
            return keys[np.logical_and.reduce(sets)]
        return keys[min(sets, key=lambda s: s.sum())]

    def coarse(self):
        """Coarse cells (sorted key triples) that may contain the speeds of a class fit, or None."""
        h = H0
        kmax = int(np.ceil(self.w_cap / (2 * h)))
        keys = 2 * np.arange(-kmax, kmax + 1)
        sub = np.array([-0.8, -0.4, 0.0, 0.4, 0.8]) * h
        grid = (keys[:, None] * h + sub[None, :]).ravel()
        phase = np.exp(1j * grid[:, None] * self.tau[None, :])
        base = np.cos(0.5 * np.pi * self.tau)
        ctx = (keys, phase, phase[2::5], [base, base ** 2, base ** 4])
        queue, seen, leaves = [()], {()}, set()
        while queue:
            placed = queue.pop()
            cand = self.explain(placed, ctx, h)
            if cand is None:
                return None, "two rotors cannot be located: the data show fewer than two separate tones"
            for k in cand:
                child = tuple(sorted(placed + (int(k),)))
                if len(child) == self.wedges:
                    leaves.add(child)
                elif child not in seen:
                    seen.add(child)
                    queue.append(child)
            if self.count["nodes"] > MAX_NODES or len(leaves) > MAX_LEAVES:
                return None, "too many coarse cells"
        self.count["leaves"] = len(leaves)
        return np.array(sorted(leaves), dtype=int).reshape(-1, self.wedges), None

    def locate(self):
        """Run the stage. Returns (status, final cells or None, info)."""
        info = dict(levels=[])
        keys, reason = self.coarse()
        if keys is None:
            return "OUT", None, dict(info, reason=reason, **self.count)
        h = H0
        keys, cen, rad = self.examine(keys, h)
        info["levels"].append((h, len(keys)))
        for level in range(LEVELS):
            if len(keys) == 0:
                break
            signs = np.array(list(itertools.product((-1, 1), repeat=self.wedges)))
            kids = (2 * keys[:, None, :] + signs[None, :, :]).reshape(-1, self.wedges)
            kids = np.unique(np.sort(kids, axis=1), axis=0)
            kids = kids[np.all(abs(kids) * (h / 2) - h / 2 <= self.w_cap, axis=1)]
            new = self.examine(kids, h / 2)
            if len(new[0]) > MAX_SURVIVORS:
                info["stopped"] = "too many cells at half width %.4f" % (h / 2)
                break
            h = h / 2
            keys, cen, rad = new
            info["levels"].append((h, len(keys)))
        info.update(self.count)
        if len(keys) == 0:
            return "NO", None, dict(info, reason="no cell of rotor speeds can hold a class fit")
        return "OK", dict(keys=keys, h=h, centre=cen, radius=rad), info

    # -----------------------------------------------------------------------------------------
    def regions(self, cells, size=None):
        """Chart boxes that together contain every class fit.

        The final cells are collected into blocks of size cells per speed (default BLOCK); each
        block gives one box per admissible assignment of its three tones (sorted by speed) to the
        rotor slots. Any block size is valid: the blocks cover the cells."""
        keys, h, cen, rad = cells["keys"], cells["h"], cells["centre"], cells["radius"]
        con, cls = self.con, self.cls
        block = np.floor_divide(keys - 1, 2 * (size or BLOCK))   # keys at one level are all odd or all even
        labels, inverse = np.unique(block, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        a_par_hi = cls["r_hi"] * KAPPA0 * (cls["d_hi"] + DOWN * (cls["g_hi"] + 3 / N))
        found = []
        for gid in range(len(labels)):
            member = inverse == gid
            for perm in itertools.permutations(range(3), self.wedges):       # a slot left out is the flat element
                slots = np.array(perm)
                size, spread = abs(cen[member][:, 1:]), rad[member][:, 1:]
                fits = np.all((size - spread <= con["a_hi"][slots]) & (size + spread >= con["a_lo"][slots]), axis=1)
                if not fits.any():
                    continue
                k, c, r = keys[member][fits], cen[member][fits], rad[member][fits]
                lo, hi = np.zeros(15), np.zeros(15)
                feasible = True
                for i, slot in enumerate(perm):
                    lo[slot] = max(k[:, i].min() * h - h, -self.w_cap)
                    hi[slot] = min(k[:, i].max() * h + h, self.w_cap)
                    feasible &= lo[slot] <= hi[slot]
                    pad = r[:, 1 + i] + con["gamma"][slot]
                    top = a_par_hi[slot]
                    lo[3 + slot] = max((c[:, 1 + i].real - pad).min(), -top)
                    hi[3 + slot] = min((c[:, 1 + i].real + pad).max(), top)
                    lo[6 + slot] = max((c[:, 1 + i].imag - pad).min(), -top)
                    hi[6 + slot] = min((c[:, 1 + i].imag + pad).max(), top)
                    feasible &= lo[3 + slot] <= hi[3 + slot] and lo[6 + slot] <= hi[6 + slot]
                pad = r[:, 0] + con["const"]
                lo[9], hi[9] = max((c[:, 0].real - pad).min(), -con["cmax"]), min((c[:, 0].real + pad).max(), con["cmax"])
                lo[10], hi[10] = max((c[:, 0].imag - pad).min(), -con["cmax"]), min((c[:, 0].imag + pad).max(), con["cmax"])
                feasible &= lo[9] <= hi[9] and lo[10] <= hi[10]
                if not feasible:
                    continue
                lo[11:13], hi[11:13] = -cls["t_max"], cls["t_max"]
                lo[13], hi[13], lo[14], hi[14] = cls["g_lo"], cls["g_hi"], cls["d_lo"], cls["d_hi"]
                found.append(Region(lo, hi))
        return found, len(labels)

    # -----------------------------------------------------------------------------------------
    def combination(self, cols, noise, p, q):
        """Lemma 18 for one cell: numbers K_p, K_q, sigma, rho such that the coefficients x_p, x_q
        (in mm) of columns p and q of every fit in the cell satisfy |K_p x_p + K_q x_q - sigma| <= rho."""
        z, n = self.z, self.n
        free = [k for k in self.free if k != q]
        f = cols[free, :]
        gram = f.conj() @ f.T / n
        rows = np.linalg.solve(gram + 1e-11 * np.eye(len(free)), f.conj() / n)
        row = rows[free.index(p)]
        resp = cols @ row
        scale = np.r_[self.cmax, np.full(self.wedges, self.A)]
        rho = float(abs(np.delete(resp, [p, q])).sum() + noise * abs(row).sum())
        return resp[p] / scale[p], resp[q] / scale[q], complex(row @ z), rho

    def split_regions(self, cells):
        """Boxes when the data fix only a combination of two coefficients (PROOFS.md, section 11).

        A cell whose disks for two columns are both wider than R_DEG is a pair cell: two rotors with
        nearly equal speeds, or a rotor that barely turns and the constant. For such a cell the
        tone of one rotor of the pair is covered by squares of side SQUARE. A square is kept only if
        the class allows it: its modulus must match the lever of its slot, and the coefficient of
        its mate, which Lemma 18 then fixes up to a small disk, must be admissible too. Every kept
        square gives a small box. All other cells go through regions() as before."""
        keys, h, cen, rad = cells["keys"], cells["h"], cells["centre"], cells["radius"]
        con, cls = self.con, self.cls
        gamma, a_lo, a_hi = con["gamma"], con["a_lo"], con["a_hi"]
        rad = np.where(np.isfinite(rad), rad, 1e9)
        bad = rad > R_DEG
        kinds = []
        for row in bad:
            which = tuple(int(k) for k in np.flatnonzero(row))
            if len(which) == 2 and which[0] == 0:
                kinds.append((which[1], 0))            # a rotor that barely turns, and the constant
            elif len(which) == 2:
                kinds.append(which)                    # two rotors
            else:
                kinds.append(None)
        plain = np.array([k is None for k in kinds])
        found = []
        if plain.any():
            found, _ = self.regions(dict(keys=keys[plain], h=h, centre=cen[plain], radius=rad[plain]), SPLIT_BLOCK)
        note = dict(plain_cells=int(plain.sum()), pair_cells=int((~plain).sum()),
                    wide_plain_cells=int((plain & bad.any(axis=1)).sum()))
        qmax = con["qmax"]
        reach = (6 + 2 * cls["g_hi"] + cls["d_hi"]) / np.sqrt(1 - qmax ** 2) + 9 / np.sqrt(N * N - qmax ** 2)
        c_side = cls["b_max"] + cls["t_max"] * reach + con["const"]
        half_diag = SQUARE / np.sqrt(2)
        block = np.floor_divide(keys - 1, 2 * SPLIT_BLOCK)
        boxes = {}
        for c in np.flatnonzero(~plain):
            p, q = kinds[c]
            cols, noise = self.columns(keys[c:c + 1] * h, h, True)
            kp, kq, sigma, rho = self.combination(cols[0], noise, p, q)
            others = [k for k in range(1, self.wedges + 1) if k not in (p, q)]
            size, spread = abs(cen[c]), rad[c]
            for perm in itertools.permutations(range(3), self.wedges):
                slot = {pos: perm[pos - 1] for pos in range(1, self.wedges + 1)}
                if any(size[k] - spread[k] > a_hi[slot[k]] or size[k] + spread[k] < a_lo[slot[k]] for k in others):
                    continue
                lo, hi = np.zeros(15), np.zeros(15)
                for pos in range(1, self.wedges + 1):
                    lo[slot[pos]] = max(keys[c, pos - 1] * h - h, -self.w_cap)
                    hi[slot[pos]] = min(keys[c, pos - 1] * h + h, self.w_cap)
                if np.any(lo[:3] > hi[:3]):
                    continue
                for k in others:
                    pad = spread[k] + gamma[slot[k]]
                    lo[3 + slot[k]], hi[3 + slot[k]] = cen[c, k].real - pad, cen[c, k].real + pad
                    lo[6 + slot[k]], hi[6 + slot[k]] = cen[c, k].imag - pad, cen[c, k].imag + pad
                lo[11:13], hi[11:13] = -cls["t_max"], cls["t_max"]
                lo[14], hi[14] = cls["d_lo"], cls["d_hi"]
                parts = NG if q != 0 else 1
                for gi in range(parts):
                    lo[13] = cls["g_lo"] + (cls["g_hi"] - cls["g_lo"]) * gi / parts
                    hi[13] = cls["g_lo"] + (cls["g_hi"] - cls["g_lo"]) * (gi + 1) / parts
                    cut = certified.propagate(Region(lo, hi), cls)        # gap and distance from the other rotors
                    if cut is None:
                        continue
                    g0, g1, d0, d1 = cut.lo[13], cut.hi[13], cut.lo[14], cut.hi[14]
                    # lever of the rotor that is fixed, for the second form of Lemma 19
                    ref = others[0] if others else None
                    if ref is not None:
                        lever_ref = ((size[ref] - spread[ref] - gamma[slot[ref]]) / (KAPPA0 * cls["r_hi"]),
                                     (size[ref] + spread[ref] + gamma[slot[ref]]) / (KAPPA0 * cls["r_lo"]))

                    def modulus(s):
                        low = d0 + DOWN[s] * (g0 + 3 / N)
                        high = d1 + DOWN[s] * (g1 + 3 / N)
                        if ref is not None:
                            step = DOWN[s] - DOWN[slot[ref]]    # lever(s) = lever(ref) + step * (g + 3/n)
                            low = max(low, lever_ref[0] + min(step * (g0 + 3 / N), step * (g1 + 3 / N)))
                            high = min(high, lever_ref[1] + max(step * (g0 + 3 / N), step * (g1 + 3 / N)))
                        return KAPPA0 * cls["r_lo"] * low - gamma[s], KAPPA0 * cls["r_hi"] * high + gamma[s]
                    m_lo, m_hi = modulus(slot[p])
                    x0, x1 = max(-m_hi, cen[c, p].real - spread[p]), min(m_hi, cen[c, p].real + spread[p])
                    y0, y1 = max(-m_hi, cen[c, p].imag - spread[p]), min(m_hi, cen[c, p].imag + spread[p])
                    if x0 > x1 or y0 > y1:
                        continue
                    gx, gy = np.meshgrid(np.arange(int(np.floor(x0 / SQUARE)), int(np.floor(x1 / SQUARE)) + 1),
                                         np.arange(int(np.floor(y0 / SQUARE)), int(np.floor(y1 / SQUARE)) + 1), indexing="ij")
                    # each square is cut into SUB x SUB parts; it is kept if one part passes
                    offs = (np.arange(SUB) + 0.5) / SUB
                    a = ((gx[..., None, None] + offs[:, None]) * SQUARE
                         + 1j * (gy[..., None, None] + offs[None, :]) * SQUARE)
                    part_diag = half_diag / SUB
                    ok = (abs(a) - part_diag <= m_hi) & (abs(a) + part_diag >= m_lo)
                    ok &= abs(a - cen[c, p]) <= spread[p] + part_diag
                    mates = (sigma - kp * a) / kq
                    mate_r = (rho + abs(kp) * part_diag) / abs(kq)
                    ok &= abs(mates - cen[c, q]) <= spread[q] + mate_r
                    if q == 0:
                        ok &= (abs(mates.real) - mate_r <= c_side) & (abs(mates.imag) - mate_r <= c_side)
                    else:
                        n_lo, n_hi = modulus(slot[q])
                        ok &= (abs(mates) - mate_r <= n_hi) & (abs(mates) + mate_r >= n_lo)
                    keep = ok.any(axis=(2, 3))
                    for u, v, sub_ok, sub_mate in zip(gx[keep], gy[keep], ok[keep], mates[keep]):
                        m_all = sub_mate[sub_ok]
                        m_lo_box = complex(m_all.real.min() - mate_r, m_all.imag.min() - mate_r)
                        m_hi_box = complex(m_all.real.max() + mate_r, m_all.imag.max() + mate_r)
                        blo, bhi = cut.lo.copy(), cut.hi.copy()
                        blo[3 + slot[p]], bhi[3 + slot[p]] = u * SQUARE - gamma[slot[p]], (u + 1) * SQUARE + gamma[slot[p]]
                        blo[6 + slot[p]], bhi[6 + slot[p]] = v * SQUARE - gamma[slot[p]], (v + 1) * SQUARE + gamma[slot[p]]
                        if q == 0:
                            pad = con["const"]
                            blo[9], bhi[9] = m_lo_box.real - pad, m_hi_box.real + pad
                            blo[10], bhi[10] = m_lo_box.imag - pad, m_hi_box.imag + pad
                        else:
                            pad = gamma[slot[q]]
                            blo[3 + slot[q]], bhi[3 + slot[q]] = m_lo_box.real - pad, m_hi_box.real + pad
                            blo[6 + slot[q]], bhi[6 + slot[q]] = m_lo_box.imag - pad, m_hi_box.imag + pad
                            pad = spread[0] + con["const"]
                            blo[9], bhi[9] = cen[c, 0].real - pad, cen[c, 0].real + pad
                            blo[10], bhi[10] = cen[c, 0].imag - pad, cen[c, 0].imag + pad
                        key = (perm, gi, int(u), int(v), tuple(int(b) for b in block[c]))
                        if key in boxes:
                            boxes[key][0] = np.minimum(boxes[key][0], blo)
                            boxes[key][1] = np.maximum(boxes[key][1], bhi)
                        else:
                            boxes[key] = [blo, bhi]
            if len(boxes) > SPLIT_REGIONS:
                return None, dict(note, reason="too many pair boxes")
        for blo, bhi in boxes.values():
            blo[9:11], bhi[9:11] = np.maximum(blo[9:11], -con["cmax"]), np.minimum(bhi[9:11], con["cmax"])
            if np.all(blo <= bhi):
                found.append(Region(blo, bhi))
        note["pair_boxes"] = len(boxes)
        return found, note


def quick_fit(start, clock, data, eps, cls, steps=8):
    """Search for a fit near a chart point. Nothing is claimed if it fails, and a point it returns
    is checked like every other YES. Returns (point or None, error, number of linear programs).

    Least squares steps on the exact model with the wedge slopes held at the middle of their
    tolerance band, so that only settings of the class are visited: the unknowns are the speeds,
    the three rotor angles, c, the launch, the gap and the distance, and each tone has the modulus
    that its lever gives it. Then linear programs with the inner class rows (certified.polish)."""
    tau = clock.tau
    w_cap = 2 * np.pi * cls["f_cap"] * clock.half * (1 - 1e-12)
    q_in = cls["t_max"] / np.sqrt(1 + 2 * cls["t_max"] ** 2)
    slope = KAPPA0 * 0.5 * (cls["r_lo"] + cls["r_hi"])
    start = np.array(start, dtype=float)
    # reduced unknowns: W (3), angles (3), c (2), q (2), g, d
    v = np.r_[start[0:3], np.angle(start[3:6] + 1j * start[6:9]), start[9:13], start[13:15]]
    low = np.r_[np.full(3, -w_cap), np.full(5, -np.inf), -q_in, -q_in, cls["g_lo"], cls["d_lo"]]
    high = np.r_[np.full(3, w_cap), np.full(5, np.inf), q_in, q_in, cls["g_hi"], cls["d_hi"]]
    limit = np.r_[np.full(3, 0.05), np.full(3, 0.2), 0.5, 0.5, 0.004, 0.004, 1.0, 4.0]

    wedge = np.hypot(start[3:6], start[6:9]) > 0             # a flat element stays flat and at rest

    def point_of(u):
        lever = u[11] + DOWN * (u[10] + 3 / N)
        a = np.where(wedge, slope * lever * np.exp(1j * u[3:6]), 0.0)
        return np.r_[np.where(wedge, u[0:3], 0.0), a.real, a.imag, u[6:10], u[10:12]], a

    v = np.clip(v, low, high)
    x, a = point_of(v)
    err = certified.worst(x, tau, data)
    for _ in range(steps):
        resid = (data - chart.trace(x, tau)).ravel()
        full = chart.jacobian(x, tau).reshape(-1, 15)
        unit = np.where(wedge, a / np.where(wedge, abs(a), 1.0), 0.0)
        jac = np.empty((len(resid), 12))
        jac[:, 0:3] = full[:, 0:3]
        jac[:, 3:6] = -full[:, 3:6] * a.imag + full[:, 6:9] * a.real                    # rotor angles
        jac[:, 6:10] = full[:, 9:13]
        radial = full[:, 3:6] * unit.real + full[:, 6:9] * unit.imag                    # change of a modulus
        jac[:, 10] = full[:, 13] + radial @ (slope * DOWN)                               # gap
        jac[:, 11] = full[:, 14] + radial @ (slope * np.ones(3))                         # distance
        step = limit * np.clip(np.linalg.lstsq(jac * limit, resid, rcond=1e-7)[0], -1.0, 1.0)
        for scale in (1.0, 0.3):
            trial = np.clip(v + scale * step, low, high)
            tx, ta = point_of(trial)
            new = certified.worst(tx, tau, data)
            if new < err:
                break
        else:
            break
        v, x, a, err = trial, tx, ta, new
    if err > 8 * eps:
        return None, err, 0
    width = np.r_[np.full(3, 0.004), np.full(6, 0.06), 0.06, 0.06, 2 * q_in, 2 * q_in, 1.5, 6.0]
    top = np.r_[np.full(3, w_cap), np.full(8, np.inf), q_in, q_in, cls["g_hi"], cls["d_hi"]]
    bottom = np.r_[np.full(3, -w_cap), np.full(8, -np.inf), -q_in, -q_in, cls["g_lo"], cls["d_lo"]]
    width[0:3], width[3:6], width[6:9] = width[0:3] * wedge, width[3:6] * wedge, width[6:9] * wedge
    home = Region(np.maximum(x - width, bottom), np.minimum(x + width, top))
    try:
        point, best = certified.polish(x, home, tau, data, eps, cls, clock, steps=6)
    except ArithmeticError:
        return None, err, 0
    if point is None or not certified.in_class(point, cls, clock.half, clock.tc):
        return None, best, 6
    return point, best, 6

def pair_stage(regions, clock, data, eps, cls, report, budget):
    """Decision on the many small boxes of split_regions.

    1. One linear program per box (Lemma 11): a box whose lower bound exceeds eps is dropped.
    2. The boxes with the smallest linearized error get the full box stage; a fit ends the run.
    3. Branch and bound on the rest, one program per box: drop it by Lemma 11, or halve the speed
       interval that dominates its linearization error, or, when no speed interval dominates,
       tighten it once (Lemma 10). A point proposed by a program whose linearized error already
       meets eps is polished and checked with the exact model.
    NO needs every box dropped. Boxes left when the budget is reached, or outside the domain of the
    model bounds, forbid a NO."""
    tau = clock.tau
    ex = expansion(cls)
    report["assignments"] = len(regions)
    # 0. direct search for a fit from box centres spread evenly over the list
    stride = max(len(regions) // PAIR_STARTS, 1)
    for region in regions[::stride][:PAIR_STARTS]:
        point, err, used = quick_fit(region.centre, clock, data, eps, cls)
        report["lps"] += used
        if point is not None and err <= eps * (1 - 1e-7):
            report.update(status="YES", chart=point, native=chart.to_native(point, clock.half, clock.tc), tc=clock.tc,
                          error_upper=float(err), error_lower=None, unbounded_assignments=0, found_by="direct search",
                          regions=[r.copy() for r in regions])
            return report
    unbounded, nodes, cuts = 0, [], 0
    work, at = list(regions), 0
    while at < len(work):
        certified.check_time()
        region = work[at]
        at += 1
        try:
            low, _, s = certified.lower_bound(region, tau, data, cls)
        except ArithmeticError:
            # outside the domain of the model bounds: not examined, or, if the class allows cuts,
            # cut into parts inside the domain (section 15)
            parts, complete = (certified.subdivide(region, cls) if (cls.get("cuts") and cuts < certified.MAX_CUTS)
                               else ([], False))
            cuts += 1
            if not complete:
                unbounded += 1
            work.extend(parts)
            continue
        report["lps"] += 1
        if low > eps:
            continue
        nodes.append((low + s, region))
    report["screened"] = len(regions) - len(nodes) - unbounded if not cls.get("cuts") else len(work) - len(nodes) - cuts
    nodes.sort(key=lambda node: node[0])
    head = [node[1] for node in nodes[:PAIR_HEAD]]
    rest = [node[1] for node in nodes[PAIR_HEAD:]]

    def answer_yes(point, err, listed):
        report.update(status="YES", chart=point, native=chart.to_native(point, clock.half, clock.tc), tc=clock.tc,
                      error_upper=float(err), error_lower=None, unbounded_assignments=unbounded,
                      regions=[r.copy() for r in listed])
        return report

    if head:
        sub = certified.box_stage([r.copy() for r in head], clock, data, eps, cls, dict(report, lps=0, cells=0),
                                  40, 8, early=True)
        report["lps"] += sub["lps"]
        if sub["status"] == "YES":
            return answer_yes(sub["chart"], sub["error_upper"], sub["regions"] + rest)
        if sub["status"] != "NO":
            rest = head + rest
    if len(rest) > PAIR_OPEN:
        report.update(status="OUT", unbounded_assignments=unbounded + len(rest), regions=[r.copy() for r in rest],
                      reason="no fit found, and too many pair boxes are left for a proof that none exists")
        return report
    stack = [(r, 0) for r in rest[::-1]]
    best_point, best_err, lower_all, leaves = None, np.inf, np.inf, []
    while stack and report["lps"] < budget:
        certified.check_time()
        region, depth = stack.pop()
        try:
            low, cand, s = certified.lower_bound(region, tau, data, cls)
        except ArithmeticError:
            parts, complete = (certified.subdivide(region, cls) if (cls.get("cuts") and cuts < certified.MAX_CUTS)
                               else ([], False))
            cuts += 1
            if not complete:
                unbounded += 1
            stack += [(part, depth) for part in parts]
            continue
        report["lps"] += 1
        report["cells"] += 1
        if low > eps:
            lower_all = min(lower_all, low)
            continue
        if cand is not None and low + s <= eps:
            cand, err = certified.polish(cand, region, tau, data, eps, cls, clock)
            report["lps"] += 4
            if cand is not None and err < best_err:
                best_point, best_err = cand, err
            if best_err <= eps * (1 - 1e-7):
                return answer_yes(best_point, best_err, [region] + [r for r, _ in stack] + [r for _, r in leaves])
        if s < PAIR_LEAF or depth >= PAIR_DEPTH:
            leaves.append((low, region))
            continue
        info = ex.bounds(region.box())
        box = region.box()
        lead = box.A * (np.expm1(box.rw) - box.rw) + box.ra * np.expm1(box.rw)
        if info["lead_remainder"] > 0.5 * info["remainder"] and lead.max() > 0:
            k = int(np.argmax(lead))
            left, right = region.copy(), region.copy()
            left.hi[k] = right.lo[k] = region.centre[k]
            stack += [(left, depth + 1), (right, depth + 1)]
            continue
        before = region.half.copy()
        try:
            new, _ = certified.tighten(region, tau, data, eps, cls)
        except ArithmeticError:
            leaves.append((low, region))
            continue
        report["lps"] += 30
        if new is None:
            lower_all = min(lower_all, eps)
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.nanmin(np.where(before > 0, new.half / before, 1.0))
        if ratio > 0.97:
            leaves.append((low, new))
        else:
            stack.append((new, depth + 1))
    unbounded += len(stack)
    report["unbounded_assignments"] = unbounded
    report["regions"] = [r.copy() for _, r in leaves] + [r.copy() for r, _ in stack]
    if leaves:
        lower_all = min(lower_all, min(low for low, _ in leaves))
    report["error_lower"] = float(lower_all) if np.isfinite(lower_all) else None
    report["error_upper"] = float(best_err) if best_point is not None else None
    if unbounded:
        report["status"] = "OUT"
        report["reason"] = "pair boxes left unexamined or outside the domain of the model bounds; nothing is claimed"
    elif not leaves:
        report["status"] = "NO"
        report["reason"] = "every pair box is excluded by the linear programs"
    else:
        report["status"] = "UNDECIDED"
    return report


def decide(times, data, eps, cls=certified.BENCH, max_cells=200, rounds=16, retry=True, split=True, effort=1,
           seconds=None):
    """joint.solve with a time limit: after that many seconds the answer is OUT (no claim)."""
    certified.DEADLINE = None if seconds is None else time.perf_counter() + float(seconds)
    try:
        return solve(times, data, eps, cls, max_cells, rounds, retry, split, effort)
    except TimeoutError:
        return dict(status="OUT", stage="joint", lps=0, cells=0, separation_turns=float("nan"),
                    reason="the time limit was reached; nothing is claimed")
    finally:
        certified.DEADLINE = None


def solve(times, data, eps, cls=certified.BENCH, max_cells=200, rounds=16, retry=True, split=True, effort=1):
    """Certified decision; the joint stage is used when certified.decide answers OUT.

    retry: if the answer after the joint stage is still OUT, the boxes are formed again from the
    same cells with another block size (larger when there were too many boxes, smaller when a box
    left the domain of the model bounds) and the box stage is repeated. This only runs after an
    OUT, so it cannot change an answer.

    effort: a factor on the work limits of those repeats (numbers of boxes and of linear
    programs). The limits decide only when the solver gives up with OUT; no proof depends on them.
    effort=1 is the setting of every run reported for simulated scans."""
    if cls.get("wedges", 3) == 3 and not cls.get("joint_first"):
        report = certified.decide(times, data, eps, cls)
        report["stage"] = "separate"
        if report["status"] != "OUT":
            return report
        first = report
    else:
        first = dict(separation_turns=float("nan"))
    clock = certified.Clock(times)
    z = data[:, 0] + 1j * data[:, 1]
    stage = Joint(clock, z, eps, cls)
    status, cells, info = stage.locate()
    report = dict(status=status, stage="joint", separation_turns=first["separation_turns"], lps=0, cells=0, joint=info)
    if status != "OK":
        report["reason"] = info.get("reason")
        return report
    info["final_cells"], info["half_width"] = len(cells["keys"]), cells["h"]

    def attempt(size, limit, budget):
        regions, groups = stage.regions(cells, size)
        result = dict(report, block=size, groups=groups)
        if not regions:
            result.update(status="NO", reason="no assignment of the tones to the rotor slots is compatible with the class")
            return result
        if len(regions) > limit:
            result.update(status="OUT", reason="too many separate boxes after the joint stage")
            return result
        return certified.box_stage(regions, clock, data, eps, cls, result, max_cells, rounds, early=True, budget=budget)

    result = attempt(BLOCK, MAX_REGIONS, None)
    tried = [(BLOCK, result["status"])]
    wide = cells["radius"] > R_DEG
    mostly_pairs = split and float(np.mean(wide.sum(axis=1) == 2)) > 0.5       # then regrouping cannot help
    if retry and result["status"] == "OUT" and not mostly_pairs:
        many = result.get("reason", "").startswith("too many")
        for size in ((2 * BLOCK, 4 * BLOCK, 8 * BLOCK) if many else (BLOCK // 2, BLOCK // 4)):
            again = attempt(size, (MAX_REGIONS if many else RETRY_REGIONS) * effort, RETRY_BUDGET * effort)
            again["lps"] += result["lps"]
            tried.append((size, again["status"]))
            result = again
            if result["status"] != "OUT" or result.get("reason", "").startswith("too many") != many:
                break
    if split and result["status"] == "OUT":
        # Last resort: cells in which only a combination of two coefficients is fixed get small
        # boxes of their own (split_regions). Runs only after an OUT.
        regions, note = stage.split_regions(cells)
        if regions is None:
            result["reason"] = note.get("reason")
            tried.append(("pairs", "OUT"))
        else:
            again = dict(report, block="pairs", pairs=note)
            if not regions:
                again.update(status="NO", reason="the class admits no split of the two tones in any cell")
            else:
                again = pair_stage(regions, clock, data, eps, cls, again, SPLIT_BUDGET * effort)
            again["lps"] += result["lps"]
            tried.append(("pairs", again["status"]))
            result = again
    result["attempts"] = tried
    return result

if __name__ == "__main__":
    constants = mode_constants(certified.BENCH)
    print("combination tones kept as columns:", len(constants["modes"]))
    for mode, bound in sorted(constants["per_slot"].items(), key=lambda kv: -kv[1]):
        print("   mode %-12s bound %7.3f um" % (str(mode), 1000 * bound))
    print("all other tones together, with the tail: %.3f um" % (1000 * constants["rest"]))
    print("sum of bound times |k| (orbit maxima): %.2f um per unit of cell half width"
          % (1000 * float(np.sum(constants["rho"] * abs(constants["modes"]).sum(axis=1)))))
    print("noise at the final half width %.5f and tolerance 10 um: %.3f um"
          % (H0 / 2 ** LEVELS, 1000 * (constants["rest"] + np.sqrt(2) * 0.010 + NUM + H0 / 2 ** LEVELS
                                      * float(np.sum(constants["rho"] * abs(constants["modes"]).sum(axis=1)))
                                      + 3 * class_constants(certified.BENCH)["A_hi"] * (H0 / 2 ** LEVELS) ** 3 / 6)))
