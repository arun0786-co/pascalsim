"""Score predictions against the measured rows, with the targets and
ordering claims fixed in docs/method.md before any result.

usage: python report/score.py results/dev.csv [results/phase2.csv]
"""

import csv
import sys
from statistics import median


def load(paths):
    rows = {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            rows[r["id"]] = r
    return rows


def err(r):
    return float(r["predicted_ms"]) / float(r["measured_ms"]) - 1


GROUPS = [
    # name, id prefixes, extra filter, target on mean |error| (or each, if "each")
    ("streaming (vector add, elementwise, memcpy)", ("vector_add/", "elementwise/"), None, 0.10, "each"),
    ("shuffle reduction", ("reduction/shuffle",), None, 0.10, "each"),
    ("shared tree reduction", ("reduction/shared_tree",), None, 0.25, "each"),
    ("naive matmul", ("matmul_naive/", "matmul_tiled/naive"), None, 0.25, "mean"),
    ("softmax", ("softmax/",), None, 0.25, "mean"),
    ("tiled and blocked matmul, 1024 and up", ("matmul_tiled/tiled", "matmul_blocked/"), lambda r: int(r["id"].rsplit("/", 1)[1]) >= 1024, 0.30, "mean"),
    ("matmuls at 4096, second timing (resources table)", ("resources/",), None, None, "mean"),
    ("cross entropy", ("cross_entropy/",), lambda r: r["role"] != "calibration", None, "mean"),
    ("optimizers", ("optim/",), None, None, "mean"),
    ("linear layer", ("linear/", "linear_auto/"), None, None, "mean"),
    ("split K sweep", ("split_k/",), None, None, "mean"),
    ("float4 matmul table", ("matmul_float4/",), None, None, "mean"),
    # phase 3
    ("silu", ("elementwise/silu",), None, 0.10, "each"),
    ("transpose", ("transpose/",), None, 0.20, "mean"),
    ("layer norm and rms norm", ("layer_norm/", "rms_norm/"), None, 0.20, "mean"),
    ("prefix sum", ("cumsum/",), None, 0.25, "mean"),
]

# phase 3 tables: rank correlation of predicted and measured times, target 0.8
RANKED = [("transpose", "transpose/"), ("layer norm", "layer_norm/"), ("rms norm", "rms_norm/"), ("prefix sum", "cumsum/")]


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = k
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def groups(rows):
    out = []
    for name, prefixes, keep, target, kind in GROUPS:
        g = [r for r in rows.values() if r["id"].startswith(prefixes) and r["role"] != "calibration" and (keep is None or keep(r))]
        if not g:
            continue
        e = [abs(err(r)) for r in g]
        mean = sum(e) / len(e)
        if target is None:
            verdict = ""
        elif kind == "each":
            verdict = "hit" if max(e) <= target else "miss"
        else:
            verdict = "hit" if mean <= target else "miss"
        out.append((name, len(g), mean, median(e), max(e), target, kind, verdict))
    return out


def ms(rows, rid):
    r = rows.get(rid)
    return float(r["predicted_ms"]) if r else None, float(r["measured_ms"]) if r else None


def claims(rows):
    """Each claim is checked on the predictions, and on the measurements too,
    so a claim the README makes loosely is visible."""
    sizes = [256, 512, 1024, 2048, 4096]
    out = []

    def add(text, pred, meas):
        if pred is None:
            return
        out.append((text, pred, meas))

    def both(f):
        try:
            return f(0), f(1)
        except TypeError:
            return None, None

    def get(rid, i):
        return ms(rows, rid)[i]

    p, m = both(lambda i: all(get(f"matmul_naive/rows/{n}", i) > get(f"matmul_naive/cols/{n}", i) for n in sizes))
    add("naive: rows slower than cols at every size", p, m)
    p, m = both(lambda i: get("matmul_naive/rows/4096", i) / 4096**3 > get("matmul_naive/rows/2048", i) / 2048**3)
    add("naive rows: lower GFLOPS at 4096 than at 2048", p, m)
    p, m = both(lambda i: all(get(f"matmul_tiled/tiled_T=16/{n}", i) < get(f"matmul_tiled/tiled_T=32/{n}", i) for n in (256, 512)))
    add("tiled: T=16 faster up to 512", p, m)
    p, m = both(lambda i: all(get(f"matmul_tiled/tiled_T=32/{n}", i) < get(f"matmul_tiled/tiled_T=16/{n}", i) for n in (1024, 2048, 4096)))
    add("tiled: T=32 faster from 1024", p, m)
    p, m = both(lambda i: all(get(f"matmul_blocked/2d/{n}", i) > max(get(f"matmul_blocked/1d/{n}", i), get(f"matmul_blocked/tiled_T=32/{n}", i)) for n in (256, 512)))
    add("blocked: 2d slowest at 512 and below", p, m)
    p, m = both(lambda i: all(get(f"matmul_blocked/2d/{n}", i) < get(f"matmul_blocked/1d/{n}", i) for n in (2048, 4096)))
    add("blocked: 2d faster than 1d from 2048", p, m)
    p, m = both(lambda i: get("matmul_blocked/1d_68_registers/4096", i) > 1.5 * get("matmul_blocked/1d/4096", i))
    add("1d: 68 registers over 1.5 times slower than 64", p, m)
    p, m = both(lambda i: get("softmax/online/65536x256", i) > get("softmax/block/65536x256", i))
    add("softmax: online slower than block at 256 columns", p, m)
    p, m = both(lambda i: all(get(f"softmax/online/{s}", i) < get(f"softmax/block/{s}", i) for s in ("4096x4096", "256x65536")))
    add("softmax: online faster than block on longer rows", p, m)
    p, m = both(lambda i: 2.2 < get("reduction/shared_tree/n=16777223", i) / get("reduction/shuffle/n=16777223", i) < 3.2)
    add("reduction: shuffle 2.2 to 3.2 times faster than the shared tree", p, m)
    p, m = both(lambda i: get("softmax/backward/65536x256", i) < 1.05 * get("elementwise/memcpy_d2d/64MiB", i) * 2)
    add("softmax backward at 256 columns near copy speed (16 vs 8 bytes per value)", p, m)
    return out


def choices(rows):
    """For each split K shape: the layout measured fastest, the one predicted
    fastest, and how much slower the predicted choice really is."""
    shapes = sorted({r["id"].split("/")[2] for r in rows.values() if r["id"].startswith("split_k/")},
                    key=lambda s: [int(x) for x in s.split("x")])
    out = []
    for sh in shapes:
        g = {r["id"].split("/")[1]: r for r in rows.values() if r["id"].startswith("split_k/") and r["id"].endswith("/" + sh)}
        best_m = min(g, key=lambda k: float(g[k]["measured_ms"]))
        best_p = min(g, key=lambda k: float(g[k]["predicted_ms"]))
        cost = float(g[best_p]["measured_ms"]) / float(g[best_m]["measured_ms"]) - 1
        out.append((sh, best_m, best_p, cost))
    return out


def main(paths):
    rows = load(paths)
    print("| group | rows | mean abs error | median | largest | target | |")
    print("|---|---:|---:|---:|---:|---|---|")
    for name, n, mean, med, mx, target, kind, verdict in groups(rows):
        t = "" if target is None else f"{'each' if kind == 'each' else 'mean'} within {100 * target:.0f}%"
        print(f"| {name} | {n} | {100 * mean:.1f}% | {100 * med:.1f}% | {100 * mx:.1f}% | {t} | {verdict} |")
    rk = [(name, [r for r in rows.values() if r["id"].startswith(pre)]) for name, pre in RANKED]
    rk = [(name, g) for name, g in rk if len(g) > 2]
    if rk:
        print()
        print("| table | rows | rank correlation | target 0.8 |")
        print("|---|---:|---:|---|")
        for name, g in rk:
            rho = spearman([float(r["predicted_ms"]) for r in g], [float(r["measured_ms"]) for r in g])
            print(f"| {name} | {len(g)} | {rho:.2f} | {'hit' if rho >= 0.8 else 'miss'} |")
    cl = claims(rows)
    if cl:
        print()
        print("| ordering claim | predicted | measured |")
        print("|---|---|---|")
        for text, p, m in cl:
            print(f"| {text} | {'yes' if p else 'no'} | {'yes' if m else 'no'} |")
        hits = sum(1 for _, p, m in cl if p == m)
        print(f"\n{hits} of {len(cl)} claims come out the same way as the measurements.")
    ch = choices(rows)
    if ch:
        print()
        print("| M x N x K | fastest measured | fastest predicted | measured cost of the predicted choice |")
        print("|---|---|---|---:|")
        for sh, m, p, c in ch:
            print(f"| {sh} | {m.replace('_', ' ')} | {p.replace('_', ' ')} | {100 * c:+.1f}% |")
        same = sum(1 for _, m, p, _ in ch if m == p)
        print(f"\nSame choice for {same} of {len(ch)} shapes; following the model costs {100 * median([c for *_, c in ch]):.1f}% at the median, {100 * max(c for *_, c in ch):.1f}% at worst.")


if __name__ == "__main__":
    main(sys.argv[1:])
