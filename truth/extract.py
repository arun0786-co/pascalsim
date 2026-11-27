"""Turn the measured tables in macrograd-cuda's README into truth/rows.csv.

Every number was measured on a GTX 1080 Ti (CUDA 12.4, 12.9 for register
blocking, nvcc -O3 -arch=native, mean of 100 launches after a warmup).
truth/macrograd_cuda_README.md is a copy of the README at the commit in
SOURCE below; its sha256 is checked so the line numbers stay valid.

Each output row: id, table, line (in the README), kernel, shape, ms, as
printed (the cell text), role. Times are converted to ms:
  "0.371 ms, 361.5 GB/s" -> 0.371
  "48.8 GFLOPS" for n x n matmul -> 2 n^3 / GFLOPS
  "0.255 ms (50 GFLOPS)" -> 0.255

The occupancy column of the resources table goes to truth/occupancy.csv,
which the simulator's occupancy calculator must match exactly.

role: calibration (used to fit one constant), phase1 (held out, scored),
phase2 (held out until a second freeze), not_simulated.

usage: python truth/extract.py
"""

import csv
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
README = os.path.join(HERE, "macrograd_cuda_README.md")
OUT = os.path.join(HERE, "rows.csv")
SOURCE = "macrograd-cuda 762c972705f45c31b5ffab35f4f264216ef88d6a"
SHA256 = "e1f8c6647b722162afbbd7d27ddc33316d63416aa63267671bc88577b1f2372c"

# one constant fitted on each of these (see docs/method.md)
CALIBRATION = {
    ("elementwise", "relu forward", "n=16777223"),
    ("matmul_naive", "cols", "2048"),
    ("reduction", "atomic", "n=16777223"),
    ("cross_entropy", "thread per row", "64x10"),  # not in a table; added below
}


def tables(lines):
    """Yield (heading, [(line_no, cells), ...]) for each markdown table."""
    heading, rows = None, []
    for i, l in enumerate(lines, 1):
        if l.startswith("#"):
            heading = l.strip("# \n")
        if l.startswith("|"):
            cells = [c.strip() for c in l.strip().strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            rows.append((i, cells))
        elif rows:
            yield heading, rows
            rows = []
    if rows:
        yield heading, rows


def ms_of(cell):
    m = re.match(r"([\d.]+) ms", cell)
    return float(m.group(1)) if m else None


def gflops(cell):
    m = re.match(r"([\d.]+)", cell)
    return float(m.group(1)) if m else None


def short(name):
    """Kernel label from the first column."""
    name = name.replace("`", "")
    name = re.split(r"[:(]", name)[0]
    return re.sub(r"\s+", " ", name.replace(" = ", "=")).strip()


def emit(out, table, line, kernel, shape, ms, cell, role="phase1"):
    out.append({"table": table, "line": line, "kernel": kernel, "shape": shape,
                "ms": f"{ms:.6g}", "as_printed": cell, "role": role})


def matmul_rows(out, table, rows, header, role_of=lambda k: "phase1"):
    sizes = [int(s) for s in header[1:6]]
    for line, c in rows:
        k = short(c[0])
        role = "not_simulated" if "cublas" in k.lower() else role_of(k)
        for n, cell in zip(sizes, c[1:6]):
            g = gflops(cell)
            emit(out, table, line, k, str(n), 2 * n**3 / g / 1e6, cell, role)


def main():
    raw = open(README, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "README changed: line numbers may be wrong"
    lines = raw.decode().splitlines()
    out, occ = [], []
    n = "n=16777223"
    for heading, rows in tables(lines):
        header = rows[0][1]
        body = rows[1:]
        if heading == "Vector add":
            for line, c in body:
                emit(out, "vector_add", line, "vector add", n, ms_of(c[1]), c[1])
        elif heading == "Elementwise ops":
            for line, c in body:
                k = short(c[0])
                if k.startswith("cudaMemcpy"):
                    emit(out, "elementwise", line, "memcpy d2d", "64MiB", ms_of(c[1]), c[1])
                    continue
                emit(out, "elementwise", line, f"{k} forward", n, ms_of(c[1]), c[1])
                emit(out, "elementwise", line, f"{k} backward", n, ms_of(c[2]), c[2])
        elif heading == "Sum reduction":
            for line, c in body:
                k = short(c[0])
                role = "not_simulated" if "cub" in k else "phase1"
                emit(out, "reduction", line, k.replace("warp shuffle", "shuffle").replace("shared memory", "shared tree"),
                     n, ms_of(c[1]), c[1], role)
        elif heading == "Softmax per row":
            shapes = [h.replace(" ", "") for h in header[1:4]]
            for line, c in body:
                k = short(c[0])
                if k.startswith("cudaMemcpy"):
                    continue  # same row as the elementwise table
                for s, cell in zip(shapes, c[1:4]):
                    emit(out, "softmax", line, k, s, ms_of(cell), cell)
        elif heading == "Matmul: naive":
            matmul_rows(out, "matmul_naive", body, header)
        elif heading == "Matmul: tiled with shared memory":
            matmul_rows(out, "matmul_tiled", body, header)
        elif heading == "Matmul: register blocking":
            matmul_rows(out, "matmul_blocked", body, header)
        elif heading == "Matmul: 128-bit loads and a transposed A tile":
            matmul_rows(out, "matmul_float4", body, header, lambda k: "phase2")
        elif heading == "Linear layer":
            for line, c in body:
                s = c[0].replace(" ", "")
                for k, cell in zip(header[1:5], c[1:5]):
                    role = "not_simulated" if "cuBLAS" in k else "phase2"
                    emit(out, "linear", line, k.lower(), s, ms_of(cell), cell, role)
        elif heading == "Cross entropy":
            for line, c in body:
                s = c[0].replace(" ", "")
                for k, cell in zip(header[1:5], c[1:5]):
                    emit(out, "cross_entropy", line, k.lower(), s, ms_of(cell), cell, "phase2")
        elif heading == "SGD and Adam":
            for line, c in body:
                s = c[0].split("(")[0].strip().replace(",", "")
                for k, cell in zip(header[1:3], c[1:3]):
                    emit(out, "optim", line, k.lower(), s, ms_of(cell), cell, "phase2")
        elif heading == "Matmul: what each kernel asks of the GPU":
            # a second timing of each matmul at 4096, and the occupancy to match exactly
            for line, c in body:
                k = short(c[0]).split(",")[0]
                role = "not_simulated" if "cublas" in k.lower() else "phase1"
                emit(out, "resources", line, k, "4096", float(c[6]), c[6], role)
                if c[4]:
                    occ.append({"line": line, "kernel": k, "threads": c[1], "registers": c[2],
                                "shared": c[3], "blocks_per_sm": c[4], "occupancy": c[5]})
        elif heading == "Matmul: small shapes, split K" and header[0].startswith("Rows"):
            for line, c in body:
                s = c[0].replace(" ", "")
                for k, cell in zip(header[1:7], c[1:7]):
                    role = "not_simulated" if "cuBLAS" in k else "phase2"
                    emit(out, "linear_auto", line, k.lower(), s, float(cell), cell, role)
        elif heading == "Matmul: small shapes, split K":
            for line, c in body:
                s = c[0].replace(" ", "")
                for k, cell in zip(header[1:7], c[1:7]):
                    emit(out, "split_k", line, k, s, float(cell), cell, "phase2")
    # the batch-64 cross-entropy forward is only given in the text
    for i, l in enumerate(lines, 1):
        if "the forward kernel takes 2.8" in l:
            emit(out, "cross_entropy", i, "thread per row", "64x10", 0.0028, "2.8 µs", "calibration")
        if "it gets 1447 GFLOPS at 4096" in l:
            # 1d kernel without __launch_bounds__: 68 registers, 1 block per SM
            emit(out, "matmul_blocked", i, "1d 68 registers", "4096", 2 * 4096**3 / 1447 / 1e6, "1447 GFLOPS")
    for r in out:
        if (r["table"], r["kernel"], r["shape"]) in CALIBRATION:
            r["role"] = "calibration"
    for i, r in enumerate(out):
        r["id"] = f"{r['table']}/{r['kernel']}/{r['shape']}".replace(",", "").replace(" ", "_")
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids)), "duplicate ids"
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "table", "line", "kernel", "shape", "ms", "as_printed", "role"])
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(HERE, "occupancy.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(occ[0]))
        w.writeheader()
        w.writerows(occ)
    by = {}
    for r in out:
        by[r["role"]] = by.get(r["role"], 0) + 1
    print(f"{len(out)} rows from {SOURCE}: {by}")


if __name__ == "__main__":
    main()
