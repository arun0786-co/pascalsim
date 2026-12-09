"""Phase 3 rows: the tables of kernels added to macrograd-cuda after the
phase 1 and 2 snapshot, from a copy of its README at the commit in SOURCE.

Only new kernels are taken (batch A: transpose, layer norm, rms norm,
prefix sum, silu). The rows are written to truth/rows3.csv; this script
prints only counts and ids, so the times are not looked at before the
model is run on them once.

usage: python truth/extract3.py [--ids]
"""

import csv
import hashlib
import os
import sys

from extract import ms_of, short, tables

HERE = os.path.dirname(os.path.abspath(__file__))
README = os.path.join(HERE, "macrograd_cuda_README_phase3.md")
OUT = os.path.join(HERE, "rows3.csv")
SOURCE = "macrograd-cuda b6a8d59d4caf49ebdef982b4a9ba2bf98d5dc9e2"
SHA256 = "f31308955393512e2e95351fd033281fbec1f87bfc07e3869ee1041018181adf"

# column header in the README -> kernel name in the id
COLUMNS = {
    "Transpose": {"Naive": "naive", "Tiled": "tiled", "Padded": "padded"},
    "Layer norm": {"Forward": "forward", "`dx`": "dx", "`dgamma`, `dbeta`": "dgamma_dbeta"},
    "RMS norm": {"Forward": "forward", "`dx`": "dx", "`dgamma`": "dgamma"},
    "Prefix sum (cumsum)": {"Rows": "rows", "Tiles": "tiles", "Backward (auto)": "backward_auto"},
}
TABLE = {"Transpose": "transpose", "Layer norm": "layer_norm", "RMS norm": "rms_norm", "Prefix sum (cumsum)": "cumsum"}


def main():
    raw = open(README, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "README changed: line numbers may be wrong"
    out = []
    for heading, rows in tables(raw.decode().splitlines()):
        header, body = rows[0][1], rows[1:]
        if heading in COLUMNS:
            cols = COLUMNS[heading]
            assert set(cols) == set(header[1:]), (heading, header)
            for line, c in body:
                shape = c[0].replace(" ", "")
                for h, cell in zip(header[1:], c[1:]):
                    out.append({"table": TABLE[heading], "line": line, "kernel": cols[h], "shape": shape,
                                "ms": ms_of(cell), "as_printed": cell})
        elif heading == "Elementwise ops":
            for line, c in body:
                if short(c[0]) == "silu":
                    for k, cell in (("silu forward", c[1]), ("silu backward", c[2])):
                        out.append({"table": "elementwise", "line": line, "kernel": k, "shape": "n=16777223",
                                    "ms": ms_of(cell), "as_printed": cell})
    for r in out:
        assert r["ms"] is not None, r["line"]
        r["ms"] = f"{r['ms']:.6g}"
        r["role"] = "phase3"
        r["id"] = f"{r['table']}/{r['kernel']}/{r['shape']}".replace(" ", "_")
    ids = [r["id"] for r in out]
    assert len(ids) == len(set(ids)), "duplicate ids"
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "table", "line", "kernel", "shape", "ms", "as_printed", "role"])
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} phase 3 rows from {SOURCE}")
    if "--ids" in sys.argv:
        print("\n".join(ids))


if __name__ == "__main__":
    main()
