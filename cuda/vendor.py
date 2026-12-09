"""Copy the device code of the measured kernels out of macrograd-cuda.

Each snippet runs from a start line to the line before an end line, both
matched as exact text, and is copied byte for byte. Its sha256 goes into
cuda/vendor.lock, so a later run notices when the source changed. Host
code (launches, tests, cuBLAS, CUB) is left behind; cuda/instances.cu
names the template arguments the host code launches with.

The 1d matmul is copied a second time with __launch_bounds__ removed: the
README times it that way too (68 registers, 1447 GFLOPS at 4096).

Snippets are read from COMMIT, the commit of the README snapshot in truth/,
so the code and the measured times belong together even after the source
repo moves on.

Phase 3 kernels (--phase3) come from a later commit, COMMIT3, the commit of
the phase 3 README snapshot, and go to cuda/src3 with their own lock file.

usage: python cuda/vendor.py /path/to/macrograd-cuda [--check] [--phase3]
"""

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "src")
LOCK = os.path.join(HERE, "vendor.lock")
COMMIT = "762c972705f45c31b5ffab35f4f264216ef88d6a"

SNIPPETS = [
    # name, file, first line (starts with), stop before (starts with)
    ("vector_add", "kernels/vector_add.cu", "__global__ void vector_add(", "void vector_add_cpu("),
    ("elementwise", "kernels/elementwise.cu", "struct Relu {", "// the CPU version"),
    ("reduction", "kernels/reduction.cu", "const int THREADS = 256;", "// ---- launches."),
    ("softmax", "kernels/softmax.cu", "const int THREADS = 256;", "// ---- launches ----"),
    ("matmul_naive", "kernels/matmul_naive.cu", "const int TILE = 32;", "// ---- launches ----"),
    ("matmul_tiled", "kernels/matmul_tiled.cu", "const int NAIVE = 32;", "// ---- launches ----"),
    ("matmul_blocked", "kernels/matmul_blocked.cu", "// the 32 x 32 tiled version", "// ---- launches ----"),
    ("cross_entropy", "kernels/cross_entropy.cu", "const int THREADS = 256;", "// ---- launches ----"),
    ("optim", "kernels/optim.cu", "const int THREADS = 256;", "int blocks_for("),
    ("linear_matmul", "kernels/linear.cu", "// the tile sizes: a block makes", "// scratch space for the parts"),
    ("linear_colsum", "kernels/linear.cu", "// db[o] += sum over r", "void launch_column_sum("),
]

COMMIT3 = "b6a8d59d4caf49ebdef982b4a9ba2bf98d5dc9e2"
SNIPPETS3 = [
    ("transpose", "kernels/transpose.cu", "const int TILE = 32, ROWS = 8;", "typedef void (*Launch)"),
    ("layer_norm", "kernels/layer_norm.cu", "const int THREADS = 256;", "// ---- launches ----"),
    ("rms_norm", "kernels/rms_norm.cu", "const int THREADS = 256;", "// ---- launches ----"),
    ("cumsum", "kernels/cumsum.cu", "const int THREADS = 256, PER_THREAD = 4", "// ---- launches ----"),
    ("elementwise", "kernels/elementwise.cu", "struct Relu {", "// the CPU version"),
]


def cut(lines, start, stop):
    a = next(i for i, l in enumerate(lines) if l.startswith(start))
    b = next(i for i in range(a + 1, len(lines)) if lines[i].startswith(stop))
    return a + 1, b, "".join(lines[a:b])


def main(src, check=False, phase3=False):
    commit, snippets, out_dir, lock_path = (COMMIT3, SNIPPETS3, OUT + "3", LOCK.replace(".lock", "3.lock")) if phase3 \
        else (COMMIT, SNIPPETS, OUT, LOCK)
    old = json.load(open(lock_path)) if os.path.exists(lock_path) else {}
    lock = {"source_commit": commit, "snippets": {}}
    os.makedirs(out_dir, exist_ok=True)
    for name, path, start, stop in snippets:
        text_all = subprocess.run(["git", "-C", src, "show", f"{commit}:{path}"], capture_output=True,
                                  text=True, check=True).stdout
        lines = text_all.splitlines(keepends=True)
        first, last, text = cut(lines, start, stop)
        sha = hashlib.sha256(text.encode()).hexdigest()
        lock["snippets"][name] = {"file": path, "lines": [first, last], "sha256": sha}
        prev = old.get("snippets", {}).get(name, {}).get("sha256")
        if check:
            print(f"{name:15s} {'same' if prev == sha else 'CHANGED'}")
            continue
        header = f"// copied from macrograd-cuda {path} lines {first}-{last}, commit {commit[:12]}\n\n"
        open(os.path.join(out_dir, name + ".cu"), "w").write(header + text)
        if name == "matmul_blocked" and not phase3:
            # the same 1d kernel without __launch_bounds__, under another name
            i = text.index("template <int BM, int BN, int BK, int TM>\n__global__ void __launch_bounds__")
            j = text.index("// ---- 2. 2d blocking")
            free = text[i:j].replace("__launch_bounds__(BM / TM * BN, 2) matmul_1d", "matmul_1d_free")
            assert "matmul_1d_free" in free
            open(os.path.join(OUT, "matmul_1d_free.cu"), "w").write(
                f"// matmul_1d from macrograd-cuda {path}, commit {commit[:12]}, with\n"
                "// __launch_bounds__ removed (the README's 68 register case)\n\n" + free)
    if not check:
        json.dump(lock, open(lock_path, "w"), indent=1)
        print(f"vendored {len(snippets)} snippets from {commit[:12]}")


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv, "--phase3" in sys.argv)
