"""Copy the device code of the measured kernels out of macrograd-cuda.

Each snippet runs from a start line to the line before an end line, both
matched as exact text, and is copied byte for byte. Its sha256 goes into
cuda/vendor.lock, so a later run notices when the source changed. Host
code (launches, tests, cuBLAS, CUB) is left behind; cuda/instances.cu
names the template arguments the host code launches with.

The 1d matmul is copied a second time with __launch_bounds__ removed: the
README times it that way too (68 registers, 1447 GFLOPS at 4096).

usage: python cuda/vendor.py /path/to/macrograd-cuda [--check]
"""

import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "src")
LOCK = os.path.join(HERE, "vendor.lock")

SNIPPETS = [
    # name, file, first line (starts with), stop before (starts with)
    ("vector_add", "kernels/vector_add.cu", "__global__ void vector_add(", "void vector_add_cpu("),
    ("elementwise", "kernels/elementwise.cu", "struct Relu {", "// the CPU version"),
    ("reduction", "kernels/reduction.cu", "const int THREADS = 256;", "// ---- launches."),
    ("softmax", "kernels/softmax.cu", "const int THREADS = 256;", "// ---- launches ----"),
    ("matmul_naive", "kernels/matmul_naive.cu", "const int TILE = 32;", "// ---- launches ----"),
    ("matmul_tiled", "kernels/matmul_tiled.cu", "const int NAIVE = 32;", "// ---- launches ----"),
    ("matmul_blocked", "kernels/matmul_blocked.cu", "// the 32 x 32 tiled version", "// ---- launches ----"),
]


def cut(lines, start, stop):
    a = next(i for i, l in enumerate(lines) if l.startswith(start))
    b = next(i for i in range(a + 1, len(lines)) if lines[i].startswith(stop))
    return a + 1, b, "".join(lines[a:b])


def main(src, check=False):
    commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    old = json.load(open(LOCK)) if os.path.exists(LOCK) else {}
    lock = {"source_commit": commit, "snippets": {}}
    os.makedirs(OUT, exist_ok=True)
    for name, path, start, stop in SNIPPETS:
        lines = open(os.path.join(src, path)).readlines()
        first, last, text = cut(lines, start, stop)
        sha = hashlib.sha256(text.encode()).hexdigest()
        lock["snippets"][name] = {"file": path, "lines": [first, last], "sha256": sha}
        prev = old.get("snippets", {}).get(name, {}).get("sha256")
        if check:
            print(f"{name:15s} {'same' if prev == sha else 'CHANGED'}")
            continue
        header = f"// copied from macrograd-cuda {path} lines {first}-{last}, commit {commit[:12]}\n\n"
        open(os.path.join(OUT, name + ".cu"), "w").write(header + text)
        if name == "matmul_blocked":
            # the same 1d kernel without __launch_bounds__, under another name
            i = text.index("template <int BM, int BN, int BK, int TM>\n__global__ void __launch_bounds__")
            j = text.index("// ---- 2. 2d blocking")
            free = text[i:j].replace("__launch_bounds__(BM / TM * BN, 2) matmul_1d", "matmul_1d_free")
            assert "matmul_1d_free" in free
            open(os.path.join(OUT, "matmul_1d_free.cu"), "w").write(
                f"// matmul_1d from macrograd-cuda {path}, commit {commit[:12]}, with\n"
                "// __launch_bounds__ removed (the README's 68 register case)\n\n" + free)
    if not check:
        json.dump(lock, open(LOCK, "w"), indent=1)
        print(f"vendored {len(SNIPPETS)} snippets from {commit[:12]}")


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv)
