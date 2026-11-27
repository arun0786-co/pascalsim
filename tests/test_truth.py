import csv
import subprocess
import sys
from collections import Counter

ROWS = "truth/rows.csv"
README = "truth/macrograd_cuda_README.md"


def rows():
    return list(csv.DictReader(open(ROWS)))


def test_extract_is_up_to_date(tmp_path):
    before = open(ROWS).read()
    subprocess.run([sys.executable, "truth/extract.py"], check=True, capture_output=True)
    assert open(ROWS).read() == before


def test_every_value_is_on_its_line():
    lines = open(README).read().splitlines()
    for r in rows():
        assert r["as_printed"] in lines[int(r["line"]) - 1], r["id"]


def test_row_counts():
    c = Counter(r["table"] for r in rows())
    assert c["vector_add"] == 1
    assert c["elementwise"] == 9          # 4 ops x fwd/bwd + memcpy
    assert c["reduction"] == 4
    assert c["softmax"] == 12
    assert c["matmul_naive"] == 15        # rows, cols, cublas x 5 sizes
    assert c["matmul_tiled"] == 20
    assert c["matmul_blocked"] == 21      # 4 x 5 + the 68 register case
    assert c["resources"] == 7


def test_four_calibration_rows():
    cal = [r["id"] for r in rows() if r["role"] == "calibration"]
    assert sorted(cal) == sorted([
        "elementwise/relu_forward/n=16777223",
        "matmul_naive/cols/2048",
        "reduction/atomic/n=16777223",
        "cross_entropy/thread_per_row/64x10",
    ])


def test_matmul_ms_from_gflops():
    r = {x["id"]: x for x in rows()}
    # README: naive rows at 4096 is 52.5 GFLOPS (2617 ms)
    assert abs(float(r["matmul_naive/rows/4096"]["ms"]) - 2617) < 2
