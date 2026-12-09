# pascalsim

A GPU simulator that runs real CUDA kernels and predicts how long they take on an NVIDIA GTX 1080 Ti. Its predictions are checked against 211 times measured on a real 1080 Ti, and the results are reported as they came out, including where the model is wrong.

The kernels and the measured times come from [macrograd-cuda](https://github.com/arun0786-co/macrograd-cuda), a set of CUDA kernels written from scratch for a small autograd library: elementwise ops, reductions, softmax, cross entropy, optimizers and several matmuls, each timed on a 1080 Ti.

![predicted against measured time](docs/img/predicted_vs_measured.png)

## Results

The model was built and tuned while looking at 69 of the measured rows (the development set). It was then frozen under the git tag `freeze-1` and run once on the other 142 rows, which it had never seen (the held-out set). Four constants were fitted, each to one row of its own (below).

| | rows | median error | within 10% | within 25% |
|---|---:|---:|---:|---:|
| development set | 69 | 7.3% | 41 | 54 |
| held-out set | 142 | 18.0% | 44 | 85 |

Held-out rows by group (`results/phase2_score.md`):

| group | rows | mean error | median | largest |
|---|---:|---:|---:|---:|
| cross entropy (4 versions, 7 shapes) | 28 | 16.7% | 7.0% | 73.1% |
| SGD and AdamW | 4 | 12.6% | 12.1% | 21.1% |
| linear layer, forward and backward | 28 | 22.1% | 16.3% | 51.9% |
| split K sweep (6 layouts, 12 shapes) | 72 | 28.2% | 26.6% | 94.0% |
| float4 matmul table | 10 | 20.2% | 17.1% | 50.2% |

What it gets right and wrong:

- Kernels limited by memory bandwidth are close: vector add, the eight elementwise kernels and the copy are within 4%, the warp shuffle reduction within 2.3%, the cross entropy backward within 7% at all 7 shapes.
- Large compute-bound matmuls are predicted 25% to 60% too slow (the 2d register-blocked kernel at 4096: 57 ms against 38). The model has them limited by shared memory reads. The machine code later showed why: ptxas merges those reads into 128-bit loads, which this version did not do (see below).
- Kernels that read memory one thread per row (naive softmax, cross entropy with a thread per row) can be far too fast, up to 82%: their scattered 4-byte loads each fetch a separate sector from DRAM, which a real GDDR5X memory serves much less efficiently than the model's single bandwidth figure assumes.
- Asked to choose the fastest split K layout for each of 12 shapes, it picks the measured fastest for 6; its pick is 2.8% slower than the best at the median and 53% at worst.

On the development set, 5 of the 6 accuracy targets set in advance were met, and 7 of the 11 ordering claims from the README come out the same way as measured (the target was 80%). Every miss is in `docs/experiments.md` with a diagnosis.

## A third test: kernels written after the model was frozen (phase 3)

macrograd-cuda kept adding kernels after the snapshot above. The model was tagged `pre-phase3` before any of their times were read, and 53 rows were run once: transpose, layer norm, rms norm, prefix sum and silu (`docs/experiments.md` entry 13). Only support for one missing instruction (`shfl.up`), the launch sequences and ptxas register counts were added first, and the targets were committed before the output was read.

| | rows | median error | within 10% | within 25% |
|---|---:|---:|---:|---:|
| phase 3 | 53 | 9.1% | 31 | 43 |

Silu is within 2%, the tiled and padded transposes within 14%, the norms within 12% at every shape but 65536 x 256 (one rms norm `dgamma` row is at 20%), and the prefix sum within 15% wherever there are enough rows to fill the GPU. The rank correlation of predicted and measured times is 0.82 to 0.90 in every table. The misses are the naive transpose (44% to 55% too fast, scattered 4-byte writes), the norms at 65536 x 256 (35% to 55% too fast) and the prefix sum on 1 or 16 rows (40% to 47% too fast, a single block's latency). Transpose misses its target (mean error 21% against 20%); the other groups meet theirs.

## How it works

1. `cuda/vendor.py` copies the device code of each kernel out of macrograd-cuda, byte for byte, from the commit whose README holds the times, and records a sha256 per snippet.
2. `cuda/build_ptx.sh` compiles them to PTX for sm_61 with clang's NVPTX backend, linking NVIDIA's libdevice for `expf` and `tanhf` so the math matches nvcc's. The PTX is committed, so the simulator needs neither LLVM nor CUDA.
3. `src/ptx.rs` parses the PTX; `src/schedule.rs` reorders each basic block the way ptxas would, so loads are issued early.
4. `src/func.rs` executes it, a warp of 32 lanes at a time, with a reconvergence stack for divergent branches (`src/cfg.rs`, immediate post-dominators, as on pre-Volta GPUs). Float results are bit exact, rounding modes included. Every kernel's output is checked against a CPU version in double precision (`tests/`).
5. `src/timing.rs` times it: 28 SMs with 4 schedulers each, a register scoreboard, special function units, shared memory with bank conflicts, a coalescer, a sectored L2 (`src/mem.rs`), DRAM and L2 as bandwidth servers, atomics serialized per address, occupancy from registers, shared memory and threads, and the L2 contents carried from one launch to the next, since the README times are means of 100 back-to-back launches.
6. Long launches are sampled: once the block completion rate is steady over three waves, the middle blocks are skipped and charged at that rate, and the last waves are simulated. Against full simulation this changed results by under 1% on the rows checked.

The four fitted constants (`results/fit.txt`):

| constant | value | fitted on |
|---|---:|---|
| DRAM bandwidth | 365 GB/s | relu forward |
| L2 bandwidth | 1222 GB/s | naive matmul, 2048 |
| time per same-address atomic | 2.58 cycles | atomic sum reduction |
| gap between launches | 0.91 us | cross entropy forward, batch 64 |

365 GB/s is 75% of the rated 484 GB/s, the same share the README reports for its streaming kernels.

## Limits

- Not measured on this GPU: the clock during the runs, most latencies, and how many machine instructions each PTX instruction becomes (checked statically against SASS, not timed). `docs/unverified.md` lists every such number and where it comes from.
- The times were measured with nvcc's code; this runs clang's PTX. Register counts come from the README for six kernels and from ptxas for the rest (an estimate at freeze-1).
- No DRAM bank or row-buffer model, no L1 for global loads (Pascal's default), no instruction cache, no dual issue.
- cuBLAS and CUB rows (40) are not simulated.

## After the held-out run (freeze-2)

These changes were made after the held-out rows had been seen, so the numbers below are not a held-out result. CUDA 12.4 ptxas was run on the PTX in a Linux container. Its SASS shows shared loads merged into 128-bit loads (tiled T = 32: 8 LDS.128 and 32 LDS.32 per tile), and its register counts replace the estimate. The model now merges shared loads by a rule that matches ptxas's counts for 19 of 21 kernels, and it uses ptxas's register counts (tag `freeze-2`, `docs/experiments.md` entry 11).

| same rows | median error | within 10% | within 25% |
|---|---:|---:|---:|
| development, 69 rows | 6.9% (was 7.3%) | 41 (41) | 59 (54) |
| held-out, 142 rows | 14.8% (was 18.0%) | 42 (44) | 102 (85) |

The 2d matmul at 4096 went from +50% to +11%, the 4096 linear layers from +48% to +9%, and the split K picks match the measured best for 9 of 12 shapes (was 6). Many small and medium matmuls went the other way, from within 10% to 13% to 35% too fast, so their earlier accuracy was partly two errors cancelling.

Most of that last gap is in the measurements. The README times the 64 x 784 -> 128 layer forward three times, at 0.255, 0.321 and 0.332 ms, and cuBLAS slows down between the same tables by about as much. The model is within 3% of the first time and 21% under the last. Under about 1 ms, the README's repeated times differ by up to 30% (`docs/experiments.md` entry 12).

## Run

```
cargo test --release                       # parser, rounding, every kernel against CPU refs, every row prepares
cargo run --release -- vector_add softmax  # predict development rows matching these strings
cargo run --release -- --phase2 --out results/phase2.csv   # the held-out rows
cargo run --release -- --fit               # refit the four constants
python3 report/score.py results/phase2.csv
uv run python report/plot.py
```

To rebuild the PTX: `sh cuda/build_ptx.sh` (needs Homebrew LLVM; it downloads NVIDIA's CUDA 12.4 nvcc wheel from PyPI for libdevice). To re-copy the kernels: `python3 cuda/vendor.py /path/to/macrograd-cuda`.

## Files

- `truth/`: the README snapshot, `extract.py` and the 255 measured rows with their README line numbers.
- `docs/method.md`: the rules of the comparison, fixed before any result. `docs/experiments.md`: every change made after looking at a result, with numbers. `docs/unverified.md`: what could not be checked.
- `results/`: every run behind the numbers here.
